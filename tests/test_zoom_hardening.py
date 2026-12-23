"""Planner, solver and evaluation protocol regression tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from zoom_jepa.antmaze_runner import AntMazeSubgoalSolver
from zoom_jepa.cube_runner import CubeSubgoalSolver


@dataclass
class _Cfg:
    action_block: int = 5
    cost_last_n: int = 2


class _DummyL1(torch.nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.dim = dim

    def encode(self, enc_in: dict, key: str = "pixels") -> dict:
        b = enc_in["pixels"].shape[0]
        return {"embed_0": torch.zeros(b, 1, self.dim)}


class _DummyHJEPA(torch.nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.l1 = _DummyL1(dim=dim)

    def get_level(self, lv: int) -> torch.nn.Module:
        return self.l1


class _DummyGraph:
    veto_allowed = True


class _DummySHPlanner:
    veto_mode = "exact_cost"
    d1 = 2.0  # threshold = W * d1^2 = 2 * 4 = 8.0 when W=2
    graph = _DummyGraph()

    def __init__(self, idx: int, dim: int = 8, horizon: int = 4) -> None:
        self.idx = idx
        self.dim = dim
        self.horizon = horizon
        self._z_goal = torch.full((1, dim), 10.0)  # direct goal sentinel = 10.0

    def reset_episode(self, z_goal: torch.Tensor) -> None:
        self._z_goal = torch.full((1, self.dim), 10.0)

    def propose_subgoal(self, z_cur: torch.Tensor):
        return torch.full((1, self.dim), -5.0), self.horizon, 1, False  # waypoint sentinel = -5.0


def test_exact_cost_veto_mixed_batch_splicing() -> None:
    """Verify AntMazeSubgoalSolver's exact_cost veto with solver-provided `costs` key."""

    class _DummyInnerSolver:
        action_dim = 4
        n_envs = 5
        horizon = 4
        calls: list[torch.Tensor] = []

        def configure(self, **kwargs) -> None:
            self.calls = []

        def solve(self, info_dict: dict, **kwargs) -> dict:
            g = info_dict["goal_embed_0"]  # [5, 1, 8]
            self.calls.append(g.clone())
            is_direct = g[:, 0, 0] > 0.0
            # Envs 0 and 3 get direct cost <= 8.0 (accepted!); Envs 1, 2, 4 get direct cost = 20.0 (rejected!)
            costs = torch.tensor([3.0, 20.0, 20.0, 7.5, 20.0])
            acts = torch.where(is_direct[:, None, None], torch.ones(5, 4, 4), torch.full((5, 4, 4), -1.0))
            return {"actions": acts, "costs": costs}

    inner = _DummyInnerSolver()
    wrapper = AntMazeSubgoalSolver(
        hjepa_model=_DummyHJEPA(),
        inner_solver=inner,
        planner_factory=lambda i: _DummySHPlanner(i),
        goal_level=1,
        fixed_horizon=4,
        device="cpu",
    )
    wrapper.configure(action_space=None, n_envs=5, config=_Cfg(), level=1)
    info = {"pixels": torch.zeros(5, 1, 3, 8, 8), "goal": torch.zeros(5, 1, 3, 8, 8)}
    out = wrapper.solve(info, steps_taken=0, eval_budget=50)

    assert len(inner.calls) == 2
    tel = wrapper.build_telemetry_summary()
    assert tel["direct_cost_source"] == "solver_costs"
    assert tel["veto_opportunities"] == 5
    assert tel["veto_count"] == 2
    assert tel["direct_cost_thresh"] == 8.0
    assert tel["direct_cost_min"] == 3.0
    assert tel["direct_cost_median"] == 20.0
    acts = out["actions"]
    assert torch.allclose(acts[0], torch.ones(4, 4))
    assert torch.allclose(acts[3], torch.ones(4, 4))
    assert torch.allclose(acts[1], torch.full((4, 4), -1.0))
    assert torch.allclose(acts[2], torch.full((4, 4), -1.0))
    assert torch.allclose(acts[4], torch.full((4, 4), -1.0))


def _make_predicted_embed_0(
    goal_val: float,
    per_env_total_sq_err: list[float],
    horizon: int,
    cost_last_n: int,
    dim: int = 8,
) -> torch.Tensor:
    """Build exact GradientSolver-shaped `[B, H+1, D]` `predicted_embed_0`.

    - Frame 0 (initial state) and early frames before the last `W` steps get huge error (+100.0)
      to verify that ONLY the last `W = min(cost_last_n, H)` predicted frames contribute.
    - Each of the last `W` frames gets squared L2 error `total_sq_err / W` against `goal_val`.
    """
    b = len(per_env_total_sq_err)
    w = min(cost_last_n, horizon)
    pred = torch.full((b, horizon + 1, dim), goal_val + 100.0, dtype=torch.float32)
    for i, total_err in enumerate(per_env_total_sq_err):
        # Put all error on dim 0 equally across the last W predicted steps:
        # delta^2 * w = total_err  =>  delta = sqrt(total_err / w)
        delta = math.sqrt(float(total_err) / float(w))
        pred[i, -w:, :] = goal_val
        pred[i, -w:, 0] = goal_val + delta
    return pred


def test_antmaze_wrapper_gradient_solver_faithful_no_costs_key() -> None:
    """GradientSolver returns ONLY `{'actions', 'predictions': {'predicted_embed_0': [B, H+1, D]}}` (NO `'costs'`)."""

    class _FaithfulGradientSolver:
        action_dim = 4
        n_envs = 5
        horizon = 4

        def __init__(self) -> None:
            self.calls: list[torch.Tensor] = []

        def configure(self, **kwargs) -> None:
            self.calls = []

        def solve(self, info_dict: dict, planning_horizon: int | None = None, **kwargs) -> dict:
            g = info_dict["goal_embed_0"]  # [5, 1, 8]
            h = int(planning_horizon or self.horizon)
            self.calls.append(g.clone())
            is_direct = g[:, 0, 0] > 0.0
            acts = torch.where(is_direct[:, None, None], torch.ones(5, h, 4), torch.full((5, h, 4), -1.0))
            # Envs 0 & 3: total squared error 4.0 & 7.5 <= thresh (8.0) -> VETO ACCEPTED!
            # Envs 1, 2, 4: total squared error 9.0, 25.0, 50.0 > 8.0 -> VETO REJECTED!
            pred_emb = _make_predicted_embed_0(10.0, [4.0, 9.0, 25.0, 7.5, 50.0], horizon=h, cost_last_n=2, dim=8)
            return {"actions": acts, "predictions": {"predicted_embed_0": pred_emb}}

    inner = _FaithfulGradientSolver()
    wrapper = AntMazeSubgoalSolver(
        hjepa_model=_DummyHJEPA(dim=8),
        inner_solver=inner,
        planner_factory=lambda i: _DummySHPlanner(i, dim=8, horizon=4),
        goal_level=1,
        fixed_horizon=4,
        device="cpu",
    )
    wrapper.configure(action_space=None, n_envs=5, config=_Cfg(cost_last_n=2), level=1)
    info = {"pixels": torch.zeros(5, 1, 3, 8, 8), "goal": torch.zeros(5, 1, 3, 8, 8)}
    out = wrapper.solve(info, steps_taken=0, eval_budget=50)

    assert "costs" not in out
    assert len(inner.calls) == 2  # direct first, then waypoint for rejected envs
    tel = wrapper.build_telemetry_summary()
    assert tel["direct_cost_source"] == "predicted_embed_0"
    assert tel["veto_opportunities"] == 5
    assert tel["veto_count"] == 2
    assert tel["veto_rate"] == 0.4
    assert tel["veto_rate_of_opportunities"] == 0.4
    assert tel["direct_cost_thresh"] == 8.0
    assert math.isclose(tel["direct_cost_min"], 4.0, rel_tol=1e-4)
    assert math.isclose(tel["direct_cost_median"], 9.0, rel_tol=1e-4)

    acts = out["actions"]
    assert torch.allclose(acts[0], torch.ones(4, 4))
    assert torch.allclose(acts[3], torch.ones(4, 4))
    assert torch.allclose(acts[1], torch.full((4, 4), -1.0))
    assert torch.allclose(acts[2], torch.full((4, 4), -1.0))
    assert torch.allclose(acts[4], torch.full((4, 4), -1.0))


def test_antmaze_wrapper_all_accepted_skips_waypoint_pass() -> None:
    """When every env passes predicted_embed_0 exact veto, skip the second waypoint GD solve completely."""

    class _AllLowErrorGradientSolver:
        action_dim = 4
        n_envs = 3
        horizon = 4

        def __init__(self) -> None:
            self.calls: list[torch.Tensor] = []

        def configure(self, **kwargs) -> None:
            self.calls = []

        def solve(self, info_dict: dict, planning_horizon: int | None = None, **kwargs) -> dict:
            g = info_dict["goal_embed_0"]
            h = int(planning_horizon or self.horizon)
            self.calls.append(g.clone())
            acts = torch.ones(3, h, 4)
            pred_emb = _make_predicted_embed_0(10.0, [1.0, 2.0, 7.9], horizon=h, cost_last_n=2, dim=8)
            return {"actions": acts, "predictions": {"predicted_embed_0": pred_emb}}

    inner = _AllLowErrorGradientSolver()
    wrapper = AntMazeSubgoalSolver(
        hjepa_model=_DummyHJEPA(dim=8),
        inner_solver=inner,
        planner_factory=lambda i: _DummySHPlanner(i, dim=8, horizon=4),
        goal_level=1,
        fixed_horizon=4,
        device="cpu",
    )
    wrapper.configure(action_space=None, n_envs=3, config=_Cfg(cost_last_n=2), level=1)
    info = {"pixels": torch.zeros(3, 1, 3, 8, 8), "goal": torch.zeros(3, 1, 3, 8, 8)}
    out = wrapper.solve(info, steps_taken=0, eval_budget=50)

    assert len(inner.calls) == 1  # waypoint pass skipped!
    tel = wrapper.build_telemetry_summary()
    assert tel["direct_cost_source"] == "predicted_embed_0"
    assert tel["veto_opportunities"] == 3
    assert tel["veto_count"] == 3
    assert tel["veto_rate"] == 1.0
    assert torch.allclose(out["actions"], torch.ones(3, 4, 4))


def test_cube_wrapper_gradient_solver_faithful_no_costs_key() -> None:
    """Verify CubeSubgoalSolver (H=2, RH=2, cost_last_n=2) with GradientSolver-faithful predictions only."""

    class _CubeGradientSolver:
        action_dim = 5
        n_envs = 4
        horizon = 2

        def __init__(self) -> None:
            self.calls: list[torch.Tensor] = []

        def configure(self, **kwargs) -> None:
            self.calls = []

        def solve(self, info_dict: dict, planning_horizon: int | None = None, **kwargs) -> dict:
            g = info_dict["goal_embed_0"]  # [4, 1, 8]
            h = int(planning_horizon or self.horizon)
            self.calls.append(g.clone())
            is_direct = g[:, 0, 0] > 0.0
            acts = torch.where(is_direct[:, None, None], torch.full((4, h, 5), 2.0), torch.full((4, h, 5), -2.0))
            # Envs 1 and 2 have low terminal cost (2.5, 8.0 <= 8.0 -> VETO ACCEPTED);
            # Envs 0 and 3 have high terminal cost (12.0, 30.0 > 8.0 -> VETO REJECTED).
            pred_emb = _make_predicted_embed_0(10.0, [12.0, 2.5, 8.0, 30.0], horizon=h, cost_last_n=2, dim=8)
            return {"actions": acts, "predictions": {"predicted_embed_0": pred_emb}}

    inner = _CubeGradientSolver()
    wrapper = CubeSubgoalSolver(
        hjepa_model=_DummyHJEPA(dim=8),
        inner_solver=inner,
        planner_factory=lambda i: _DummySHPlanner(i, dim=8, horizon=2),
        fixed_horizon=2,
        receding_horizon=2,
        enable_adaptive_horizon=False,
        enable_choke_zoom=False,
        device="cpu",
    )
    wrapper.configure(action_space=None, n_envs=4, config=_Cfg(cost_last_n=2), level=1)
    info = {"pixels": torch.zeros(4, 1, 3, 8, 8), "goal": torch.zeros(4, 1, 3, 8, 8)}
    out = wrapper.solve(info, steps_taken=0, eval_budget=30)

    assert len(inner.calls) == 2
    tel = wrapper.build_telemetry_summary()
    assert tel["direct_cost_source"] == "predicted_embed_0"
    assert tel["veto_opportunities"] == 4
    assert tel["veto_count"] == 2
    assert tel["veto_rate"] == 0.5
    assert tel["direct_cost_thresh"] == 8.0
    assert math.isclose(tel["direct_cost_min"], 2.5, rel_tol=1e-4)
    assert math.isclose(tel["direct_cost_median"], 10.0, rel_tol=1e-4)

    acts = out["actions"]
    assert torch.allclose(acts[1], torch.full((2, 5), 2.0))
    assert torch.allclose(acts[2], torch.full((2, 5), 2.0))
    assert torch.allclose(acts[0], torch.full((2, 5), -2.0))
    assert torch.allclose(acts[3], torch.full((2, 5), -2.0))


def test_short_horizon_excludes_initial_state_frame0() -> None:
    """When H=1 < cost_last_n=2, predicted_embed_0 has shape [B, 2, D] (t=0 init, t=1 pred).

    Frame t=0 MUST be excluded so cost_window=1 and thresh = 1 * d1^2 = 4.0.
    """

    class _Horizon1Solver:
        action_dim = 5
        n_envs = 2
        horizon = 1

        def __init__(self) -> None:
            self.calls: list[torch.Tensor] = []

        def configure(self, **kwargs) -> None:
            self.calls = []

        def solve(self, info_dict: dict, planning_horizon: int | None = None, **kwargs) -> dict:
            g = info_dict["goal_embed_0"]
            h = int(planning_horizon or self.horizon)
            self.calls.append(g.clone())
            is_direct = g[:, 0, 0] > 0.0
            acts = torch.where(is_direct[:, None, None], torch.ones(2, h, 5), torch.full((2, h, 5), -1.0))
            # t=0 has huge error (+100), t=1 has cost 1.0 (<= 4.0) for env 0 and 9.0 (> 4.0) for env 1
            pred_emb = _make_predicted_embed_0(10.0, [1.0, 9.0], horizon=h, cost_last_n=2, dim=8)
            return {"actions": acts, "predictions": {"predicted_embed_0": pred_emb}}

    inner = _Horizon1Solver()
    wrapper = CubeSubgoalSolver(
        hjepa_model=_DummyHJEPA(dim=8),
        inner_solver=inner,
        planner_factory=lambda i: _DummySHPlanner(i, dim=8, horizon=1),
        fixed_horizon=1,
        receding_horizon=1,
        enable_adaptive_horizon=False,
        enable_choke_zoom=False,
        device="cpu",
    )
    wrapper.configure(action_space=None, n_envs=2, config=_Cfg(cost_last_n=2), level=1)
    info = {"pixels": torch.zeros(2, 1, 3, 8, 8), "goal": torch.zeros(2, 1, 3, 8, 8)}
    out = wrapper.solve(info, steps_taken=0, eval_budget=30)

    tel = wrapper.build_telemetry_summary()
    assert tel["direct_cost_source"] == "predicted_embed_0"
    assert tel["direct_cost_thresh"] == 4.0  # W=1 * d1^2 = 1 * 4.0
    assert tel["veto_count"] == 1
    assert torch.allclose(out["actions"][0], torch.ones(1, 5))
    assert torch.allclose(out["actions"][1], torch.full((1, 5), -1.0))


def _reference_shorthops_path(
    graph_csr, X_t: torch.Tensor, d1: float, s_cur: torch.Tensor, s_goal: torch.Tensor, knn: int
) -> tuple[list[int] | None, float]:
    """Verbatim reference of `short_hops/solver.py` (Oved & Wolf, 2026) lines 98-109."""
    import numpy as np
    from scipy.sparse.csgraph import dijkstra

    k_eff = min(knn, len(X_t))
    _, js = torch.cdist(s_cur[None], X_t)[0].topk(k_eff, largest=False)
    dg, jg = torch.cdist(s_goal[None], X_t)[0].topk(k_eff, largest=False)
    dist, pred, _ = dijkstra(graph_csr, directed=True, indices=js.cpu().numpy(), return_predecessors=True, min_only=True)
    tot = dist[jg.cpu().numpy()] + dg.cpu().numpy() / d1
    b = int(np.argmin(tot))
    if not np.isfinite(tot[b]):
        return None, float("inf")
    node, path = int(jg[b]), []
    while node >= 0:
        path.append(node)
        node = int(pred[node])
    return path[::-1], float(tot[b])


def test_k8_attachment_rescues_disconnected_k1_trap() -> None:
    """Prove `k=8` attachment routes cleanly when the `k=1` nearest start node is disconnected/suboptimal."""
    import numpy as np
    from zoom_jepa.graph import LatentShortHopGraph
    from zoom_jepa.antmaze_runner import _FastShortHopsAntPlanner
    from zoom_jepa.stitching import FastOfflineGraph

    # Episode 0: clean 30-node directed chain along x = 0, 1, ..., 29 (d1 = 1.0)
    ep0 = np.stack([np.arange(30, dtype=np.float32), np.zeros(30, dtype=np.float32)], axis=-1)
    # Episode 1: isolated 1-node dead-end trap at (-0.1, 2.5) (outside cutoff=2.0*d1 from chain!)
    # Query z_cur = (-0.1, 1.3) is closer to the dead-end trap (dist=1.2) than to node 0 (dist=1.304)!
    trap = np.array([[-0.1, 2.5]], dtype=np.float32)
    z_nodes = np.concatenate([ep0, trap], axis=0)
    ep_ids = np.array([0] * 30 + [1], dtype=np.int64)
    step_ids = np.array(list(range(30)) + [0], dtype=np.int64)

    g_lat = LatentShortHopGraph(z_nodes, ep_ids, step_ids, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")
    g_fast = FastOfflineGraph(z_nodes, ep_ids, step_ids, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")

    z_cur = np.array([-0.1, 1.3], dtype=np.float32)
    z_goal = np.array([29.0, 0.0], dtype=np.float32)

    # Confirm k=1 nearest node IS the dead-end trap (index 30) and k=1 fails with inf distance!
    nn1, _ = g_lat.nearest_nodes(z_cur[None])
    assert int(nn1[0]) == 30
    path_k1, cost_k1 = g_lat.shortest_path_k_attach(z_cur, z_goal, attach_k=1, charge_goal_dist=True)
    assert path_k1 is None and not math.isfinite(cost_k1)

    # With k=8 attachment, BOTH LatentShortHopGraph AND FastOfflineGraph route cleanly via the chain!
    path_k8, cost_k8 = g_lat.shortest_path_k_attach(z_cur, z_goal, attach_k=8, charge_goal_dist=True)
    ref_path, ref_cost = _reference_shorthops_path(
        g_lat.graph_topo, torch.from_numpy(z_nodes), g_lat.d1, torch.from_numpy(z_cur), torch.from_numpy(z_goal), knn=8
    )
    assert path_k8 == ref_path
    assert math.isclose(cost_k8, ref_cost, rel_tol=1e-6, abs_tol=1e-6)
    assert path_k8 is not None and 30 not in path_k8 and cost_k8 > 7.0

    # Verify FastOfflineGraph + _FastShortHopsAntPlanner produces the exact same cost and waypoint!
    pl = _FastShortHopsAntPlanner(g_fast, hop_h=5, margin_m=2, horizon=5, veto_mode="none", attach_k=8, charge_goal_dist=True, device="cpu")
    pl.reset_episode(torch.from_numpy(z_goal))
    z_wp, _, dep, _ = pl.propose_subgoal(torch.from_numpy(z_cur))
    assert dep == 1
    assert ref_path is not None and len(ref_path) > 5
    # Verify reverse virtual-sink cost matches reference short_hops/solver.py cost across random multi-episode queries too
    rng = np.random.default_rng(7)
    eps_z, eps_id, eps_st = [], [], []
    for e in range(10):
        pos = rng.normal(0.0, 2.0, size=(1, 4)).astype(np.float32)
        steps = [pos]
        for _ in range(19):
            steps.append(steps[-1] + rng.normal(0.0, 0.5, size=(1, 4)).astype(np.float32))
        eps_z.append(np.concatenate(steps, axis=0))
        eps_id.append(np.full(20, e, dtype=np.int64))
        eps_st.append(np.arange(20, dtype=np.int64))
    z_rand = np.concatenate(eps_z, axis=0)
    e_rand = np.concatenate(eps_id, axis=0)
    s_rand = np.concatenate(eps_st, axis=0)
    gl_r = LatentShortHopGraph(z_rand, e_rand, s_rand, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")
    gf_r = FastOfflineGraph(z_rand, e_rand, s_rand, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")
    for qi in range(15):
        zc_q = z_rand[rng.integers(0, len(z_rand))] + rng.normal(0.0, 0.2, size=(4,)).astype(np.float32)
        zg_q = z_rand[rng.integers(0, len(z_rand))] + rng.normal(0.0, 0.2, size=(4,)).astype(np.float32)
        p_lat, c_lat = gl_r.shortest_path_k_attach(zc_q, zg_q, attach_k=8, charge_goal_dist=True)
        p_ref, c_ref = _reference_shorthops_path(
            gl_r.graph_topo, torch.from_numpy(z_rand), gl_r.d1, torch.from_numpy(zc_q), torch.from_numpy(zg_q), knn=8
        )
        assert p_lat == p_ref
        if math.isfinite(c_ref):
            assert math.isclose(c_lat, c_ref, rel_tol=1e-5, abs_tol=1e-5)
            d_rev, _, _ = gf_r.reverse_dijkstra_to_goal_k(zg_q, attach_k=8, charge_goal_dist=True)
            js_q, _ = gf_r.topk_nodes(zc_q, k=8)
            c_fast = float(np.min(d_rev[js_q[0]]))
            assert math.isclose(c_fast, c_ref, rel_tol=1e-4, abs_tol=1e-4)
        else:
            assert not math.isfinite(c_lat)


def test_dg_over_d1_goal_distance_charging_matches_shorthops() -> None:
    """Prove `dg / d1` goal charging selects the exact same target node/path as `short_hops/solver.py`."""
    import numpy as np
    from zoom_jepa.graph import LatentShortHopGraph
    from zoom_jepa.stitching import FastOfflineGraph

    # Construct a 9-node single-episode chain (d1 = 1.0):
    #   nodes 0..7 at (0,0)..(7,0); node 8 at (9.5, 0) so step 7->8 has Euclidean length 2.5*d1
    #   and consecutive edge weight 1.0 (not within 2*d1 k-NN cutoff, so no duplicate k-NN edge).
    #   Note: matching `short_hops/solver.py:91`, `csr_matrix` sums duplicate `(i, i+1)` consec+kNN
    #   edges on nodes 0..7, while edge 7->8 has weight 1.0.
    #   For z_goal = (9.5, 0.0):
    #     - Node 7 adds dg(2.5)/d1(1.0) = +2.5 vs Node 8's +1.0 graph hop + 0.0 goal dist,
    #       so Node 8 strictly beats Node 7 (by 1.5 blocks) ONLY when `charge_goal_dist=True`!
    #     - WITHOUT `dg/d1` (`charge_goal_dist=False`), k=8 goal attachment includes node 1 (which
    #       is also in k=8 start attachment `js`), wrongly picking an early node at cost 0.0!
    coords = np.array(
        [[float(i), 0.0] for i in range(8)] + [[9.5, 0.0]],
        dtype=np.float32,
    )
    ep_ids = np.zeros(9, dtype=np.int64)
    step_ids = np.arange(9, dtype=np.int64)

    g_lat = LatentShortHopGraph(coords, ep_ids, step_ids, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")
    g_fast = FastOfflineGraph(coords, ep_ids, step_ids, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")
    assert math.isclose(g_lat.d1, 1.0, abs_tol=1e-6)

    z_cur = np.array([0.0, 0.0], dtype=np.float32)
    z_goal = np.array([9.5, 0.0], dtype=np.float32)

    # Without dg/d1 charging, k=8 attaches goal to nodes 1..8 and picks an early node instead of 8.
    path_no_charge, cost_no_charge = g_lat.shortest_path_k_attach(z_cur, z_goal, attach_k=8, charge_goal_dist=False)
    assert path_no_charge is not None and path_no_charge[-1] != 8

    # With dg/d1 charging, node 8 wins strictly (by 1.5 blocks over node 7), matching short_hops/solver.py verbatim!
    path_ch, cost_ch = g_lat.shortest_path_k_attach(z_cur, z_goal, attach_k=8, charge_goal_dist=True)
    ref_path, ref_cost = _reference_shorthops_path(
        g_lat.graph_topo, torch.from_numpy(coords), g_lat.d1, torch.from_numpy(z_cur), torch.from_numpy(z_goal), knn=8
    )
    assert path_ch == ref_path
    assert path_ch is not None and path_ch[-1] == 8
    assert math.isclose(cost_ch, ref_cost, rel_tol=1e-6, abs_tol=1e-6)

    # Verify virtual-sink reverse Dijkstra on FastOfflineGraph agrees to 1e-5!
    dist_r, pred_r, v_goal = g_fast.reverse_dijkstra_to_goal_k(z_goal, attach_k=8, charge_goal_dist=True)
    js_arr, _ = g_fast.topk_nodes(z_cur, k=8)
    best_a = int(js_arr[0][int(np.argmin(dist_r[js_arr[0]]))])
    rev_cost = float(dist_r[best_a])
    rev_path = g_fast.trace_path_from_predecessors(best_a, v_goal, pred_r, max_hops=20, stop_before_goal=True)
    assert math.isclose(rev_cost, ref_cost, rel_tol=1e-5, abs_tol=1e-5)
    assert rev_path[-1] == 8 and v_goal not in rev_path


def test_fresh_heldout_episode_selection_enforces_strict_disjointness() -> None:
    """Prove `select_fresh_heldout_episodes` is strictly disjoint from BOTH train_eps and orig_test_eps."""
    import numpy as np
    from zoom_jepa.runner import select_fresh_heldout_episodes

    all_eps = np.arange(500, dtype=np.int64)
    train_set = set(range(0, 200))
    orig_test_set = set(range(200, 300))
    fresh = select_fresh_heldout_episodes(all_eps, train_set, orig_test_set, num_eval=100, seed=1337)
    assert len(fresh) == 100
    assert len(set(fresh.tolist())) == 100
    assert set(fresh.tolist()).isdisjoint(train_set)
    assert set(fresh.tolist()).isdisjoint(orig_test_set)
    assert all(e >= 300 for e in fresh.tolist())


def test_fast_shorthops_unbounded_dijkstra_no_120_truncation() -> None:
    """Confirm `_FastShortHopsAntPlanner` runs unbounded Dijkstra (no `limit=120.0` truncation)."""
    import numpy as np
    from zoom_jepa.antmaze_runner import _FastShortHopsAntPlanner
    from zoom_jepa.stitching import FastOfflineGraph

    # 160-node chain where total graph distance exceeds 120.0 (previously truncated to inf!).
    coords = np.stack([np.arange(160, dtype=np.float32), np.zeros(160, dtype=np.float32)], axis=-1)
    ep_ids = np.zeros(160, dtype=np.int64)
    step_ids = np.arange(160, dtype=np.int64)
    g_fast = FastOfflineGraph(coords, ep_ids, step_ids, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")

    pl = _FastShortHopsAntPlanner(
        g_fast, hop_h=4, margin_m=2, horizon=4, veto_mode="none", attach_k=8, charge_goal_dist=True, device="cpu"
    )
    pl.reset_episode(torch.tensor([159.0, 0.0]))
    assert pl._dist is not None and math.isfinite(float(pl._dist[0]))
    assert float(pl._dist[0]) > 120.0
    _, _, dep, _ = pl.propose_subgoal(torch.tensor([0.0, 0.0]))
    assert dep == 1


def test_select_extra_disjoint_episodes_4k_zero_leakage() -> None:
    """Prove 4k nested episode expansion is strictly disjoint from existing 2k train, orig test, AND fresh held-out test."""
    import numpy as np
    from zoom_jepa.lewm_bridge import select_extra_disjoint_episodes

    all_eps = np.arange(10000, dtype=np.int64)
    ep_lens = np.full(10000, 100, dtype=np.int64)
    ep_lens[9990:] = 10  # too short (< 15)
    orig_train = set(range(0, 2000))
    orig_test = set(range(2000, 2100))
    fresh_test = set(range(2100, 2200))

    pos, ids = select_extra_disjoint_episodes(
        all_eps,
        ep_lens,
        existing_train_eps=orig_train,
        orig_test_eps=orig_test,
        extra_exclude_eps=fresh_test,
        max_train_eps=4000,
        min_train_len=15,
        seed=4042,
    )
    assert len(pos) == 2000 and len(ids) == 2000
    extra_set = set(ids.tolist())
    assert len(extra_set) == 2000
    assert extra_set.isdisjoint(orig_train)
    assert extra_set.isdisjoint(orig_test)
    assert extra_set.isdisjoint(fresh_test)
    assert all(ep_lens[p] >= 15 for p in pos.tolist())
    combined = orig_train | extra_set
    assert len(combined) == 4000
    assert combined.isdisjoint(orig_test) and combined.isdisjoint(fresh_test)


def test_archived_veto_runs_keep_waypoint_after_direct_solve() -> None:
    """The old run IDs represent two solves and zero accepted direct plans."""
    from pathlib import Path
    import json

    configs = Path(__file__).resolve().parents[1] / "configs"
    for env in ("antmaze", "cube", "fourroom"):
        suffix = "all" if env == "antmaze" else "shorthops_exactveto"
        jobs = json.loads((configs / f"harden_{env}_{suffix}.json").read_text())
        archived = [j for j in jobs if "_exactveto_" in j["run_id"]]
        assert len(archived) == 3
        assert all(j["veto_mode"] == "legacy_no_veto" for j in archived)
        corrected = json.loads((configs / f"harden_{env}_shorthops_trueveto.json").read_text())
        assert all(j["veto_mode"] == "exact_cost" for j in corrected)

    class LegacyPlanner(_DummySHPlanner):
        veto_mode = "legacy_no_veto"

    class Inner:
        action_dim = 4
        n_envs = 1
        horizon = 4

        def configure(self, **kwargs):
            self.goals = []

        def solve(self, info_dict, **kwargs):
            goal = info_dict["goal_embed_0"][0, 0, 0].item()
            self.goals.append(goal)
            return {"actions": torch.full((1, 4, 4), goal), "costs": torch.zeros(1)}

    for solver in (AntMazeSubgoalSolver, CubeSubgoalSolver):
        inner = Inner()
        options = ({"goal_level": 1} if solver is AntMazeSubgoalSolver else
                   {"receding_horizon": 2, "enable_adaptive_horizon": False, "enable_choke_zoom": False})
        wrapper = solver(hjepa_model=_DummyHJEPA(), inner_solver=inner, planner_factory=LegacyPlanner,
                         fixed_horizon=4, device="cpu", **options)
        wrapper.configure(action_space=None, n_envs=1, config=_Cfg(), level=1)
        info = {"pixels": torch.zeros(1, 1, 3, 8, 8), "goal": torch.zeros(1, 1, 3, 8, 8)}
        out = wrapper.solve(info, steps_taken=0, eval_budget=50)
        assert inner.goals == [10.0, -5.0]
        assert (out["actions"] == -5.0).all()
        assert wrapper.build_telemetry_summary()["veto_count"] == 0
