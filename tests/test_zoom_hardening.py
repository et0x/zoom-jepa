"""Local pre-flight unit tests for Track W6/W6b Paper Hardening (Exact Oved & Wolf Cost Veto)."""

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
