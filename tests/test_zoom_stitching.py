"""Unit tests for Zoom-JEPA v3 offline cross-episode stitching (`src/zoom_jepa/stitching.py`)."""

from __future__ import annotations

import numpy as np
import torch

from zoom_jepa.stitching import (
    FastOfflineGraph,
    synthesize_stitched_midpoint_triplets,
    train_midpoint_stitched,
    train_quasimetric_stitched,
)


def test_l_maze_cross_episode_stitching_recovers_corner_midpoint_graph_free() -> None:
    """Synthetic L-shaped corridor where NO single episode connects Start (0,0) to Goal (10,10)!

    - Episodes 0..29 ONLY traverse Corridor 1: (0,0) -> (10,0)  (11 steps)
    - Episodes 30..59 ONLY traverse Corridor 2: (10,0) -> (10,10) (11 steps)
    - Straight-line midpoint (5,5) is SOLID WALL; true stitched midpoint is corner (10,0)!
    """
    rng = np.random.default_rng(7)
    D = 4
    zs, ep_ids, step_ids = [], [], []
    # Corridor 1 episodes: (0,0) -> (10,0)
    for ep in range(30):
        for t in range(11):
            z = np.array([float(t), 0.0, 0.0, 0.0], dtype=np.float32) + rng.normal(0.0, 0.04, size=(D,)).astype(np.float32)
            zs.append(z)
            ep_ids.append(ep)
            step_ids.append(t)
    # Corridor 2 episodes: (10,0) -> (10,10)
    for ep in range(30, 60):
        for t in range(11):
            z = np.array([10.0, float(t), 0.0, 0.0], dtype=np.float32) + rng.normal(0.0, 0.04, size=(D,)).astype(np.float32)
            zs.append(z)
            ep_ids.append(ep)
            step_ids.append(t)

    z_all = torch.from_numpy(np.stack(zs, axis=0))
    ep_arr = np.asarray(ep_ids, dtype=np.int64)
    st_arr = np.asarray(step_ids, dtype=np.int64)

    # 1. Build offline graph & synthesize stitched cross-episode triplets
    graph = FastOfflineGraph(z_all, ep_arr, st_arr, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, device="cpu")
    triplets, st_stats = synthesize_stitched_midpoint_triplets(
        graph, num_anchors=60, min_hops=6.0, max_hops=28.0, max_triplets=4000, num_workers=1, seed=42
    )
    assert st_stats["n_triplets"] >= 500
    assert st_stats["cross_episode_pct"] > 50.0, f"Expected majority cross-episode stitching: {st_stats}"

    # 2. Discard graph completely before test time; train Quasimetric + Flow strictly on offline data!
    del graph

    qm, qm_logs = train_quasimetric_stitched(
        z_all,
        ep_arr,
        st_arr,
        stitched=triplets,
        steps=600,
        batch_size=256,
        lr=3.0e-3,
        d_cap=30.0,
        hidden_dim=64,
        n_blocks=2,
        seed=0,
        device="cpu",
    )
    # Verify exact triangle inequality still holds with rev_leak=0.05 across 500 random triplets!
    with torch.no_grad():
        ra, rb, rc = torch.randn(500, D), torch.randn(500, D), torch.randn(500, D)
        viol = (qm(ra, rc) - (qm(ra, rb) + qm(rb, rc)) > 1e-4).sum().item()
        assert int(viol) == 0, f"Triangle inequality violated {viol} times with rev_leak=0.05!"
    flow_stitched, _ = train_midpoint_stitched(
        z_all,
        ep_arr,
        st_arr,
        stitched=triplets,
        stitched_frac=0.60,
        mode="flow",
        steps=500,
        batch_size=256,
        hidden_dim=64,
        n_blocks=2,
        seed=0,
        device="cpu",
    )
    flow_nostitch, _ = train_midpoint_stitched(
        z_all,
        ep_arr,
        st_arr,
        stitched=None,
        stitched_frac=0.0,
        mode="flow",
        steps=500,
        batch_size=256,
        hidden_dim=64,
        n_blocks=2,
        seed=0,
        device="cpu",
    )

    z_start = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    z_goal = torch.tensor([[10.0, 10.0, 0.0, 0.0]], dtype=torch.float32)
    z_corner = torch.tensor([10.0, 0.0], dtype=torch.float32)

    with torch.no_grad():
        d_sg = float(qm(z_start, z_goal).item())
        d_gs = float(qm(z_goal, z_start).item())
        assert 14.0 <= d_sg <= 26.0, f"Expected stitched distance ~20, got {d_sg}"
        assert d_sg < d_gs, f"Expected irreversible directed L-maze forward < backward, got {d_sg} vs {d_gs}"

        gen = torch.Generator().manual_seed(42)
        cands_st = flow_stitched.sample_candidates(
            z_start, z_goal, torch.tensor([d_sg]), num_samples=8, ode_steps=10, generator=gen
        )[0]
        # Score by balanced quasimetric
        d_ac = qm(z_start.expand(8, -1), cands_st)
        d_cb = qm(cands_st, z_goal.expand(8, -1))
        best_st = cands_st[(d_ac + d_cb + 0.35 * (d_ac - d_cb).abs()).argmin()]
        err_st = float((best_st[:2] - z_corner).norm().item())

        gen2 = torch.Generator().manual_seed(42)
        cands_ns = flow_nostitch.sample_candidates(
            z_start, z_goal, torch.tensor([d_sg]), num_samples=8, ode_steps=10, generator=gen2
        )[0]
        err_ns = float((cands_ns[:, :2] - z_corner[None, :]).norm(dim=-1).mean().item())

    # Offline-stitched Zoom-JEPA v3 nails the true corridor corner (10, 0) with ZERO test-time graph!
    assert err_st < 2.0, f"Stitched Zoom-JEPA v3 missed corridor corner (10,0): pred={best_st[:2].tolist()}, err={err_st:.2f}"
    assert err_st < err_ns, f"Expected stitched err ({err_st:.2f}) < no-stitch err ({err_ns:.2f})"


def test_antmaze_subgoal_solver_protocol_conformance() -> None:
    """Verify `AntMazeSubgoalSolver` satisfies `stable_worldmodel.solver.solver.Solver` verbatim."""
    from typing import Any, Protocol, runtime_checkable
    from zoom_jepa.antmaze_runner import AntMazeSubgoalSolver

    @runtime_checkable
    class _SWMSolverProtocol(Protocol):
        def configure(self, *, action_space: Any, n_envs: int, config: Any) -> None: ...
        @property
        def action_dim(self) -> int: ...
        @property
        def n_envs(self) -> int: ...
        @property
        def horizon(self) -> int: ...
        def solve(
            self,
            info_dict: dict,
            init_action: torch.Tensor | None = None,
            steps_taken: int | None = None,
            eval_budget: int | None = None,
        ) -> dict: ...

    class _DummyInner:
        action_dim = 40
        n_envs = 2
        horizon = 4
        torch_gen = torch.Generator()
        solve_records = []

        def configure(self, *, action_space: Any, n_envs: int, config: Any, level: int = 1) -> None:
            self.n_envs = n_envs

    solver = AntMazeSubgoalSolver(
        hjepa_model=torch.nn.Identity(),
        inner_solver=_DummyInner(),
        planner_factory=lambda i: None,
        goal_level=1,
        fixed_horizon=4,
        device="cpu",
    )
    assert isinstance(solver, _SWMSolverProtocol), "AntMazeSubgoalSolver failed Solver protocol check!"
    assert solver.action_dim == 40
    assert solver.n_envs == 2
    assert solver.horizon == 4
