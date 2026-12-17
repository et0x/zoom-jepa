"""Local pre-flight unit tests for Track W4 (`OGBench-Cube`) solver protocol & choke-point zoom."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Protocol, runtime_checkable

import torch

from zoom_jepa.cube_runner import CubeSubgoalSolver
from zoom_jepa.planners import SubgoalProposal


def test_cube_subgoal_solver_protocol_and_choke_zoom() -> None:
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

    class _DummyL1(torch.nn.Module):
        def encode(self, d: dict, key: str = "pixels") -> dict:
            b = d[key].shape[0]
            return {"embed_0": torch.zeros(b, 1, 8)}

    class _DummyHJEPA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = _DummyL1()

        def get_level(self, lv: int) -> torch.nn.Module:
            return self.l1

    class _DummyInner:
        action_dim = 25
        n_envs = 2
        horizon = 2
        torch_gen = torch.Generator()
        solve_records = []
        calls = 0

        def configure(self, *, action_space: Any, n_envs: int, config: Any, level: int = 1) -> None:
            self.n_envs = n_envs

        def solve(self, info_dict: dict, **kwargs: Any) -> dict:
            self.calls += 1
            b = info_dict["embed_0"].shape[0]
            # Return huge error on call 1 to trigger choke-point zoom, small error on call 2
            pred = torch.full((b, 3, 8), 10.0 if self.calls == 1 else 0.0)
            return {"actions": torch.zeros(b, 2, 25), "predictions": {"predicted_embed_0": pred}}

    class _DummyPlanner:
        def reset_episode(self, z_goal: torch.Tensor) -> None:
            self.z_goal = z_goal

        def propose_subgoal(self, z_cur: torch.Tensor) -> SubgoalProposal:
            return SubgoalProposal(
                target_emb=torch.zeros(1, 8),
                horizon_eff=2,
                est_steps_to_goal=4.0,
                est_steps_to_target=2.0,
                zoom_depth=1,
            )

        def refine_if_difficult(self, z_cur: torch.Tensor, prop: SubgoalProposal, cost: float) -> SubgoalProposal | None:
            if cost > 10.0:
                return SubgoalProposal(
                    target_emb=torch.ones(1, 8),
                    horizon_eff=1,
                    est_steps_to_goal=4.0,
                    est_steps_to_target=1.0,
                    zoom_depth=2,
                    extra_zoom_triggered=True,
                )
            return None

    inner = _DummyInner()
    solver = CubeSubgoalSolver(
        hjepa_model=_DummyHJEPA(),
        inner_solver=inner,
        planner_factory=lambda i: _DummyPlanner(),
        fixed_horizon=2,
        receding_horizon=1,
        enable_adaptive_horizon=True,
        enable_choke_zoom=True,
        device="cpu",
    )
    assert isinstance(solver, _SWMSolverProtocol)
    solver.configure(action_space=None, n_envs=2, config=SimpleNamespace(action_block=5))
    info = {"pixels": torch.zeros(2, 1, 3, 8, 8), "goal": torch.zeros(2, 1, 3, 8, 8)}
    out = solver.solve(info, steps_taken=0, eval_budget=30)
    assert out["actions"].shape == (2, 2, 25)
    assert inner.calls == 2, f"Expected choke-point re-solve (2 calls), got {inner.calls}"
    assert solver.telemetry["extra_zoom_count"] == 2
