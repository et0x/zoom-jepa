"""Head-to-Head Planners Sharing the Exact Same Frozen LeWM Encoder, Predictor, and CEM Solver:

1. `FlatDirectPlanner`: Direct `LeWM + CEM` aimed straight at `z_goal` (Baseline 1).
2. `ShortHopsPAT006Planner`: Exact `Short Hops, Long Plans` (`arXiv:2612.11606`, `PAT-006`)
   training-free topological replay graph (`k=8`, cutoff `2*d_1`, consec=1, jump `phi=2`,
   short hop `h=5`, margin `m=2`, saturation-aware direct veto `d_1 < 0.5*d_rand`) (Baseline 2).
3. `ZoomJEPAPlanner` (Option 2 — ZERO replay graph at test time!):
   - Purely learned `QuasimetricStepDistance` + `ConditionalMidpointFlow` (or `DeterministicMSEMidpoint`).
   - Adaptive coarse-to-fine recursive bisection of ONLY the left-most active segment.
   - Persistent lazy milestone stack across steps (prevents left/right route oscillation) with
     progress/surprise invalidation.
   - Adaptive local `CEM` horizon `H_eff = clamp(round(d_cur), 2, 5)` AND difficulty-triggered
     extra zoom (if `CEM` terminal cost > `tau_zoom * d_1^2` and `d_cur > 2.5`, split one level
     deeper before executing!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from zoom_jepa.graph import LatentShortHopGraph
from zoom_jepa.models import QuasimetricStepDistance


@dataclass
class SubgoalProposal:
    target_emb: torch.Tensor        # [1, D] float32 target latent for local CEM
    horizon_eff: int                # Effective local CEM horizon (2..5)
    est_steps_to_goal: float        # Estimated blocks to final goal
    est_steps_to_target: float      # Estimated blocks to chosen subgoal
    zoom_depth: int                 # Recursive split depth used (0 = direct goal)
    used_direct_veto: bool = False
    extra_zoom_triggered: bool = False
    direct_veto_goal: torch.Tensor | None = None    # Exact PAT-006 post-solver cost veto goal
    direct_veto_thresh: float | None = None         # Exact PAT-006 post-solver threshold (d_1^2)


class FlatDirectPlanner:
    """Unmodified direct `LeWM + CEM` baseline (always targets `z_goal` at fixed `H=5`)."""

    name = "Flat_LeWM_CEM"

    def __init__(self, horizon: int = 5) -> None:
        self.horizon = int(horizon)

    def reset_episode(self, z_goal: torch.Tensor) -> None:
        self._z_goal = z_goal.detach().float().reshape(1, -1)

    def propose_subgoal(self, z_cur: torch.Tensor) -> SubgoalProposal:
        return SubgoalProposal(
            target_emb=self._z_goal,
            horizon_eff=self.horizon,
            est_steps_to_goal=float(self.horizon),
            est_steps_to_target=float(self.horizon),
            zoom_depth=0,
        )

    def refine_if_difficult(
        self, z_cur: torch.Tensor, proposal: SubgoalProposal, cem_cost: float
    ) -> SubgoalProposal | None:
        return None


class ShortHopsPAT006Planner:
    """Exact `Short Hops, Long Plans` (`arXiv:2612.11606`, `PAT-006`) Topological Replay Graph Planner."""

    name = "ShortHops_PAT006"

    def __init__(
        self,
        z_train_nodes: np.ndarray,
        ep_ids: np.ndarray,
        step_ids: np.ndarray,
        *,
        k_nn: int = 8,
        phi_jump: float = 2.0,
        cutoff_mult: float = 2.0,
        hop_h: int = 5,
        margin_m: int = 2,
        horizon: int = 5,
        veto_mode: str = "exact_cost",
        attach_k: int = 8,
        charge_goal_dist: bool = True,
        device: torch.device | str = "cuda",
    ) -> None:
        self.hop_h = int(hop_h)
        self.margin_m = int(margin_m)
        self.horizon = int(horizon)
        self.veto_mode = str(veto_mode)  # "exact_cost" (arXiv:2612.11606) | "l2_proxy" | "none"
        self.attach_k = int(attach_k)
        self.charge_goal_dist = bool(charge_goal_dist)
        self.device = torch.device(device)
        self.graph = LatentShortHopGraph(
            z_train_nodes,
            ep_ids,
            step_ids,
            k_nn=k_nn,
            phi_jump=phi_jump,
            cutoff_mult=cutoff_mult,
            device=self.device,
        )
        self.d1 = float(self.graph.d1)
        self.sat_ratio = float(self.graph.sat_ratio)
        self.veto_allowed = bool(self.graph.veto_allowed)  # True iff d_1 < 0.5 * d_rand!
        self._z_goal = None
        self._goal_node: int = 0
        self._dist_to_goal: np.ndarray | None = None
        self._pred_to_goal: np.ndarray | None = None

    def clone(self, *, veto_override: bool | None = None) -> "ShortHopsPAT006Planner":
        """Share read-only graph & GPU node tensor across parallel env instances cleanly."""
        obj = object.__new__(ShortHopsPAT006Planner)
        obj.hop_h = self.hop_h
        obj.margin_m = self.margin_m
        obj.horizon = self.horizon
        obj.veto_mode = self.veto_mode
        obj.attach_k = self.attach_k
        obj.charge_goal_dist = self.charge_goal_dist
        obj.device = self.device
        obj.graph = self.graph
        obj.d1 = self.d1
        obj.sat_ratio = self.sat_ratio
        obj.veto_allowed = self.veto_allowed if veto_override is None else bool(veto_override)
        obj._z_goal = None
        obj._goal_node = 0
        obj._dist_to_goal = None
        obj._pred_to_goal = None
        return obj

    def reset_episode(self, z_goal: torch.Tensor) -> None:
        self._z_goal = z_goal.detach().float().reshape(1, -1).to(self.device)
        if self.attach_k > 1 or self.charge_goal_dist:
            # Reference short_hops/solver.py uses multi-source k-attach Dijkstra directly in propose_subgoal
            self._goal_node = -1
            self._dist_to_goal = None
            self._pred_to_goal = None
        else:
            g_idx, _ = self.graph.nearest_nodes(self._z_goal.cpu().numpy())
            self._goal_node = int(g_idx[0])
            self._dist_to_goal, self._pred_to_goal = self.graph.reverse_dijkstra_to_goal(
                self._goal_node, topological=True
            )

    def propose_subgoal(self, z_cur: torch.Tensor) -> SubgoalProposal:
        assert self._z_goal is not None
        zc = z_cur.detach().float().reshape(1, -1)
        if self.attach_k > 1 or self.charge_goal_dist:
            path, d_rem = self.graph.shortest_path_k_attach(
                zc,
                self._z_goal,
                attach_k=self.attach_k,
                charge_goal_dist=self.charge_goal_dist,
                topological=True,
            )
            if path is not None and np.isfinite(d_rem) and d_rem > float(self.hop_h + self.margin_m) and len(path) > 1:
                wp_node = path[min(self.hop_h, len(path) - 1)]
                z_wp = torch.from_numpy(self.graph.z_nodes[wp_node : wp_node + 1]).to(self.device, dtype=torch.float32)
                vmode = getattr(self, "veto_mode", "exact_cost")
                if self.veto_allowed and vmode == "l2_proxy":
                    d_direct = float((zc.to(self.device) - self._z_goal).norm().item())
                    d_wp = float((zc.to(self.device) - z_wp).norm().item())
                    if d_direct <= d_wp:
                        return SubgoalProposal(
                            target_emb=self._z_goal,
                            horizon_eff=self.horizon,
                            est_steps_to_goal=d_rem,
                            est_steps_to_target=d_rem,
                            zoom_depth=0,
                            used_direct_veto=True,
                        )
                return SubgoalProposal(
                    target_emb=z_wp,
                    horizon_eff=self.horizon,
                    est_steps_to_goal=d_rem,
                    est_steps_to_target=float(min(self.hop_h, len(path) - 1)),
                    zoom_depth=1,
                    direct_veto_goal=(self._z_goal if (self.veto_allowed and vmode == "exact_cost") else None),
                    direct_veto_thresh=(self.d1 ** 2 if (self.veto_allowed and vmode == "exact_cost") else None),
                )
            return SubgoalProposal(
                target_emb=self._z_goal,
                horizon_eff=self.horizon,
                est_steps_to_goal=d_rem if np.isfinite(d_rem) else float(self.horizon),
                est_steps_to_target=d_rem if np.isfinite(d_rem) else float(self.horizon),
                zoom_depth=0,
            )

        assert self._dist_to_goal is not None and self._pred_to_goal is not None
        u_idx, _ = self.graph.nearest_nodes(zc.cpu().numpy())
        u = int(u_idx[0])
        d_rem = float(self._dist_to_goal[u])
        if np.isfinite(d_rem) and d_rem > float(self.hop_h + self.margin_m):
            path = self.graph.trace_path_from_predecessors(u, self._goal_node, self._pred_to_goal, max_hops=self.hop_h + 2)
            if len(path) > 1:
                wp_node = path[min(self.hop_h, len(path) - 1)]
                z_wp = torch.from_numpy(self.graph.z_nodes[wp_node : wp_node + 1]).to(self.device, dtype=torch.float32)
                vmode = getattr(self, "veto_mode", "l2_proxy")
                if self.veto_allowed and vmode == "l2_proxy":
                    d_direct = float((zc.to(self.device) - self._z_goal).norm().item())
                    d_wp = float((zc.to(self.device) - z_wp).norm().item())
                    if d_direct <= d_wp:
                        return SubgoalProposal(
                            target_emb=self._z_goal,
                            horizon_eff=self.horizon,
                            est_steps_to_goal=d_rem,
                            est_steps_to_target=d_rem,
                            zoom_depth=0,
                            used_direct_veto=True,
                        )
                return SubgoalProposal(
                    target_emb=z_wp,
                    horizon_eff=self.horizon,
                    est_steps_to_goal=d_rem,
                    est_steps_to_target=float(min(self.hop_h, len(path) - 1)),
                    zoom_depth=1,
                    direct_veto_goal=(self._z_goal if (self.veto_allowed and vmode == "exact_cost") else None),
                    direct_veto_thresh=(self.d1 ** 2 if (self.veto_allowed and vmode == "exact_cost") else None),
                )
        return SubgoalProposal(
            target_emb=self._z_goal,
            horizon_eff=self.horizon,
            est_steps_to_goal=d_rem if np.isfinite(d_rem) else float(self.horizon),
            est_steps_to_target=d_rem if np.isfinite(d_rem) else float(self.horizon),
            zoom_depth=0,
        )

    def refine_if_difficult(
        self, z_cur: torch.Tensor, proposal: SubgoalProposal, cem_cost: float
    ) -> SubgoalProposal | None:
        return None


class ZoomJEPAPlanner:
    """Option 2: Purely Learned Adaptive Coarse-to-Fine Recursive-Midpoint Planner (ZERO Replay Graph!)."""

    def __init__(
        self,
        dist_model: QuasimetricStepDistance,
        mid_model: Any,
        *,
        d1_ref: float = 1.0,
        d_rand_ref: float | None = None,
        qm_d_rand: float | None = None,
        h_max: float = 5.5,
        h_min: float = 2.2,
        pop_thresh: float = 1.6,
        horizon_max: int = 5,
        horizon_min: int = 2,
        max_depth: int = 5,
        num_flow_samples: int = 8,
        ode_steps: int = 8,
        lambda_bal: float = 0.35,
        lambda_shrink: float = 1.0,
        use_persistent_stack: bool = True,
        use_adaptive_horizon: bool = True,
        use_difficulty_zoom: bool = True,
        zoom_cost_mult: float = 1.35,
        seed: int = 0,
        name: str = "ZoomJEPA_Flow_Adaptive",
    ) -> None:
        self.dist_model = dist_model.eval()
        self.mid_model = mid_model.eval()
        self.d1_ref = max(float(d1_ref), 1e-4)
        self.d_rand_ref = None if d_rand_ref is None else max(float(d_rand_ref), 1e-4)
        self.sat_ratio = None if self.d_rand_ref is None else (self.d1_ref / self.d_rand_ref)
        # Scale-invariant self-calibration from offline train_eps statistics (zero test leakage!)
        if qm_d_rand is not None and qm_d_rand > 0.0:
            self.h_max = float(min(h_max, 0.55 * float(qm_d_rand)))
            self.h_min = float(min(h_min, 0.30 * float(qm_d_rand)))
            self.pop_thresh = float(min(pop_thresh, 0.30 * float(qm_d_rand)))
        else:
            self.h_max = float(h_max)
            self.h_min = float(h_min)
            self.pop_thresh = float(pop_thresh)
        self.horizon_max = int(horizon_max)
        # Saturation-aware horizon floor (exact PAT-006 saturation boundary sat_ratio >= 0.5)
        if self.sat_ratio is not None and self.sat_ratio >= 0.5:
            self.horizon_min = int(horizon_max)
        else:
            self.horizon_min = int(horizon_min)
        self.max_depth = int(max_depth)
        self.num_flow_samples = int(num_flow_samples)
        self.ode_steps = int(ode_steps)
        self.lambda_bal = float(lambda_bal)
        self.lambda_shrink = float(lambda_shrink)
        self.use_persistent_stack = bool(use_persistent_stack)
        self.use_adaptive_horizon = bool(use_adaptive_horizon)
        self.use_difficulty_zoom = bool(use_difficulty_zoom)
        self.zoom_cost_mult = float(zoom_cost_mult)
        self.name = str(name)
        self.device = next(dist_model.parameters()).device
        self._gen = torch.Generator(device=self.device).manual_seed(int(seed) + 777)

        self._stack: list[torch.Tensor] = []  # [z_goal, coarse_mid, ..., finest_subgoal]
        self._prev_dist_to_top: float | None = None
        self._stall_count: int = 0

    @torch.no_grad()
    def _est_dist(self, z_a: torch.Tensor, z_b: torch.Tensor) -> float:
        return float(self.dist_model(z_a.to(self.device), z_b.to(self.device)).item())

    @torch.no_grad()
    def _best_midpoint(self, z_a: torch.Tensor, z_b: torch.Tensor, d_ab: float) -> torch.Tensor:
        """Sample `K` multimodal flow midpoints and pick shortest balanced valid split via `d_theta`."""
        za = z_a.to(self.device, dtype=torch.float32).reshape(1, -1)
        zb = z_b.to(self.device, dtype=torch.float32).reshape(1, -1)
        d_t = torch.tensor([d_ab], device=self.device, dtype=torch.float32)
        cands = self.mid_model.sample_candidates(
            za,
            zb,
            d_t,
            num_samples=self.num_flow_samples if getattr(self.mid_model, "is_flow", False) else 1,
            ode_steps=self.ode_steps,
            generator=self._gen,
        )[0]  # [K, D]
        K = cands.shape[0]
        if K == 1:
            return cands[:1]

        u_a = self.dist_model.encode_quasimetric(za).expand(K, -1, -1)
        u_b = self.dist_model.encode_quasimetric(zb).expand(K, -1, -1)
        u_c = self.dist_model.encode_quasimetric(cands)
        d_ac = self.dist_model.distance_from_encoded(u_a, u_c)  # [K]
        d_cb = self.dist_model.distance_from_encoded(u_c, u_b)  # [K]

        shrink_pen = torch.relu(torch.maximum(d_ac, d_cb) - 0.85 * max(d_ab, 1.0))
        score = d_ac + d_cb + self.lambda_bal * (d_ac - d_cb).abs() + self.lambda_shrink * shrink_pen
        best_i = int(score.argmin().item())
        return cands[best_i : best_i + 1]

    def _choose_horizon(self, d_cur: float) -> int:
        if not self.use_adaptive_horizon:
            return self.horizon_max
        return int(max(self.horizon_min, min(self.horizon_max, int(math.floor(d_cur + 0.5)))))

    def reset_episode(self, z_goal: torch.Tensor) -> None:
        zg = z_goal.detach().float().reshape(1, -1).to(self.device)
        self._stack = [zg]
        self._prev_dist_to_top = None
        self._stall_count = 0

    @torch.no_grad()
    def propose_subgoal(self, z_cur: torch.Tensor) -> SubgoalProposal:
        assert len(self._stack) >= 1, "Call reset_episode(z_goal) first"
        zc = z_cur.detach().float().reshape(1, -1).to(self.device)
        z_goal = self._stack[0]
        d_goal = self._est_dist(zc, z_goal)

        if not self.use_persistent_stack:
            self._stack = [z_goal]
        else:
            # 1. Pop reached OR already-bypassed intermediate milestones (leaving z_goal always at index 0)
            while len(self._stack) > 1:
                z_top = self._stack[-1]
                z_parent = self._stack[-2]
                d_top = self._est_dist(zc, z_top)
                d_parent = self._est_dist(zc, z_parent)
                l2_top = float((zc - z_top).norm().item())
                reached = (d_top <= self.pop_thresh) or (l2_top <= 0.9 * self.d1_ref)
                bypassed = (d_parent <= min(self.h_max, d_top + 0.35)) or (d_parent <= min(2.5, self.h_max * 0.85))
                if reached or bypassed:
                    self._stack.pop()
                    self._prev_dist_to_top = None
                    self._stall_count = 0
                else:
                    break

            # 2. Surprise / stall invalidation: if we stopped making progress toward top subgoal, re-plan cleanly!
            if len(self._stack) > 1:
                d_top = self._est_dist(zc, self._stack[-1])
                if self._prev_dist_to_top is not None and d_top >= self._prev_dist_to_top - 0.15:
                    self._stall_count += 1
                else:
                    self._stall_count = 0
                if self._stall_count >= 2:
                    self._stack.pop()
                    self._prev_dist_to_top = None
                    self._stall_count = 0

        # 3. Lazy Coarse-to-Fine Recursive Bisection of ONLY the left-most segment!
        depth = len(self._stack) - 1
        while depth < self.max_depth:
            z_top = self._stack[-1]
            d_top = self._est_dist(zc, z_top)
            if d_top <= self.h_max:
                break
            z_mid = self._best_midpoint(zc, z_top, d_top)
            d_mid = self._est_dist(zc, z_mid)
            # Guard against non-shrinking degenerate split
            if d_mid >= 0.95 * d_top:
                break
            self._stack.append(z_mid)
            depth += 1

        z_tgt = self._stack[-1]
        d_tgt = self._est_dist(zc, z_tgt)
        self._prev_dist_to_top = d_tgt
        return SubgoalProposal(
            target_emb=z_tgt,
            horizon_eff=self._choose_horizon(d_tgt),
            est_steps_to_goal=d_goal,
            est_steps_to_target=d_tgt,
            zoom_depth=len(self._stack) - 1,
        )

    @torch.no_grad()
    def refine_if_difficult(
        self, z_cur: torch.Tensor, proposal: SubgoalProposal, cem_cost: float
    ) -> SubgoalProposal | None:
        """Adaptive choke-point extra zoom: if local CEM struggles on a medium hop, split 1 level finer!"""
        if not self.use_difficulty_zoom:
            return None
        if len(self._stack) - 1 >= self.max_depth:
            return None
        if proposal.est_steps_to_target <= self.h_min:
            return None
        cost_thresh = self.zoom_cost_mult * (self.d1_ref ** 2)
        if self.d_rand_ref is not None:
            cost_thresh = min(cost_thresh, 0.65 * (self.d_rand_ref ** 2))
        if float(cem_cost) <= cost_thresh:
            return None

        zc = z_cur.detach().float().reshape(1, -1).to(self.device)
        z_top = self._stack[-1]
        z_mid = self._best_midpoint(zc, z_top, proposal.est_steps_to_target)
        d_mid = self._est_dist(zc, z_mid)
        if d_mid >= 0.92 * proposal.est_steps_to_target:
            return None
        if self.use_persistent_stack:
            self._stack.append(z_mid)
            self._prev_dist_to_top = d_mid
        return SubgoalProposal(
            target_emb=z_mid,
            horizon_eff=self._choose_horizon(d_mid),
            est_steps_to_goal=proposal.est_steps_to_goal,
            est_steps_to_target=d_mid,
            zoom_depth=proposal.zoom_depth + 1,
            extra_zoom_triggered=True,
        )
