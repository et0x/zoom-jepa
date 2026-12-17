"""Unit tests for Track W (`Zoom-JEPA` Option 2: Quasimetric Distance, Multimodal Flow Midpoint, Adaptive Zoom Planner)."""

from __future__ import annotations

import numpy as np
import torch

from zoom_jepa.models import (
    ConditionalMidpointFlow,
    DeterministicMSEMidpoint,
    QuasimetricStepDistance,
    train_midpoint_model,
    train_quasimetric_distance,
)
from zoom_jepa.planners import (
    FlatDirectPlanner,
    ShortHopsPAT006Planner,
    ZoomJEPAPlanner,
)


def test_quasimetric_axioms_exact_triangle_and_asymmetry() -> None:
    torch.manual_seed(0)
    D = 32
    qm = QuasimetricStepDistance(latent_dim=D, hidden_dim=64, n_blocks=2, num_groups=16, group_size=4)
    qm.eval()

    N = 1000
    a = torch.randn(N, D)
    b = torch.randn(N, D)
    c = torch.randn(N, D)

    with torch.no_grad():
        d_aa = qm(a, a)
        d_ab = qm(a, b)
        d_ba = qm(b, a)
        d_bc = qm(b, c)
        d_ac = qm(a, c)

    # 1. Identity of indiscernibles: d(a, a) == 0 identically
    assert float(d_aa.abs().max().item()) == 0.0
    # 2. Non-negativity
    assert float(d_ab.min().item()) >= 0.0
    # 3. Genuine asymmetry (directed physics)
    assert float((d_ab - d_ba).abs().mean().item()) > 1e-3
    # 4. Exact triangle inequality everywhere in R^D
    violations = (d_ac - (d_ab + d_bc) > 1e-5).sum().item()
    assert int(violations) == 0, f"Triangle inequality violated {violations} times!"


def test_quasimetric_recovers_directed_step_distance_on_heldout_trajectories() -> None:
    rng = np.random.default_rng(7)
    D = 16
    # Embed a 1D directed nonlinear curve in R^16 so raw L2 saturates/folds (like sin/cos circle arc)
    n_eps = 40
    ep_len = 20
    zs, ep_ids, step_ids = [], [], []
    proj = rng.normal(0.0, 1.0, size=(3, D)).astype(np.float32)
    proj /= np.linalg.norm(proj, axis=1, keepdims=True)
    for ep in range(n_eps):
        phase = rng.uniform(0.0, 0.3)
        for t in range(ep_len):
            ang = phase + 0.14 * t
            base = np.array([np.cos(ang), np.sin(ang), 0.15 * t], dtype=np.float32)
            z = base @ proj + rng.normal(0.0, 0.01, size=(D,)).astype(np.float32)
            zs.append(z)
            ep_ids.append(ep)
            step_ids.append(t)

    z_all = torch.from_numpy(np.stack(zs, axis=0))
    ep_arr = np.asarray(ep_ids, dtype=np.int64)
    st_arr = np.asarray(step_ids, dtype=np.int64)

    # Hold out last 8 episodes strictly
    tr_mask = ep_arr < 32
    val_eps = [z_all[ep_arr == e] for e in range(32, 40)]

    qm, logs = train_quasimetric_distance(
        z_all[tr_mask],
        ep_arr[tr_mask],
        st_arr[tr_mask],
        z_val_eps=val_eps,
        steps=450,
        batch_size=256,
        max_span=18,
        d_cap=20.0,
        hidden_dim=64,
        n_blocks=2,
        seed=0,
        device="cpu",
    )
    assert logs["qm/val_spearman"] >= 0.90, f"Low held-out Spearman: {logs}"
    # Forward distance should be smaller than backward distance along the directed trajectory
    with torch.no_grad():
        ep0 = val_eps[0]
        d_fwd = float(qm(ep0[0:1], ep0[10:11]).item())
        d_bwd = float(qm(ep0[10:11], ep0[0:1]).item())
    assert d_fwd < d_bwd, f"Expected asymmetric forward < backward, got fwd={d_fwd}, bwd={d_bwd}"


def test_bimodal_obstacle_flow_beats_mse_midpoint() -> None:
    """Classic bimodal obstacle test: top detour (+1) vs bottom detour (-1) around wall at (0, 0)."""
    rng = np.random.default_rng(123)
    D = 4
    n_eps = 120
    ep_len = 9  # t=0..8, midpoint at t=4 is either (0, +1) or (0, -1)
    zs, ep_ids, step_ids = [], [], []
    for ep in range(n_eps):
        sign = 1.0 if (ep % 2 == 0) else -1.0
        for t in range(ep_len):
            u = t / float(ep_len - 1)  # 0..1
            x = -1.0 + 2.0 * u
            y = sign * np.sin(np.pi * u)  # peaks at ±1 at u=0.5!
            # Exact shared start/goal endpoints (t=0, t=8) so top & bottom detours share identical conditioning!
            noise = 0.0 if t in (0, ep_len - 1) else rng.normal(0.0, 0.02, size=(D,)).astype(np.float32)
            z = np.array([x, y, 0.0, 0.0], dtype=np.float32) + noise
            zs.append(z)
            ep_ids.append(ep)
            step_ids.append(t)

    z_all = torch.from_numpy(np.stack(zs, axis=0))
    ep_arr = np.asarray(ep_ids, dtype=np.int64)
    st_arr = np.asarray(step_ids, dtype=np.int64)

    mse_m, _ = train_midpoint_model(
        z_all, ep_arr, st_arr, mode="mse", steps=300, batch_size=256, min_span=8, max_span=8,
        hidden_dim=64, n_blocks=2, seed=0, device="cpu"
    )
    flow_m, _ = train_midpoint_model(
        z_all, ep_arr, st_arr, mode="flow", steps=500, batch_size=256, min_span=8, max_span=8,
        hidden_dim=64, n_blocks=2, seed=0, device="cpu"
    )

    za = torch.tensor([[-1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    zb = torch.tensor([[+1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    d8 = torch.tensor([8.0], dtype=torch.float32)

    with torch.no_grad():
        mse_mid = mse_m.sample_candidates(za, zb, d8)[0, 0]
        gen = torch.Generator().manual_seed(99)
        flow_mids = flow_m.sample_candidates(za, zb, d8, num_samples=16, ode_steps=12, generator=gen)[0]

    # MSE collapses into the forbidden wall at y ≈ 0!
    assert abs(float(mse_mid[1].item())) < 0.30, f"Expected MSE wall-averaging, got y={mse_mid[1].item()}"
    # Flow samples crisp off-wall routes (both top and bottom modes!)
    flow_abs_y = flow_mids[:, 1].abs().mean().item()
    assert flow_abs_y > 0.65, f"Expected Flow samples near ±1, got mean |y|={flow_abs_y}"


def test_zoom_planner_lazy_stack_adaptive_horizon_and_difficulty_zoom() -> None:
    # Deterministic linear toy world z in R^4 where x in [0, 15] represents true block steps
    class _OracleDist(QuasimetricStepDistance):
        def __init__(self) -> None:
            super().__init__(latent_dim=4, hidden_dim=16, n_blocks=1, num_groups=4, group_size=2)

        def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
            return (z_b[..., 0] - z_a[..., 0]).clamp_min(0.0) + 0.5 * (z_a[..., 0] - z_b[..., 0]).clamp_min(0.0)

        def encode_quasimetric(self, z: torch.Tensor) -> torch.Tensor:
            return z

        def distance_from_encoded(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            return (v[..., 0] - u[..., 0]).clamp_min(0.0) + 0.5 * (u[..., 0] - v[..., 0]).clamp_min(0.0)

    class _OracleMid(torch.nn.Module):
        is_flow = True

        def sample_candidates(self, z_a, z_b, d_hat, num_samples=8, ode_steps=8, generator=None):
            mid = 0.5 * (z_a + z_b)
            # Emit exact midpoint + noisy candidates; quasimetric scoring must choose exact midpoint!
            offsets = torch.linspace(-2.0, 2.0, num_samples, device=z_a.device).reshape(1, num_samples, 1)
            cands = mid.unsqueeze(1).expand(-1, num_samples, -1).clone()
            cands[..., 0:1] = cands[..., 0:1] + offsets
            cands[:, 0, :] = mid  # Candidate 0 is exact balanced midpoint
            return cands

    qm = _OracleDist()
    mid = _OracleMid()
    planner = ZoomJEPAPlanner(
        qm,
        mid,
        d1_ref=1.0,
        h_max=5.5,
        h_min=2.2,
        horizon_max=5,
        horizon_min=2,
        use_persistent_stack=True,
        use_adaptive_horizon=True,
        use_difficulty_zoom=True,
        zoom_cost_mult=1.35,
    )
    z0 = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    z_goal = torch.tensor([[15.0, 0.0, 0.0, 0.0]])
    planner.reset_episode(z_goal)

    # 1. Lazy coarse-to-fine bisection: 15 -> 7.5 -> 3.75 (depth=2), adaptive H_eff=4!
    prop = planner.propose_subgoal(z0)
    assert prop.zoom_depth == 2
    assert abs(float(prop.target_emb[0, 0].item()) - 3.75) < 0.25
    assert prop.horizon_eff == 4

    # 2. Low CEM cost -> NO extra zoom
    assert planner.refine_if_difficult(z0, prop, cem_cost=0.5) is None

    # 3. High CEM cost (> 1.35 * 1.0^2) -> triggers extra zoom to ~1.875 and H_eff=2!
    refined = planner.refine_if_difficult(z0, prop, cem_cost=3.0)
    assert refined is not None
    assert refined.extra_zoom_triggered is True
    assert refined.zoom_depth == 3
    assert refined.horizon_eff == 2
    assert float(refined.target_emb[0, 0].item()) < 2.2

    # 4. Reaching/bypassing intermediate milestones pops cleanly all the way to z_goal
    z_near_goal = torch.tensor([[12.5, 0.0, 0.0, 0.0]])
    prop_end = planner.propose_subgoal(z_near_goal)
    assert prop_end.zoom_depth == 0
    assert abs(float(prop_end.target_emb[0, 0].item()) - 15.0) < 1e-4
    assert prop_end.horizon_eff == 3


def test_short_hops_pat006_and_flat_planners() -> None:
    # 5 straight episodes of length 20 in R^4
    zs, ep_ids, step_ids = [], [], []
    for ep in range(5):
        for t in range(20):
            zs.append([float(t), 0.05 * ep, 0.0, 0.0])
            ep_ids.append(ep)
            step_ids.append(t)
    z_np = np.asarray(zs, dtype=np.float32)
    ep_np = np.asarray(ep_ids, dtype=np.int64)
    st_np = np.asarray(step_ids, dtype=np.int64)

    flat = FlatDirectPlanner(horizon=5)
    z_goal = torch.tensor([[19.0, 0.0, 0.0, 0.0]])
    z_start = torch.tensor([[0.0, 0.0, 0.0, 0.0]])
    flat.reset_episode(z_goal)
    p_flat = flat.propose_subgoal(z_start)
    assert float(p_flat.target_emb[0, 0].item()) == 19.0

    sh = ShortHopsPAT006Planner(z_np, ep_np, st_np, hop_h=5, margin_m=2, device="cpu")
    sh.reset_episode(z_goal)
    p_sh = sh.propose_subgoal(z_start)
    assert p_sh.zoom_depth == 1
    assert 4.0 <= float(p_sh.target_emb[0, 0].item()) <= 6.0


def test_deterministic_episode_split_zero_leakage() -> None:
    from zoom_jepa.lewm_bridge import deterministic_episode_split

    rng = np.random.default_rng(0)
    ep_lens = rng.integers(30, 150, size=500, dtype=np.int64)
    tr, te = deterministic_episode_split(ep_lens, n_test_eps=50, min_test_len=85, max_train_eps=200, split_seed=42)
    assert len(te) == 50
    assert len(tr) == 200
    assert set(tr.tolist()).isdisjoint(set(te.tolist()))
    assert (ep_lens[te] >= 85).all()


def test_zoom_jepa_v2_scale_and_saturation_self_calibration() -> None:
    qm = QuasimetricStepDistance(latent_dim=8, hidden_dim=16, n_blocks=1, num_groups=4, group_size=2)
    mid = ConditionalMidpointFlow(latent_dim=8, hidden_dim=16, n_blocks=1)

    # Unsaturated regime (Push-T-like: sat=0.25, qm_d_rand=49.2) -> preserves h_max=5.5 & adaptive H_min=2!
    p_unsat = ZoomJEPAPlanner(qm, mid, d1_ref=5.0, d_rand_ref=20.0, qm_d_rand=49.2)
    assert abs(p_unsat.h_max - 5.5) < 1e-6
    assert p_unsat.horizon_min == 2

    # Severely saturated regime (TwoRoom-like: sat=0.88, qm_d_rand=4.28) -> auto-scales h_max & H_min=5!
    p_sat = ZoomJEPAPlanner(qm, mid, d1_ref=17.2, d_rand_ref=19.5, qm_d_rand=4.28)
    assert p_sat.h_max < 2.5
    assert p_sat.horizon_min == 5


