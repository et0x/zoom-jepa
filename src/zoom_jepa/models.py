"""Core Neural Modules for Option 2 (`Zoom-JEPA`):

1. `QuasimetricStepDistance`: Exact-triangle-inequality asymmetric Interval/Max-ReLU
   Quasimetric Network `d_theta(z_a, z_b) -> R_+` trained via QRL-style 1-step anchor,
   within-episode expectile upper-bound, and cross-episode push-apart losses.
   Guarantees:
     - `d(z, z) == 0.0` identically
     - `d(z_a, z_b) >= 0.0` everywhere
     - `d(z_a, z_b) != d(z_b, z_a)` (captures irreversible Push-T contacts)
     - `d(z_a, z_c) <= d(z_a, z_b) + d(z_b, z_c)` identically everywhere in `R^D`!

2. `ConditionalMidpointFlow`: Zero-BN AdaLN Conditional Flow Matching generator
   `P_psi(z_mid | z_a, z_b, d_hat)` that samples `K` crisp on-manifold multimodal
   midpoints in parallel (~15 ms eager PyTorch) and ranks them by shortest balanced quasimetric path.

3. `DeterministicMSEMidpoint`: Width- and depth-matched deterministic MSE midpoint head
   without AdaLN/time conditioning (4.60M--4.99M vs. 8.63M--9.13M params; Ablation A —
   isolates causal value of multimodal Flow Matching on bimodal detours).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import torch
from torch import nn
import torch.nn.functional as F


class _SinusoidalTimeEmbed(nn.Module):
    def __init__(self, dim: int, scale: float = 100.0) -> None:
        super().__init__()
        self.dim = int(dim)
        self.scale = float(scale)
        self.mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, self.dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = (t.float() * self.scale)[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb.to(dtype=self.mlp[0].weight.dtype))


class _AdaLNResBlock(nn.Module):
    """Zero-BN AdaLN-Zero residual MLP block for conditional latent flow matching."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 3 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        with torch.no_grad():
            self.ada[-1].bias[2 * dim :].fill_(0.5)  # Live residual gate from step 1

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = self.fc2(F.gelu(self.fc1(h)))
        return x + gate * h


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class QuasimetricStepDistance(nn.Module):
    """Exact-triangle-inequality asymmetric quasimetric temporal step-count estimator `d(z_a, z_b)`.

    Maps standardized latent `z -> u in R^{K_q x G_q}` and computes:
        d(u, v) = alpha * sum_k w_k * [0.5 * max_j ReLU(u_{k,j} - v_{k,j})
                                     + 0.5 * mean_j ReLU(u_{k,j} - v_{k,j})]
    with strictly positive weights `w_k = softplus(raw_w_k)`.
    Both `max_j ReLU(.)` and `mean_j ReLU(.)` satisfy:
      1. `d(u, u) == 0`
      2. `d(u, v) >= 0`
      3. Exact triangle inequality `d(u, z) <= d(u, v) + d(v, z)` for ALL `u, v, z`!
      4. Asymmetry `d(u, v) != d(v, u)` (directed physics!).
    """

    def __init__(
        self,
        latent_dim: int = 192,
        hidden_dim: int = 512,
        n_blocks: int = 3,
        num_groups: int = 64,
        group_size: int = 8,
        rev_leak: float = 0.0,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.num_groups = int(num_groups)
        self.group_size = int(group_size)
        self.rev_leak = float(rev_leak)
        out_dim = self.num_groups * self.group_size

        self.register_buffer("z_mean", torch.zeros(1, self.latent_dim, dtype=torch.float32))
        self.register_buffer("z_std", torch.ones(1, self.latent_dim, dtype=torch.float32))

        self.in_proj = nn.Linear(self.latent_dim, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, out_dim)
        self.raw_group_weights = nn.Parameter(torch.zeros(self.num_groups))
        self.raw_scale = nn.Parameter(torch.tensor(0.0))

    @torch.no_grad()
    def set_normalizer(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.reshape(1, -1).float())
        self.z_std.copy_(z_std.reshape(1, -1).float().clamp_min(1e-4))

    def encode_quasimetric(self, z: torch.Tensor) -> torch.Tensor:
        zn = (z.float() - self.z_mean) / self.z_std
        h = self.in_proj(zn)
        for blk in self.blocks:
            h = blk(h)
        u = self.out_proj(self.out_norm(h))
        return u.reshape(*z.shape[:-1], self.num_groups, self.group_size)

    def distance_from_encoded(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        diff = F.relu(u - v)  # [..., K_q, G_q]
        if self.rev_leak > 0.0:
            # Exact subadditive asymmetric norm (ReLU(x) + eps*ReLU(-x)): exact triangle inequality + zero dead-ReLU!
            diff = diff + self.rev_leak * F.relu(v - u)
        d_max = diff.max(dim=-1).values
        d_mean = diff.mean(dim=-1)
        w = F.softplus(self.raw_group_weights) / float(self.num_groups)
        scale = F.softplus(self.raw_scale) + 1e-3
        return scale * ((0.5 * d_max + 0.5 * d_mean) * w).sum(dim=-1)

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        u = self.encode_quasimetric(z_a)
        v = self.encode_quasimetric(z_b)
        return self.distance_from_encoded(u, v)


class ConditionalMidpointFlow(nn.Module):
    """Multimodal AdaLN Conditional Flow Matching generator `P_psi(z_mid | z_a, z_b, d_hat)`."""

    def __init__(
        self,
        latent_dim: int = 192,
        hidden_dim: int = 512,
        n_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.is_flow = True

        self.register_buffer("z_mean", torch.zeros(1, self.latent_dim, dtype=torch.float32))
        self.register_buffer("z_std", torch.ones(1, self.latent_dim, dtype=torch.float32))

        self.x_proj = nn.Linear(self.latent_dim, hidden_dim)
        self.cond_proj = nn.Sequential(
            nn.Linear(3 * self.latent_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.tau_embed = _SinusoidalTimeEmbed(hidden_dim, scale=100.0)
        self.blocks = nn.ModuleList([_AdaLNResBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, self.latent_dim)

    @torch.no_grad()
    def set_normalizer(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.reshape(1, -1).float())
        self.z_std.copy_(z_std.reshape(1, -1).float().clamp_min(1e-4))

    def _norm(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.z_mean) / self.z_std

    def _denorm(self, zn: torch.Tensor) -> torch.Tensor:
        return zn * self.z_std + self.z_mean

    def forward_velocity(
        self,
        x_tau: torch.Tensor,
        tau: torch.Tensor,
        z_a_n: torch.Tensor,
        z_b_n: torch.Tensor,
        d_feat: torch.Tensor,
    ) -> torch.Tensor:
        cond_in = torch.cat([z_a_n, z_b_n, z_b_n - z_a_n, d_feat], dim=-1)
        cond = self.cond_proj(cond_in) + self.tau_embed(tau)
        h = self.x_proj(x_tau)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_proj(self.out_norm(h))

    def compute_loss(
        self,
        z_a: torch.Tensor,
        z_mid: torch.Tensor,
        z_b: torch.Tensor,
        d_span: torch.Tensor,
    ) -> torch.Tensor:
        B = z_a.shape[0]
        za_n = self._norm(z_a)
        zb_n = self._norm(z_b)
        zm_n = self._norm(z_mid)
        d_feat = torch.log1p(d_span.float().clamp_min(0.0)).unsqueeze(-1)

        # Logit-normal tau emphasizes informative mid-trajectory transport
        tau = torch.sigmoid(torch.randn(B, device=z_a.device, dtype=torch.float32))
        eps = torch.randn_like(zm_n)
        x_tau = (1.0 - tau[:, None]) * eps + tau[:, None] * zm_n
        v_tgt = zm_n - eps
        v_pred = self.forward_velocity(x_tau, tau, za_n, zb_n, d_feat)
        return F.mse_loss(v_pred, v_tgt)

    @torch.no_grad()
    def sample_candidates(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        d_hat: torch.Tensor,
        *,
        num_samples: int = 8,
        ode_steps: int = 8,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample `K` candidate midpoint latents `[B, K, D]` in parallel using Heun ODE."""
        B, D = z_a.shape
        K = int(num_samples)
        za_n = self._norm(z_a).unsqueeze(1).expand(B, K, D).reshape(B * K, D)
        zb_n = self._norm(z_b).unsqueeze(1).expand(B, K, D).reshape(B * K, D)
        d_feat = torch.log1p(d_hat.float().clamp_min(0.0)).reshape(B, 1, 1).expand(B, K, 1).reshape(B * K, 1)

        x = torch.randn((B * K, D), device=z_a.device, dtype=torch.float32, generator=generator)
        dt = 1.0 / float(max(ode_steps, 1))
        for s in range(ode_steps):
            t0 = torch.full((B * K,), s * dt, device=z_a.device, dtype=torch.float32)
            v0 = self.forward_velocity(x, t0, za_n, zb_n, d_feat)
            if s < ode_steps - 1:
                x_eul = x + dt * v0
                t1 = torch.full((B * K,), (s + 1) * dt, device=z_a.device, dtype=torch.float32)
                v1 = self.forward_velocity(x_eul, t1, za_n, zb_n, d_feat)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0
        return self._denorm(x).reshape(B, K, D)


class DeterministicMSEMidpoint(nn.Module):
    """Width- and depth-matched deterministic MSE midpoint baseline without AdaLN/time conditioning (4.60M--4.99M vs. 8.63M--9.13M params; Ablation A)."""

    def __init__(
        self,
        latent_dim: int = 192,
        hidden_dim: int = 512,
        n_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.is_flow = False
        self.register_buffer("z_mean", torch.zeros(1, self.latent_dim, dtype=torch.float32))
        self.register_buffer("z_std", torch.ones(1, self.latent_dim, dtype=torch.float32))

        self.in_proj = nn.Linear(3 * self.latent_dim + 1, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out_proj = nn.Linear(hidden_dim, self.latent_dim)

    @torch.no_grad()
    def set_normalizer(self, z_mean: torch.Tensor, z_std: torch.Tensor) -> None:
        self.z_mean.copy_(z_mean.reshape(1, -1).float())
        self.z_std.copy_(z_std.reshape(1, -1).float().clamp_min(1e-4))

    def _norm(self, z: torch.Tensor) -> torch.Tensor:
        return (z.float() - self.z_mean) / self.z_std

    def _denorm(self, zn: torch.Tensor) -> torch.Tensor:
        return zn * self.z_std + self.z_mean

    def predict(self, z_a: torch.Tensor, z_b: torch.Tensor, d_span: torch.Tensor) -> torch.Tensor:
        za_n = self._norm(z_a)
        zb_n = self._norm(z_b)
        d_feat = torch.log1p(d_span.float().clamp_min(0.0)).unsqueeze(-1)
        h = self.in_proj(torch.cat([za_n, zb_n, zb_n - za_n, d_feat], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self._denorm(self.out_proj(self.out_norm(h)))

    def compute_loss(
        self,
        z_a: torch.Tensor,
        z_mid: torch.Tensor,
        z_b: torch.Tensor,
        d_span: torch.Tensor,
    ) -> torch.Tensor:
        za_n = self._norm(z_a)
        zb_n = self._norm(z_b)
        zm_n = self._norm(z_mid)
        d_feat = torch.log1p(d_span.float().clamp_min(0.0)).unsqueeze(-1)
        h = self.in_proj(torch.cat([za_n, zb_n, zb_n - za_n, d_feat], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        pred_n = self.out_proj(self.out_norm(h))
        return F.mse_loss(pred_n, zm_n)

    @torch.no_grad()
    def sample_candidates(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
        d_hat: torch.Tensor,
        *,
        num_samples: int = 1,
        ode_steps: int = 1,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        pred = self.predict(z_a, z_b, d_hat)
        return pred.unsqueeze(1)


# ---------------------------------------------------------------------------
# Fast Vectorized Latent Trajectory Samplers & Trainers (ZERO Image Decoding!)
# ---------------------------------------------------------------------------


def _build_episode_index_arrays(
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(ep_starts, ep_lens, consec_src_indices)` for fast O(1) vectorized span sampling."""
    n = len(ep_ids)
    # Identify contiguous episode blocks
    change = np.nonzero(ep_ids[1:] != ep_ids[:-1])[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [n]])
    lens = ends - starts
    # Valid consecutive transitions (same episode, step_id + 1)
    same_next = (ep_ids[:-1] == ep_ids[1:]) & (step_ids[1:] == step_ids[:-1] + 1)
    consec_src = np.nonzero(same_next)[0]
    return starts.astype(np.int64), lens.astype(np.int64), consec_src.astype(np.int64)


def train_quasimetric_distance(
    z_train: torch.Tensor,         # [N, D] float32 on device (strictly train_eps ONLY!)
    ep_ids: np.ndarray,            # [N] int64
    step_ids: np.ndarray,          # [N] int64
    *,
    z_val_eps: list[torch.Tensor] | None = None,  # Optional held-out trajectories for Spearman telemetry
    steps: int = 6000,
    batch_size: int = 1024,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    max_span: int = 24,
    d_cap: float = 24.0,
    push_weight: float = 0.25,
    hidden_dim: int = 512,
    n_blocks: int = 3,
    rev_leak: float = 0.0,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> tuple[QuasimetricStepDistance, dict[str, float]]:
    """Train exact-triangle-inequality `QuasimetricStepDistance` strictly on offline `train_eps` latents."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    z_dev = z_train.to(device=dev, dtype=torch.float32)
    N, D = z_dev.shape

    starts_np, lens_np, consec_np = _build_episode_index_arrays(ep_ids, step_ids)
    valid_ep_mask = lens_np >= 3
    v_starts = torch.from_numpy(starts_np[valid_ep_mask]).to(dev)
    v_lens = torch.from_numpy(lens_np[valid_ep_mask]).to(dev)
    consec_src = torch.from_numpy(consec_np).to(dev)
    n_veps = int(v_starts.numel())
    n_consec = int(consec_src.numel())
    assert n_veps > 0 and n_consec > 0, "Need valid multi-step episodes to train QuasimetricStepDistance"

    model = QuasimetricStepDistance(
        latent_dim=D, hidden_dim=hidden_dim, n_blocks=n_blocks, rev_leak=rev_leak
    ).to(dev)
    model.set_normalizer(z_dev.mean(dim=0), z_dev.std(dim=0, unbiased=False))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    g = torch.Generator(device=dev).manual_seed(seed + 101)
    model.train()
    last_logs: dict[str, float] = {}

    for st in range(1, steps + 1):
        # 1. Consecutive 1-step anchor pairs (d(z_t, z_{t+1}) ~ 1.0, upper bound <= 1.0)
        c_idx = consec_src[torch.randint(0, n_consec, (batch_size,), device=dev, generator=g)]
        u_c0 = model.encode_quasimetric(z_dev[c_idx])
        u_c1 = model.encode_quasimetric(z_dev[c_idx + 1])
        d_1 = model.distance_from_encoded(u_c0, u_c1)
        l_step1 = 4.0 * F.relu(d_1 - 1.0).square().mean() + 0.25 * F.smooth_l1_loss(d_1, torch.ones_like(d_1))

        # 2. Multi-step within-episode upper-bound expectile pairs (Delta in [2, max_span])
        ep_pick = torch.randint(0, n_veps, (batch_size,), device=dev, generator=g)
        ep_s = v_starts[ep_pick]
        ep_l = v_lens[ep_pick]
        max_d_ep = torch.clamp(ep_l - 1, min=1, max=max_span)
        delta = (torch.rand(batch_size, device=dev, generator=g) * max_d_ep.float()).long().clamp_min(1)
        max_off = (ep_l - 1 - delta).clamp_min(0)
        off = (torch.rand(batch_size, device=dev, generator=g) * (max_off.float() + 1.0)).long().clamp(max=max_off)
        idx_a = ep_s + off
        idx_b = idx_a + delta

        d_ab = model(z_dev[idx_a], z_dev[idx_b])
        err = d_ab - delta.float()
        # Asymmetric expectile: penalize overestimation strongly (upper bound!), allow true shortcuts!
        asym_w = torch.where(err > 0.0, torch.full_like(err, 0.80), torch.full_like(err, 0.20))
        l_multi = (asym_w * F.smooth_l1_loss(d_ab, delta.float(), reduction="none", beta=1.0)).mean()

        # 3. Cross-episode random-pair + reverse-pair push-apart (QRL concave potential):
        #    Pushes unreachable/irreversible pairs UP toward d_cap while 1-step upper bounds +
        #    exact triangle inequality clamp every realizable (including reversible) path to shortest hops!
        half_b = batch_size // 2
        r_a = torch.randint(0, N, (half_b,), device=dev, generator=g)
        r_b = torch.randint(0, N, (half_b,), device=dev, generator=g)
        push_a = torch.cat([r_a, idx_b[: batch_size - half_b]], dim=0)
        push_b = torch.cat([r_b, idx_a[: batch_size - half_b]], dim=0)
        d_rand = model(z_dev[push_a], z_dev[push_b])
        l_push = F.softplus(d_cap - d_rand).mean() / 4.0

        loss = 2.0 * l_step1 + 1.0 * l_multi + push_weight * l_push
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if st == steps:
            last_logs = {
                "qm/loss": round(float(loss.item()), 4),
                "qm/l_step1": round(float(l_step1.item()), 4),
                "qm/l_multi": round(float(l_multi.item()), 4),
                "qm/d1_mean": round(float(d_1.detach().mean().item()), 4),
                "qm/d1_p95": round(float(torch.quantile(d_1.detach(), 0.95).item()), 4),
                "qm/d_rand_mean": round(float(d_rand.detach().mean().item()), 4),
            }

    model.eval()
    # Evaluate held-out Spearman monotonicity vs ground-truth remaining steps if validation trajectories supplied
    if z_val_eps:
        spears = []
        l2_spears = []
        with torch.no_grad():
            for z_ep in z_val_eps[:64]:
                if z_ep.shape[0] < 6:
                    continue
                ze = z_ep.to(dev, dtype=torch.float32)
                zg = ze[-1:].expand(ze.shape[0] - 1, -1)
                d_seq = model(ze[:-1], zg).cpu().numpy()
                l2_seq = (ze[:-1] - zg).norm(dim=-1).cpu().numpy()
                t_rem = np.arange(ze.shape[0] - 1, 0, -1, dtype=np.float64)
                r_q = spearmanr(d_seq, t_rem).statistic
                r_l = spearmanr(l2_seq, t_rem).statistic
                if np.isfinite(r_q):
                    spears.append(float(r_q))
                if np.isfinite(r_l):
                    l2_spears.append(float(r_l))
        if spears:
            last_logs["qm/val_spearman"] = round(float(np.mean(spears)), 4)
        if l2_spears:
            last_logs["qm/val_l2_spearman"] = round(float(np.mean(l2_spears)), 4)
    return model, last_logs


def train_midpoint_model(
    z_train: torch.Tensor,         # [N, D] float32 on device (strictly train_eps ONLY!)
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    *,
    mode: str = "flow",            # "flow" | "mse"
    steps: int = 8000,
    batch_size: int = 1024,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    min_span: int = 2,
    max_span: int = 22,
    hidden_dim: int = 512,
    n_blocks: int = 4,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> tuple[nn.Module, dict[str, float]]:
    """Train `ConditionalMidpointFlow` (or `DeterministicMSEMidpoint`) strictly on offline `train_eps` spans."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    z_dev = z_train.to(device=dev, dtype=torch.float32)
    _, D = z_dev.shape

    starts_np, lens_np, _ = _build_episode_index_arrays(ep_ids, step_ids)
    valid_ep_mask = lens_np >= (min_span + 1)
    v_starts = torch.from_numpy(starts_np[valid_ep_mask]).to(dev)
    v_lens = torch.from_numpy(lens_np[valid_ep_mask]).to(dev)
    n_veps = int(v_starts.numel())
    assert n_veps > 0, "Need episodes of length >= min_span + 1 to train midpoint generator"

    if mode == "flow":
        model: nn.Module = ConditionalMidpointFlow(latent_dim=D, hidden_dim=hidden_dim, n_blocks=n_blocks).to(dev)
    elif mode == "mse":
        model = DeterministicMSEMidpoint(latent_dim=D, hidden_dim=hidden_dim, n_blocks=n_blocks).to(dev)
    else:
        raise ValueError(f"Unknown midpoint mode {mode!r}; expected 'flow' or 'mse'")

    model.set_normalizer(z_dev.mean(dim=0), z_dev.std(dim=0, unbiased=False))  # type: ignore[operator]
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)

    g = torch.Generator(device=dev).manual_seed(seed + 202)
    model.train()
    last_loss = 0.0

    for st in range(1, steps + 1):
        ep_pick = torch.randint(0, n_veps, (batch_size,), device=dev, generator=g)
        ep_s = v_starts[ep_pick]
        ep_l = v_lens[ep_pick]
        max_d = torch.clamp(ep_l - 1, min=min_span, max=max_span)
        span = min_span + (torch.rand(batch_size, device=dev, generator=g) * (max_d - min_span + 1).float()).long()
        span = torch.minimum(span, max_d)
        max_off = (ep_l - 1 - span).clamp_min(0)
        off = (torch.rand(batch_size, device=dev, generator=g) * (max_off.float() + 1.0)).long().clamp(max=max_off)

        idx_a = ep_s + off
        idx_b = idx_a + span
        half = span // 2
        idx_m = idx_a + half

        z_a_b = z_dev[idx_a]
        z_m_b = z_dev[idx_m]
        z_b_b = z_dev[idx_b]
        # Mild endpoint & span-estimate jitter (25% of batch) for recursive multi-depth robustness
        if st <= int(0.9 * steps):
            jit_mask = (torch.rand(batch_size, 1, device=dev, generator=g) < 0.25).float()
            z_std = model.z_std  # type: ignore[attr-defined]
            z_b_b = z_b_b + jit_mask * 0.03 * z_std * torch.randn(z_b_b.shape, device=dev, generator=g)
            span_in = span.float() * (0.85 + 0.30 * torch.rand(batch_size, device=dev, generator=g))
        else:
            span_in = span.float()

        loss = model.compute_loss(z_a_b, z_m_b, z_b_b, span_in)  # type: ignore[operator]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {
        f"mid_{mode}/final_loss": round(last_loss, 5),
        f"mid_{mode}/params": float(n_params),
    }
