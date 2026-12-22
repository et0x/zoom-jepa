"""Zoom-JEPA v3: Fast GPU Full-Dataset Offline Graph + Cross-Episode Stitched Midpoint Training.

Key architectural principle:
  - Uses 100% of offline training trajectories to build an offline-only local k-NN transition graph
    and synthesize cross-episode stitched shortest-path midpoint triplets `(z_a, z_mid, z_b, L)`
    spanning `L in [6, 70]` blocks across multiple stitched episodes.
  - Trains `QuasimetricStepDistance` and `ConditionalMidpointFlow` on a 50/50 mix of within-episode
    short spans and offline-stitched cross-episode geodesics.
  - DISCARDS the graph completely before test time -> 100% graph-free `O(1)` test-time inference!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from zoom_jepa.models import (
    ConditionalMidpointFlow,
    DeterministicMSEMidpoint,
    QuasimetricStepDistance,
    _build_episode_index_arrays,
)


class FastOfflineGraph:
    """GPU Tensor-Core k-NN + ShortHops Topological Graph scaling smoothly to 500k+ offline nodes."""

    def __init__(
        self,
        z_nodes: np.ndarray | torch.Tensor,  # [N, D] float32 or float16
        ep_ids: np.ndarray,                  # [N] int64
        step_ids: np.ndarray,                # [N] int64
        *,
        k_nn: int = 8,
        phi_jump: float = 2.0,
        cutoff_mult: float = 2.0,
        chunk_size: int = 2048,
        device: torch.device | str = "cuda",
    ) -> None:
        t0 = time.perf_counter()
        self.device = torch.device(device)
        if torch.is_tensor(z_nodes):
            z_np = z_nodes.detach().cpu().float().numpy()
        else:
            z_np = np.asarray(z_nodes, dtype=np.float32)
        self.z_nodes = z_np
        self.ep_ids = np.asarray(ep_ids, dtype=np.int64)
        self.step_ids = np.asarray(step_ids, dtype=np.int64)
        self.n_nodes, self.dim = self.z_nodes.shape
        self.k_nn = int(k_nn)
        self.phi_jump = float(phi_jump)
        self.cutoff_mult = float(cutoff_mult)

        # 1. ShortHops calibration: median 1-step d_1 and median random-pair d_rand
        same_next = (self.ep_ids[:-1] == self.ep_ids[1:]) & (self.step_ids[1:] == self.step_ids[:-1] + 1)
        consec_src = np.nonzero(same_next)[0]
        consec_dst = consec_src + 1
        d1_arr = np.linalg.norm(self.z_nodes[consec_dst] - self.z_nodes[consec_src], axis=-1)
        self.d1 = max(float(np.median(d1_arr)) if d1_arr.size > 0 else 1.0, 1e-6)

        rng = np.random.default_rng(42)
        n_rp = min(8192, self.n_nodes)
        ra = rng.integers(0, self.n_nodes, size=n_rp)
        rb = rng.integers(0, self.n_nodes, size=n_rp)
        self.d_rand = max(float(np.median(np.linalg.norm(self.z_nodes[ra] - self.z_nodes[rb], axis=-1))), 1e-6)
        self.sat_ratio = float(self.d1 / self.d_rand)
        self.veto_allowed = bool(self.sat_ratio < 0.5)

        # 2. Ultra-fast exact GPU k-NN using ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a·b
        use_fp16_tc = self.device.type == "cuda" and self.n_nodes >= 4096
        z_f32 = torch.from_numpy(self.z_nodes).to(self.device)
        norm_sq = (z_f32 * z_f32).sum(dim=-1)  # [N] float32
        z_mm = z_f32.half() if use_fp16_tc else z_f32

        k_eff = min(self.k_nn + 1, self.n_nodes)
        nn_idx_chunks = []
        nn_dist_chunks = []
        with torch.no_grad():
            for s in range(0, self.n_nodes, chunk_size):
                e = min(self.n_nodes, s + chunk_size)
                dots = (z_mm[s:e] @ z_mm.T).float()  # [C, N]
                d2 = (norm_sq[s:e, None] + norm_sq[None, :] - 2.0 * dots).clamp_min_(0.0)
                vals2, idxs = torch.topk(d2, k=k_eff, dim=-1, largest=False)
                nn_dist_chunks.append(vals2.sqrt_().cpu().numpy())
                nn_idx_chunks.append(idxs.cpu().numpy())

        nn_dists = np.concatenate(nn_dist_chunks, axis=0)
        nn_idxs = np.concatenate(nn_idx_chunks, axis=0)

        # 3. Assemble directed ShortHops topological CSR graph (consec = 1.0, k-NN jump = max(d/d_1, phi))
        cutoff = self.cutoff_mult * self.d1
        src_rep = np.repeat(np.arange(self.n_nodes, dtype=np.int64), k_eff)
        dst_flat = nn_idxs.reshape(-1)
        dist_flat = nn_dists.reshape(-1)
        valid_nn = (dst_flat != src_rep) & (dist_flat <= cutoff)
        nn_src = src_rep[valid_nn]
        nn_dst = dst_flat[valid_nn]
        nn_d = dist_flat[valid_nn]

        rows_all = np.concatenate([consec_src, nn_src])
        cols_all = np.concatenate([consec_dst, nn_dst])
        w_consec = np.ones(len(consec_src), dtype=np.float32)
        wt_nn = np.maximum(nn_d / self.d1, self.phi_jump).astype(np.float32)

        self.graph_topo = csr_matrix(
            (np.concatenate([w_consec, wt_nn]), (rows_all, cols_all)),
            shape=(self.n_nodes, self.n_nodes),
        )
        # Pre-transpose once in CSR format for fast O(E) reverse Dijkstra!
        self.graph_topo_T = self.graph_topo.T.tocsr()
        self.num_consec_edges = int(len(consec_src))
        self.num_nn_edges = int(len(nn_src))
        self.build_s = round(time.perf_counter() - t0, 2)
        self._z_mm = z_mm
        self._norm_sq = norm_sq

    @torch.no_grad()
    def nearest_nodes(self, z_queries: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        idxs, dists = self.topk_nodes(z_queries, k=1)
        return idxs[:, 0], dists[:, 0]

    @torch.no_grad()
    def topk_nodes(self, z_queries: np.ndarray | torch.Tensor, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Return top-`k` nearest graph node indices and Euclidean distances `[Q, k_eff]`."""
        if torch.is_tensor(z_queries):
            zq = z_queries.detach().to(self.device, dtype=torch.float32)
        else:
            zq = torch.from_numpy(np.asarray(z_queries, dtype=np.float32)).to(self.device)
        if zq.ndim == 1:
            zq = zq.unsqueeze(0)
        k_eff = max(1, min(int(k), self.n_nodes))
        q_norm_sq = (zq * zq).sum(dim=-1)
        zq_mm = zq.to(self._z_mm.dtype)
        dots = (zq_mm @ self._z_mm.T).float()
        d2 = (q_norm_sq[:, None] + self._norm_sq[None, :] - 2.0 * dots).clamp_min_(0.0)
        vals2, idxs = torch.topk(d2, k=k_eff, dim=-1, largest=False)
        return idxs.cpu().numpy(), vals2.sqrt_().cpu().numpy()

    def reverse_dijkstra_to_goal(self, goal_node: int, *, limit: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        dist_to_goal, predecessors = dijkstra(
            csgraph=self.graph_topo_T,
            directed=True,
            indices=int(goal_node),
            return_predecessors=True,
            limit=float(limit),
        )
        return dist_to_goal, predecessors

    def reverse_dijkstra_to_goal_k(
        self,
        z_goal: np.ndarray | torch.Tensor,
        *,
        attach_k: int = 8,
        charge_goal_dist: bool = True,
        limit: float = np.inf,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Exact Oved & Wolf (2026) `short_hops/solver.py` multi-attachment reverse Dijkstra via virtual super-sink.

        Equivalent to `min_{a in js, b in jg} (dist_G(a -> b) + dg[b] / d1)` in one O(E) Dijkstra per episode!
        """
        jg_arr, dg_arr = self.topk_nodes(z_goal, k=attach_k)
        jg = np.asarray(jg_arr[0], dtype=np.int64)
        dg = np.asarray(dg_arr[0], dtype=np.float64)
        g_t = self.graph_topo_T
        n = self.n_nodes
        v_goal = n

        order = np.argsort(jg)
        jg_s = jg[order]
        w_row = (np.maximum(dg[order] / self.d1, 1e-12) if charge_goal_dist else np.full(len(jg_s), 1e-12, dtype=np.float64))
        data = np.concatenate([g_t.data.astype(np.float64, copy=False), w_row])
        indices = np.concatenate([g_t.indices, jg_s.astype(g_t.indices.dtype, copy=False)])
        indptr = np.concatenate([g_t.indptr, np.array([g_t.indptr[-1] + len(jg_s)], dtype=g_t.indptr.dtype)])
        g_aug = csr_matrix((data, indices, indptr), shape=(n + 1, n + 1))

        dist_to_goal, predecessors = dijkstra(
            csgraph=g_aug,
            directed=True,
            indices=v_goal,
            return_predecessors=True,
            limit=float(limit),
        )
        return dist_to_goal[:n], predecessors[:n], v_goal

    @staticmethod
    def trace_path_from_predecessors(
        start_node: int,
        goal_node: int,
        predecessors: np.ndarray,
        max_hops: int = 256,
        stop_before_goal: bool = False,
    ) -> list[int]:
        path = [int(start_node)]
        cur = int(start_node)
        for _ in range(max_hops):
            if cur == int(goal_node):
                break
            nxt = int(predecessors[cur])
            if nxt < 0 or nxt == cur:
                break
            if stop_before_goal and nxt == int(goal_node):
                break
            path.append(nxt)
            cur = nxt
        return path


def synthesize_stitched_midpoint_triplets(
    graph: FastOfflineGraph,
    *,
    num_anchors: int = 400,
    min_hops: float = 6.0,
    max_hops: float = 70.0,
    max_triplets: int = 250_000,
    num_workers: int = 8,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Synthesize cross-episode stitched shortest-path midpoint triplets `(src, mid, dst, hops)` OFFLINE ONLY.

    Stratifies across 4 hop-distance bands so long multi-corridor stitched paths get full coverage!
    The offline graph is discarded after calling this function so test-time planning stays 100% graph-free.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N = graph.n_nodes
    n_anc = min(int(num_anchors), N)
    anchors = rng.choice(N, size=n_anc, replace=False).astype(np.int64)
    per_anchor_quota = max(16, int(max_triplets) // max(n_anc, 1))

    # 4 balanced hop bands covering short-stitched through extreme cross-maze stitched paths
    edges_band = np.linspace(min_hops, max_hops, 5)
    bands = [(float(edges_band[i]), float(edges_band[i + 1])) for i in range(4)]
    per_band = max(4, per_anchor_quota // len(bands))

    def _process_anchor(args: tuple[int, int]) -> tuple[list[int], list[int], list[int], list[float], int]:
        anc_idx, anc_seed = args
        local_rng = np.random.default_rng(anc_seed)
        dist, pred = graph.reverse_dijkstra_to_goal(int(anc_idx), limit=float(max_hops))

        s_out: list[int] = []
        m_out: list[int] = []
        g_out: list[int] = []
        d_out: list[float] = []
        n_cross_ep = 0
        g_ep = int(graph.ep_ids[anc_idx])

        for lo, hi in bands:
            cand = np.nonzero((dist >= lo) & (dist <= hi))[0]
            if cand.size == 0:
                continue
            pick = cand if cand.size <= per_band else local_rng.choice(cand, size=per_band, replace=False)
            for u in pick.tolist():
                d_u = float(dist[u])
                target_half = 0.5 * d_u
                # Walk successor chain from u -> anc_idx and find exact topological midpoint node!
                cur = int(u)
                best_m = cur
                best_err = abs(d_u - target_half)
                for _ in range(int(max_hops) + 4):
                    if cur == int(anc_idx):
                        break
                    nxt = int(pred[cur])
                    if nxt < 0 or nxt == cur:
                        break
                    cur = nxt
                    err = abs(float(dist[cur]) - target_half)
                    if err < best_err:
                        best_err = err
                        best_m = cur
                if best_m == u or best_m == int(anc_idx):
                    continue
                s_out.append(int(u))
                m_out.append(int(best_m))
                g_out.append(int(anc_idx))
                d_out.append(d_u)
                if int(graph.ep_ids[u]) != g_ep:
                    n_cross_ep += 1
        return s_out, m_out, g_out, d_out, n_cross_ep

    tasks = [(int(a), int(seed + 1009 * i)) for i, a in enumerate(anchors.tolist())]
    src_all: list[int] = []
    mid_all: list[int] = []
    dst_all: list[int] = []
    hop_all: list[float] = []
    total_cross = 0

    if num_workers > 1 and len(tasks) > 4:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for s_l, m_l, g_l, d_l, nc in pool.map(_process_anchor, tasks):
                src_all.extend(s_l)
                mid_all.extend(m_l)
                dst_all.extend(g_l)
                hop_all.extend(d_l)
                total_cross += nc
    else:
        for t_arg in tasks:
            s_l, m_l, g_l, d_l, nc = _process_anchor(t_arg)
            src_all.extend(s_l)
            mid_all.extend(m_l)
            dst_all.extend(g_l)
            hop_all.extend(d_l)
            total_cross += nc

    triplets = {
        "src": np.asarray(src_all, dtype=np.int64),
        "mid": np.asarray(mid_all, dtype=np.int64),
        "dst": np.asarray(dst_all, dtype=np.int64),
        "hops": np.asarray(hop_all, dtype=np.float32),
    }
    n_tot = int(len(src_all))
    stats = {
        "n_triplets": n_tot,
        "cross_episode_pct": round(100.0 * total_cross / max(n_tot, 1), 2),
        "hops_p10_p50_p90": (
            [round(float(x), 1) for x in np.percentile(triplets["hops"], [10, 50, 90])] if n_tot > 0 else []
        ),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return triplets, stats


def train_quasimetric_stitched(
    z_train: torch.Tensor,          # [N, D] float32 or float16
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    *,
    stitched: dict[str, np.ndarray] | None = None,
    z_val_eps: list[torch.Tensor] | None = None,
    steps: int = 8000,
    batch_size: int = 1024,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    max_span: int = 24,
    d_cap: float = 70.0,
    push_weight: float = 0.25,
    stitched_weight: float = 1.0,
    hidden_dim: int = 512,
    n_blocks: int = 3,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> tuple[QuasimetricStepDistance, dict[str, float]]:
    """Train exact-triangle-inequality `QuasimetricStepDistance` with optional offline-stitched geodesic supervision."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    # Keep large latent bank in fp16 on GPU if N > 100k to save VRAM, cast minibatches to fp32!
    store_dtype = torch.float16 if (dev.type == "cuda" and z_train.shape[0] > 100_000) else torch.float32
    z_dev = z_train.to(device=dev, dtype=store_dtype)
    N, D = z_dev.shape

    starts_np, lens_np, consec_np = _build_episode_index_arrays(ep_ids, step_ids)
    valid_ep_mask = lens_np >= 3
    v_starts = torch.from_numpy(starts_np[valid_ep_mask]).to(dev)
    v_lens = torch.from_numpy(lens_np[valid_ep_mask]).to(dev)
    consec_src = torch.from_numpy(consec_np).to(dev)
    n_veps = int(v_starts.numel())
    n_consec = int(consec_src.numel())
    assert n_veps > 0 and n_consec > 0

    has_st = stitched is not None and len(stitched["src"]) > 0
    if has_st:
        st_src = torch.from_numpy(stitched["src"]).to(dev)
        st_mid = torch.from_numpy(stitched["mid"]).to(dev)
        st_dst = torch.from_numpy(stitched["dst"]).to(dev)
        st_hop = torch.from_numpy(stitched["hops"]).to(dev)
        n_st = int(st_src.numel())

    # Compute normalizer cleanly in float32 (subsample if huge)
    norm_idx = torch.linspace(0, N - 1, min(N, 65536), device=dev).long()
    z_norm_sample = z_dev[norm_idx].float()
    model = QuasimetricStepDistance(
        latent_dim=D, hidden_dim=hidden_dim, n_blocks=n_blocks, rev_leak=0.05
    ).to(dev)
    with torch.no_grad():
        # Initialize scale near ~3.0 so long stitched distances [0..70] are reachable from step 1
        model.raw_scale.fill_(3.0)
    model.set_normalizer(z_norm_sample.mean(dim=0), z_norm_sample.std(dim=0, unbiased=False))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    g = torch.Generator(device=dev).manual_seed(seed + 101)
    model.train()
    last_logs: dict[str, float] = {}

    for st in range(1, steps + 1):
        # 1. Tight 1-step anchor
        c_idx = consec_src[torch.randint(0, n_consec, (batch_size,), device=dev, generator=g)]
        u_c0 = model.encode_quasimetric(z_dev[c_idx].float())
        u_c1 = model.encode_quasimetric(z_dev[c_idx + 1].float())
        d_1 = model.distance_from_encoded(u_c0, u_c1)
        l_step1 = 4.0 * F.relu(d_1 - 1.0).square().mean() + 0.25 * F.smooth_l1_loss(d_1, torch.ones_like(d_1))

        # 2. Within-episode multi-step expectile upper bound
        ep_pick = torch.randint(0, n_veps, (batch_size,), device=dev, generator=g)
        ep_s = v_starts[ep_pick]
        ep_l = v_lens[ep_pick]
        max_d_ep = torch.clamp(ep_l - 1, min=1, max=max_span)
        delta = (torch.rand(batch_size, device=dev, generator=g) * max_d_ep.float()).long().clamp_min(1)
        max_off = (ep_l - 1 - delta).clamp_min(0)
        off = (torch.rand(batch_size, device=dev, generator=g) * (max_off.float() + 1.0)).long().clamp(max=max_off)
        idx_a = ep_s + off
        idx_b = idx_a + delta
        d_ab = model(z_dev[idx_a].float(), z_dev[idx_b].float())
        err = d_ab - delta.float()
        asym_w = torch.where(err > 0.0, torch.full_like(err, 0.80), torch.full_like(err, 0.20))
        l_multi = (asym_w * F.smooth_l1_loss(d_ab, delta.float(), reduction="none", beta=1.0)).mean()

        # 3. Offline-stitched multi-corridor shortest-path supervision (+ exact midpoint consistency!)
        l_stitch = torch.zeros((), device=dev)
        if has_st:
            si = torch.randint(0, n_st, (batch_size,), device=dev, generator=g)
            u_s = model.encode_quasimetric(z_dev[st_src[si]].float())
            u_m = model.encode_quasimetric(z_dev[st_mid[si]].float())
            u_g = model.encode_quasimetric(z_dev[st_dst[si]].float())
            h_tgt = st_hop[si].float()
            d_sg = model.distance_from_encoded(u_s, u_g)
            d_sm = model.distance_from_encoded(u_s, u_m)
            d_mg = model.distance_from_encoded(u_m, u_g)
            # Stitched Dijkstra paths are ALREADY shortest geodesics -> symmetric regression (no downward bias!)
            l_stitch = (
                F.smooth_l1_loss(d_sg, h_tgt, beta=1.5)
                + 0.40 * F.smooth_l1_loss(d_sm, 0.5 * h_tgt, beta=1.5)
                + 0.40 * F.smooth_l1_loss(d_mg, 0.5 * h_tgt, beta=1.5)
            )

        # 4. Un-attenuated cross-episode + reverse-pair push-apart (ANTI-010 cure!)
        q_b = batch_size // 3
        r_a = torch.randint(0, N, (q_b,), device=dev, generator=g)
        r_b = torch.randint(0, N, (q_b,), device=dev, generator=g)
        if has_st:
            push_a = torch.cat([r_a, idx_b[:q_b], st_dst[si[: batch_size - 2 * q_b]]], dim=0)
            push_b = torch.cat([r_b, idx_a[:q_b], st_src[si[: batch_size - 2 * q_b]]], dim=0)
        else:
            push_a = torch.cat([r_a, idx_b[: batch_size - q_b]], dim=0)
            push_b = torch.cat([r_b, idx_a[: batch_size - q_b]], dim=0)
        d_rand = model(z_dev[push_a].float(), z_dev[push_b].float())
        l_push = F.softplus(d_cap - d_rand).mean()

        loss = 2.0 * l_step1 + 1.0 * l_multi + stitched_weight * l_stitch + push_weight * l_push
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
                "qm/l_stitch": round(float(l_stitch.item()), 4),
                "qm/d1_mean": round(float(d_1.detach().mean().item()), 4),
                "qm/d1_p95": round(float(torch.quantile(d_1.detach(), 0.95).item()), 4),
                "qm/d_rand_mean": round(float(d_rand.detach().mean().item()), 4),
            }

    model.eval()
    # Compute held-out Spearman monotonicity + offline within-episode d_15 quantile for self-calibration
    with torch.no_grad():
        long_mask = lens_np >= 16
        if long_mask.any():
            ls = torch.from_numpy(starts_np[long_mask]).to(dev)
            ll = torch.from_numpy(lens_np[long_mask]).to(dev)
            n_q = min(4096, int(ls.numel()) * 2)
            pk = torch.randint(0, int(ls.numel()), (n_q,), device=dev, generator=g)
            mo = (ll[pk] - 16).clamp_min(0)
            of = (torch.rand(n_q, device=dev, generator=g) * (mo.float() + 1.0)).long().clamp(max=mo)
            d15 = model(z_dev[ls[pk] + of].float(), z_dev[ls[pk] + of + 15].float())
            last_logs["qm/d15_p50"] = round(float(torch.quantile(d15, 0.50).item()), 4)
            last_logs["qm/d15_p90"] = round(float(torch.quantile(d15, 0.90).item()), 4)

        if z_val_eps:
            spears, l2_spears = [], []
            for z_ep in z_val_eps[:64]:
                if z_ep.shape[0] < 6:
                    continue
                ze = z_ep.to(dev, dtype=torch.float32)
                zg = ze[-1:].expand(ze.shape[0] - 1, -1)
                d_seq = model(ze[:-1], zg).cpu().numpy()
                l2_seq = (ze[:-1] - zg).norm(dim=-1).cpu().numpy()
                t_rem = np.arange(ze.shape[0] - 1, 0, -1, dtype=np.float64)
                rq = spearmanr(d_seq, t_rem).statistic
                rl = spearmanr(l2_seq, t_rem).statistic
                if np.isfinite(rq):
                    spears.append(float(rq))
                if np.isfinite(rl):
                    l2_spears.append(float(rl))
            if spears:
                last_logs["qm/val_spearman"] = round(float(np.mean(spears)), 4)
            if l2_spears:
                last_logs["qm/val_l2_spearman"] = round(float(np.mean(l2_spears)), 4)
    return model, last_logs


def train_midpoint_stitched(
    z_train: torch.Tensor,          # [N, D] float32 or float16
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    *,
    stitched: dict[str, np.ndarray] | None = None,
    stitched_frac: float = 0.50,
    mode: str = "flow",
    steps: int = 10_000,
    batch_size: int = 1024,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-4,
    min_span: int = 2,
    max_span: int = 24,
    hidden_dim: int = 512,
    n_blocks: int = 4,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> tuple[torch.nn.Module, dict[str, float]]:
    """Train `ConditionalMidpointFlow` (or `DeterministicMSEMidpoint`) on 50% within-ep + 50% offline-stitched paths."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    store_dtype = torch.float16 if (dev.type == "cuda" and z_train.shape[0] > 100_000) else torch.float32
    z_dev = z_train.to(device=dev, dtype=store_dtype)
    N, D = z_dev.shape

    starts_np, lens_np, _ = _build_episode_index_arrays(ep_ids, step_ids)
    valid_ep_mask = lens_np >= (min_span + 1)
    v_starts = torch.from_numpy(starts_np[valid_ep_mask]).to(dev)
    v_lens = torch.from_numpy(lens_np[valid_ep_mask]).to(dev)
    n_veps = int(v_starts.numel())
    assert n_veps > 0

    has_st = stitched is not None and len(stitched["src"]) > 0 and stitched_frac > 0.0
    if has_st:
        st_src = torch.from_numpy(stitched["src"]).to(dev)
        st_mid = torch.from_numpy(stitched["mid"]).to(dev)
        st_dst = torch.from_numpy(stitched["dst"]).to(dev)
        st_hop = torch.from_numpy(stitched["hops"]).to(dev)
        n_st = int(st_src.numel())
        b_st = max(1, int(round(batch_size * stitched_frac)))
        b_ep = batch_size - b_st
    else:
        b_st = 0
        b_ep = batch_size

    if mode == "flow":
        model: torch.nn.Module = ConditionalMidpointFlow(latent_dim=D, hidden_dim=hidden_dim, n_blocks=n_blocks).to(dev)
    elif mode == "mse":
        model = DeterministicMSEMidpoint(latent_dim=D, hidden_dim=hidden_dim, n_blocks=n_blocks).to(dev)
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    norm_idx = torch.linspace(0, N - 1, min(N, 65536), device=dev).long()
    z_norm_sample = z_dev[norm_idx].float()
    model.set_normalizer(z_norm_sample.mean(dim=0), z_norm_sample.std(dim=0, unbiased=False))  # type: ignore[operator]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.05)
    g = torch.Generator(device=dev).manual_seed(seed + 202)
    model.train()
    last_loss = 0.0

    for st in range(1, steps + 1):
        za_parts, zm_parts, zb_parts, sp_parts = [], [], [], []
        if b_ep > 0:
            ep_pick = torch.randint(0, n_veps, (b_ep,), device=dev, generator=g)
            ep_s = v_starts[ep_pick]
            ep_l = v_lens[ep_pick]
            max_d = torch.clamp(ep_l - 1, min=min_span, max=max_span)
            span = min_span + (torch.rand(b_ep, device=dev, generator=g) * (max_d - min_span + 1).float()).long()
            span = torch.minimum(span, max_d)
            max_off = (ep_l - 1 - span).clamp_min(0)
            off = (torch.rand(b_ep, device=dev, generator=g) * (max_off.float() + 1.0)).long().clamp(max=max_off)
            idx_a = ep_s + off
            idx_m = idx_a + (span // 2)
            idx_b = idx_a + span
            za_parts.append(z_dev[idx_a].float())
            zm_parts.append(z_dev[idx_m].float())
            zb_parts.append(z_dev[idx_b].float())
            sp_parts.append(span.float())

        if b_st > 0:
            si = torch.randint(0, n_st, (b_st,), device=dev, generator=g)
            za_parts.append(z_dev[st_src[si]].float())
            zm_parts.append(z_dev[st_mid[si]].float())
            zb_parts.append(z_dev[st_dst[si]].float())
            sp_parts.append(st_hop[si].float())

        z_a_b = torch.cat(za_parts, dim=0)
        z_m_b = torch.cat(zm_parts, dim=0)
        z_b_b = torch.cat(zb_parts, dim=0)
        span_in = torch.cat(sp_parts, dim=0)

        # Mild recursive-robustness endpoint & span jitter on 25% of batch
        if st <= int(0.9 * steps):
            jit_mask = (torch.rand(batch_size, 1, device=dev, generator=g) < 0.25).float()
            z_std = model.z_std  # type: ignore[attr-defined]
            z_b_b = z_b_b + jit_mask * 0.03 * z_std * torch.randn(z_b_b.shape, device=dev, generator=g)
            span_in = span_in * (0.85 + 0.30 * torch.rand(batch_size, device=dev, generator=g))

        loss = model.compute_loss(z_a_b, z_m_b, z_b_b, span_in)  # type: ignore[operator]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    return model, {
        f"mid_{mode}_stitched/final_loss": round(last_loss, 5),
        f"mid_{mode}_stitched/stitched_frac": float(stitched_frac if has_st else 0.0),
    }
