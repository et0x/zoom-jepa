"""Training-free topological replay graph (`Short Hops, Long Plans`, Oved & Wolf 2026).

Standalone implementation matching Oved & Wolf (2026) (`short_hops/solver.py`)
with `k=8` start/goal attachment, normalized `dg / d1` goal charging,
and multi-source directed Dijkstra.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch


class LatentShortHopGraph:
    """Training-free ShortHops topological replay graph over offline encoded trajectories."""

    def __init__(
        self,
        z_nodes: np.ndarray,       # [N, D] float32 flattened latents
        ep_ids: np.ndarray,        # [N] int64 episode index per node (0..E-1)
        step_ids: np.ndarray,      # [N] int64 step within episode
        *,
        proprio_nodes: np.ndarray | None = None,  # [N, P] optional physical coords for eval diagnostics ONLY
        k_nn: int = 8,
        phi_jump: float = 2.0,
        cutoff_mult: float = 2.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.z_nodes = np.asarray(z_nodes, dtype=np.float32)
        self.ep_ids = np.asarray(ep_ids, dtype=np.int64)
        self.step_ids = np.asarray(step_ids, dtype=np.int64)
        self.proprio_nodes = None if proprio_nodes is None else np.asarray(proprio_nodes, dtype=np.float32)
        self.n_nodes, self.dim = self.z_nodes.shape
        self.k_nn = int(k_nn)
        self.phi_jump = float(phi_jump)
        self.cutoff_mult = float(cutoff_mult)
        self.device = torch.device(device)

        # 1. Measure ShortHops calibration distances: median 1-step d_1 and median random-pair d_rand
        same_next = (self.ep_ids[:-1] == self.ep_ids[1:]) & (self.step_ids[1:] == self.step_ids[:-1] + 1)
        consec_src = np.nonzero(same_next)[0]
        consec_dst = consec_src + 1
        d1_arr = np.linalg.norm(self.z_nodes[consec_dst] - self.z_nodes[consec_src], axis=-1)
        self.d1 = float(np.median(d1_arr)) if d1_arr.size > 0 else 1.0
        self.d1 = max(self.d1, 1e-6)

        rng = np.random.default_rng(42)
        n_rp = min(4096, self.n_nodes)
        r_a = rng.integers(0, self.n_nodes, size=n_rp)
        r_b = rng.integers(0, self.n_nodes, size=n_rp)
        drand_arr = np.linalg.norm(self.z_nodes[r_a] - self.z_nodes[r_b], axis=-1)
        self.d_rand = max(float(np.median(drand_arr)), 1e-6)
        self.sat_ratio = self.d1 / self.d_rand
        self.veto_allowed = bool(self.sat_ratio < 0.5)

        # 2. Vectorized GPU/CPU exact k-NN search over all offline replay nodes
        z_t = torch.from_numpy(self.z_nodes).to(self.device)
        k_eff = min(self.k_nn + 1, self.n_nodes)
        nn_idx_chunks = []
        nn_dist_chunks = []
        chunk = 1024
        with torch.no_grad():
            for s in range(0, self.n_nodes, chunk):
                e = min(self.n_nodes, s + chunk)
                dists = torch.cdist(z_t[s:e], z_t, p=2.0)  # [C, N]
                vals, idxs = torch.topk(dists, k=k_eff, dim=-1, largest=False)
                nn_dist_chunks.append(vals.cpu().numpy())
                nn_idx_chunks.append(idxs.cpu().numpy())
        nn_dists = np.concatenate(nn_dist_chunks, axis=0)  # [N, k_eff]
        nn_idxs = np.concatenate(nn_idx_chunks, axis=0)    # [N, k_eff]

        # 3. Assemble BOTH sparse directed graphs:
        #    (a) ShortHops Topological Graph: consecutive = 1.0, k-NN jump = max(dist / d_1, phi_jump)
        #    (b) DistWeighted Control Graph: consecutive = dist / d_1, k-NN jump = dist / d_1
        cutoff = self.cutoff_mult * self.d1
        rows_topo: list[int] = consec_src.tolist()
        cols_topo: list[int] = consec_dst.tolist()
        w_topo: list[float] = [1.0] * len(consec_src)
        w_dist: list[float] = (np.maximum(d1_arr / self.d1, 1e-4)).tolist()

        # Neighbor edges (excluding self-loops and edges > cutoff)
        src_rep = np.repeat(np.arange(self.n_nodes, dtype=np.int64), k_eff)
        dst_flat = nn_idxs.reshape(-1)
        dist_flat = nn_dists.reshape(-1)
        valid_nn = (dst_flat != src_rep) & (dist_flat <= cutoff)
        nn_src = src_rep[valid_nn]
        nn_dst = dst_flat[valid_nn]
        nn_d = dist_flat[valid_nn]

        rows_all = np.concatenate([consec_src, nn_src])
        cols_all = np.concatenate([consec_dst, nn_dst])
        wt_nn = np.maximum(nn_d / self.d1, self.phi_jump)
        wd_nn = np.maximum(nn_d / self.d1, 1e-4)

        self.graph_topo = csr_matrix(
            (np.concatenate([np.asarray(w_topo, dtype=np.float32), wt_nn.astype(np.float32)]), (rows_all, cols_all)),
            shape=(self.n_nodes, self.n_nodes),
        )
        self.graph_dist = csr_matrix(
            (np.concatenate([np.asarray(w_dist, dtype=np.float32), wd_nn.astype(np.float32)]), (rows_all, cols_all)),
            shape=(self.n_nodes, self.n_nodes),
        )
        self.num_consec_edges = int(len(consec_src))
        self.num_nn_edges = int(len(nn_src))
        self._z_t = z_t

    @torch.no_grad()
    def nearest_nodes(self, z_queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idxs, dists = self.topk_nodes(z_queries, k=1)
        return idxs[:, 0], dists[:, 0]

    @torch.no_grad()
    def topk_nodes(self, z_queries: np.ndarray | torch.Tensor, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Return top-`k` nearest graph node indices and L2 distances `[Q, k_eff]`."""
        if torch.is_tensor(z_queries):
            zq = z_queries.detach().to(device=self.device, dtype=torch.float32)
        else:
            zq = torch.from_numpy(np.asarray(z_queries, dtype=np.float32)).to(self.device)
        if zq.ndim == 1:
            zq = zq.unsqueeze(0)
        k_eff = max(1, min(int(k), self.n_nodes))
        idxs_out, dists_out = [], []
        chunk = 512
        for s in range(0, zq.shape[0], chunk):
            e = min(zq.shape[0], s + chunk)
            d = torch.cdist(zq[s:e], self._z_t, p=2.0)
            vals, idx = torch.topk(d, k=k_eff, dim=-1, largest=False)
            dists_out.append(vals.cpu().numpy())
            idxs_out.append(idx.cpu().numpy())
        return np.concatenate(idxs_out, axis=0), np.concatenate(dists_out, axis=0)

    def shortest_path_k_attach(
        self,
        z_cur: np.ndarray | torch.Tensor,
        z_goal: np.ndarray | torch.Tensor,
        *,
        attach_k: int = 8,
        charge_goal_dist: bool = True,
        topological: bool = True,
    ) -> tuple[list[int] | None, float]:
        """Exact Oved & Wolf (2026) `short_hops/solver.py` (`short_hops/solver.py` lines 98-109) shortest path.

        Attaches start to its top-`attach_k` nodes (`js`) and goal to its top-`attach_k` nodes (`jg`),
        runs multi-source directed Dijkstra from `js` (`min_only=True`), charges normalized latent goal
        attachment cost `dg / d1` when `charge_goal_dist=True`, and returns `(path, total_cost)`.
        """
        js_arr, _ = self.topk_nodes(z_cur, k=attach_k)
        jg_arr, dg_arr = self.topk_nodes(z_goal, k=attach_k)
        js = np.asarray(js_arr[0], dtype=np.int64)
        jg = np.asarray(jg_arr[0], dtype=np.int64)
        dg = np.asarray(dg_arr[0], dtype=np.float64)

        g = self.graph_topo if topological else self.graph_dist
        dist, pred, _ = dijkstra(
            csgraph=g,
            directed=True,
            indices=js,
            return_predecessors=True,
            min_only=True,
        )
        tot = dist[jg] + (dg / self.d1 if charge_goal_dist else 0.0)
        b = int(np.argmin(tot))
        if not np.isfinite(tot[b]):
            return None, float("inf")
        node = int(jg[b])
        path: list[int] = []
        while node >= 0:
            path.append(node)
            node = int(pred[node])
        return path[::-1], float(tot[b])

    def reverse_dijkstra_to_goal(self, goal_node: int, *, topological: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Compute shortest-path distance AND next-node successor from EVERY graph node TO `goal_node`!"""
        g = self.graph_topo if topological else self.graph_dist
        # Reversing edges gives distance FROM every node u TO goal_node in ONE Dijkstra call!
        dist_to_goal, predecessors = dijkstra(
            csgraph=g.T, directed=True, indices=int(goal_node), return_predecessors=True
        )
        return dist_to_goal, predecessors

    def reverse_dijkstra_to_goal_k(
        self,
        z_goal: np.ndarray | torch.Tensor,
        *,
        attach_k: int = 8,
        charge_goal_dist: bool = True,
        topological: bool = True,
        limit: float = np.inf,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Virtual-sink reverse Dijkstra over `k` goal attachments with exact `dg / d1` charging.

        Mathematically equivalent to `shortest_path_k_attach` for every query node `u`:
          `dist_to_goal[u] == min_{b in jg} (dist_G(u -> b) + dg[b] / d1)`.
        """
        jg_arr, dg_arr = self.topk_nodes(z_goal, k=attach_k)
        jg = np.asarray(jg_arr[0], dtype=np.int64)
        dg = np.asarray(dg_arr[0], dtype=np.float64)
        g_t = (self.graph_topo if topological else self.graph_dist).T.tocsr()
        n = self.n_nodes
        v_goal = n

        order = np.argsort(jg)
        jg_s = jg[order]
        w_row = (np.maximum(dg[order] / self.d1, 1e-12) if charge_goal_dist else np.full(len(jg_s), 1e-12, dtype=np.float64))
        data = np.concatenate([g_t.data.astype(np.float64, copy=False), w_row])
        indices = np.concatenate([g_t.indices, jg_s.astype(g_t.indices.dtype, copy=False)])
        indptr = np.concatenate([g_t.indptr, np.array([g_t.indptr[-1] + len(jg_s)], dtype=g_t.indptr.dtype)])
        g_aug = csr_matrix((data, indices, indptr), shape=(n + 1, n + 1))

        dist, pred = dijkstra(
            csgraph=g_aug,
            directed=True,
            indices=v_goal,
            return_predecessors=True,
            limit=float(limit),
        )
        return dist[:n], pred[:n], v_goal

    @staticmethod
    def trace_path_from_predecessors(
        start_node: int,
        goal_node: int,
        predecessors: np.ndarray,
        *,
        max_hops: int = 80,
        stop_before_goal: bool = False,
    ) -> list[int]:
        """Follow reverse-Dijkstra successor pointers from start_node -> goal_node."""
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
