"""Training-free topological replay graph (`Short Hops, Long Plans`, Oved & Wolf 2026).

Standalone implementation used by `ShortHopsPAT006Planner` for apples-to-apples
baseline evaluation on Push-T and TwoRoom.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import torch


class LatentShortHopGraph:
    """Training-free PAT-006 topological replay graph over offline encoded trajectories."""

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

        # 1. Measure exact PAT-006 calibration distances: median 1-step d_1 and median random-pair d_rand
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
        #    (a) PAT-006 Topological Graph: consecutive = 1.0, k-NN jump = max(dist / d_1, phi_jump)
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
        zq = torch.from_numpy(np.asarray(z_queries, dtype=np.float32)).to(self.device)
        idxs_out, dists_out = [], []
        chunk = 512
        for s in range(0, zq.shape[0], chunk):
            e = min(zq.shape[0], s + chunk)
            d = torch.cdist(zq[s:e], self._z_t, p=2.0)
            vals, idx = d.min(dim=-1)
            dists_out.append(vals.cpu().numpy())
            idxs_out.append(idx.cpu().numpy())
        return np.concatenate(idxs_out, axis=0), np.concatenate(dists_out, axis=0)

    def reverse_dijkstra_to_goal(self, goal_node: int, *, topological: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Compute shortest-path distance AND next-node successor from EVERY graph node TO `goal_node`!"""
        g = self.graph_topo if topological else self.graph_dist
        # Reversing edges gives distance FROM every node u TO goal_node in ONE Dijkstra call!
        dist_to_goal, predecessors = dijkstra(
            csgraph=g.T, directed=True, indices=int(goal_node), return_predecessors=True
        )
        return dist_to_goal, predecessors

    @staticmethod
    def trace_path_from_predecessors(
        start_node: int, goal_node: int, predecessors: np.ndarray, *, max_hops: int = 80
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
            path.append(nxt)
            cur = nxt
        return path

