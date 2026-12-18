"""Track W4 (`H-W4`): Official 3D Robotic Manipulation Boss Fight (`OGBench-Cube`).

Runs 100% inside the official `kevinghst/H-JEPA` stack (`swm/OGBCube-v0`, `mujoco==3.14.0`,
`ogbench==1.2.1`, `GradientSolver` with exact `batch_size=1`, `goal_offset_20_pickup_val.pt`,
`eval_budget=30`, `goal_offset_steps=20`) with strict 100.0% same-data parity
(`quentinll/lewm-cube` `cube_single_expert.h5`: episodes `0..9799` train, `9800..9999` val).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Callable

import h5py
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
import numpy as np
import torch
import torch.nn.functional as F

from zoom_jepa.antmaze_runner import (
    AntMazeSubgoalSolver,
    _FastShortHopsAntPlanner,
    _load_hjepa_normalizer,
)
from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance
from zoom_jepa.planners import ZoomJEPAPlanner
from zoom_jepa.stitching import (
    FastOfflineGraph,
    train_midpoint_stitched,
    train_quasimetric_stitched,
)


def _cube_latent_diagnostics(
    z: torch.Tensor,
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    block_pos: np.ndarray | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute PAT-006 saturation (`d_1 / d_rand`) + physical 3D cube `(x,y,z)` k-NN precision (diagnostic only!)."""
    zf = z.float().numpy()
    same_next = (ep_ids[:-1] == ep_ids[1:]) & (step_ids[1:] == step_ids[:-1] + 1)
    c_src = np.nonzero(same_next)[0]
    rng = np.random.default_rng(42)
    c_pick = rng.choice(c_src, size=min(32768, len(c_src)), replace=False)
    d1 = float(np.median(np.linalg.norm(zf[c_pick + 1] - zf[c_pick], axis=-1)))
    ra = rng.integers(0, len(zf), size=16384)
    rb = rng.integers(0, len(zf), size=16384)
    d_rand = float(np.median(np.linalg.norm(zf[ra] - zf[rb], axis=-1)))
    sat = d1 / max(d_rand, 1e-6)
    out: dict[str, Any] = {
        "dim": int(zf.shape[-1]),
        "d1": round(d1, 4),
        "d_rand": round(d_rand, 4),
        "sat_ratio": round(sat, 4),
        "veto_allowed_pat006": bool(sat < 0.5),
    }
    if block_pos is not None and len(zf) >= 500:
        n_sub = min(15000, len(zf))
        idx_sub = rng.choice(len(zf), size=n_sub, replace=False)
        zt = torch.from_numpy(zf[idx_sub]).to(device)
        bp_sub = block_pos[idx_sub]
        q_idx = np.arange(min(1000, n_sub))
        with torch.no_grad():
            dmat = torch.cdist(zt[q_idx], zt)
            nn_i = torch.topk(dmat, k=9, dim=-1, largest=False).indices[:, 1:].cpu().numpy()
        err_m = np.linalg.norm(bp_sub[nn_i] - bp_sub[q_idx, None, :], axis=-1)
        rand_m = np.linalg.norm(
            bp_sub[rng.integers(0, n_sub, size=4096)] - bp_sub[rng.integers(0, n_sub, size=4096)], axis=-1
        )
        out["knn_cube_xyz_median_m"] = round(float(np.median(err_m)), 4)
        out["knn_cube_xyz_p90_m"] = round(float(np.percentile(err_m, 90)), 4)
        out["rand_cube_xyz_median_m"] = round(float(np.median(rand_m)), 4)
    return out


@torch.no_grad()
def download_and_encode_cube_multi_seed(
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    seeds: list[int] = (42, 43, 44),
    action_block: int = 5,
    slab_eps: int = 128,
    gpu_batch: int = 512,
    device: str = "cuda",
) -> dict[str, Any]:
    """Stream `quentinll/lewm-cube` straight to local NVMe `/tmp`, split bit-exact `(0..9799 / 9800..9999)`,
    and encode 100% of ALL train & val episodes through `cube_lewm` seeds `42, 43, 44` in ONE pass!
    """
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    seeds = [int(s) for s in seeds]

    # Skip if all requested latent caches already exist
    missing_seeds = [s for s in seeds if not (ds_root / f"cube_lewm_s{s}_latents.pt").exists()]
    if not missing_seeds:
        print(f"[cube-encode] All requested seeds {seeds} already cached on /vol!", flush=True)
        return {"seeds": seeds, "skipped": True}

    tmp_dir = Path("/tmp/cube_nvme")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    h5_local = tmp_dir / "cube_single_expert.h5"

    t_dl = time.perf_counter()
    if not h5_local.exists():
        print("[cube-encode] Downloading quentinll/lewm-cube/cube_single_expert.tar.zst (46.2 GB) to NVMe...", flush=True)
        zst_path = hf_hub_download(
            repo_id="quentinll/lewm-cube",
            filename="cube_single_expert.tar.zst",
            repo_type="dataset",
            local_dir=str(tmp_dir),
        )
        dl_s = round(time.perf_counter() - t_dl, 2)
        print(f"[cube-encode] Download finished in {dl_s}s; extracting with native zstd...", flush=True)
        t_ex = time.perf_counter()
        subprocess.run(["tar", "-I", "unzstd", "-xf", str(zst_path), "-C", str(tmp_dir)], check=True)
        ex_s = round(time.perf_counter() - t_ex, 2)
        print(f"[cube-encode] Extracted in {ex_s}s; deleting .tar.zst archive to reclaim NVMe...", flush=True)
        try:
            Path(zst_path).unlink()
        except Exception:
            pass
        # Locate extracted .h5 file cleanly
        if not h5_local.exists():
            found = list(tmp_dir.rglob("*.h5"))
            assert found, f"No .h5 found after extracting {zst_path}"
            h5_local = found[0]
    else:
        dl_s, ex_s = 0.0, 0.0

    # Load all target frozen `cube_lewm` checkpoints
    models: dict[int, torch.nn.Module] = {}
    for s in missing_seeds:
        ck_dir = ck_root / f"cube/cube_lewm/seed{s}"
        m = torch.load(ck_dir / "cube_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        m.requires_grad_(False)
        models[s] = m.get_level(1)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

    def _encode_range(f: h5py.File, e_start: int, e_end: int, split_name: str) -> dict[str, Any]:
        ep_lens = f["ep_len"][:].astype(np.int64)
        ep_offs = f["ep_offset"][:].astype(np.int64)
        pix_ds = f["pixels"]
        bpos_ds = (
            f["privileged_block_0_pos"]
            if "privileged_block_0_pos" in f
            else (f["block_pos"] if "block_pos" in f else None)
        )
        img_h, img_w = int(pix_ds.shape[1]), int(pix_ds.shape[2])

        z_by_seed: dict[int, list[torch.Tensor]] = {s: [] for s in missing_seeds}
        ep_chunks: list[np.ndarray] = []
        st_chunks: list[np.ndarray] = []
        bp_chunks: list[np.ndarray] = []

        for s_ep in range(e_start, e_end, slab_eps):
            en_ep = min(e_end, s_ep + slab_eps)
            lens_slab = ep_lens[s_ep:en_ep]
            row_start = int(ep_offs[s_ep])
            row_end = int(ep_offs[en_ep - 1] + ep_lens[en_ep - 1])
            is_contig = bool(
                np.all(lens_slab == lens_slab[0]) and (en_ep - s_ep) * int(lens_slab[0]) == (row_end - row_start)
            )
            if is_contig:
                L = int(lens_slab[0])
                n_sub = en_ep - s_ep
                pix_slab = pix_ds[row_start:row_end].reshape(n_sub, L, img_h, img_w, 3)[:, ::action_block]
                n_blk = int(pix_slab.shape[1])
                pix_flat = pix_slab.reshape(-1, img_h, img_w, 3)
                if bpos_ds is not None:
                    bp_chunks.append(
                        bpos_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block].reshape(-1, 3).astype(np.float32)
                    )
                ep_chunks.append(np.repeat(np.arange(s_ep - e_start, en_ep - e_start, dtype=np.int64), n_blk))
                st_chunks.append(np.tile(np.arange(n_blk, dtype=np.int64), n_sub))
            else:
                p_list = []
                for ep in range(s_ep, en_ep):
                    off, L = int(ep_offs[ep]), int(ep_lens[ep])
                    p_ep = pix_ds[off : off + L : action_block]
                    nb = int(p_ep.shape[0])
                    p_list.append(p_ep)
                    if bpos_ds is not None:
                        bp_chunks.append(bpos_ds[off : off + L : action_block].astype(np.float32))
                    ep_chunks.append(np.full(nb, ep - e_start, dtype=np.int64))
                    st_chunks.append(np.arange(nb, dtype=np.int64))
                pix_flat = np.concatenate(p_list, axis=0)

            n_rows = int(pix_flat.shape[0])
            for bs in range(0, n_rows, gpu_batch):
                be = min(n_rows, bs + gpu_batch)
                px = torch.from_numpy(pix_flat[bs:be]).to(device=device, non_blocking=True)
                px = px.permute(0, 3, 1, 2).float().div_(255.0)
                if px.shape[-2:] != (224, 224):
                    px = F.interpolate(px, size=(224, 224), mode="bilinear", align_corners=False)
                px = ((px - mean) / std).unsqueeze(1)  # [B, 1, 3, 224, 224]
                for s in missing_seeds:
                    emb = models[s].encode({"pixels": px}, key="pixels")["embed_0"][:, 0]
                    z_by_seed[s].append(emb.cpu().half())

            if ((s_ep - e_start) // slab_eps) % 10 == 0:
                print(f"  [cube-encode:{split_name}] {en_ep - e_start}/{e_end - e_start} eps...", flush=True)

        return {
            "z_by_seed": {s: torch.cat(v, dim=0) for s, v in z_by_seed.items()},
            "ep_ids": np.concatenate(ep_chunks, axis=0),
            "step_ids": np.concatenate(st_chunks, axis=0),
            "block_pos": np.concatenate(bp_chunks, axis=0) if bp_chunks else None,
            "n_eps": e_end - e_start,
        }

    with h5py.File(h5_local, "r") as f:
        n_total_eps = int(len(f["ep_len"]))
        ep_lens_all = f["ep_len"][:]
        h5_meta = {
            "keys": sorted(list(f.keys())),
            "pixels_shape": tuple(int(x) for x in f["pixels"].shape),
            "num_episodes": n_total_eps,
            "ep_len_min_med_max": [int(ep_lens_all.min()), int(np.median(ep_lens_all)), int(ep_lens_all.max())],
        }
        print(f"[cube-encode] HDF5 schema: {h5_meta}", flush=True)
        # Bit-exact official `scripts/data/split_cube.py`: first 9,800 train, remaining 200 val!
        n_train_eps = min(9800, n_total_eps - 200)
        tr = _encode_range(f, 0, n_train_eps, "train")
        va = _encode_range(f, n_train_eps, n_total_eps, "val")

    per_seed_rep: dict[str, Any] = {}
    for s in missing_seeds:
        diag = _cube_latent_diagnostics(
            va["z_by_seed"][s], va["ep_ids"], va["step_ids"], block_pos=va["block_pos"], device=device
        )
        out_p = ds_root / f"cube_lewm_s{s}_latents.pt"
        torch.save(
            {
                "space": "cube_lewm_l1",
                "seed": s,
                "n_train_eps": tr["n_eps"],
                "n_val_eps": va["n_eps"],
                "z_train": tr["z_by_seed"][s],
                "ep_train": tr["ep_ids"],
                "step_train": tr["step_ids"],
                "z_val": va["z_by_seed"][s],
                "ep_val": va["ep_ids"],
                "step_val": va["step_ids"],
                "diag": diag,
                "h5_meta": h5_meta,
            },
            out_p,
        )
        per_seed_rep[str(s)] = {
            "cache_mb": round(out_p.stat().st_size / 1e6, 2),
            "diag_cube_lewm_l1": diag,
        }

    shutil.rmtree(tmp_dir, ignore_errors=True)
    rep = {
        "seeds": missing_seeds,
        "h5_meta": h5_meta,
        "n_train_eps": int(tr["n_eps"]),
        "n_train_blocks": int(len(tr["ep_ids"])),
        "n_val_eps": int(va["n_eps"]),
        "n_val_blocks": int(len(va["ep_ids"])),
        "download_s": dl_s,
        "extract_s": ex_s,
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_seed": per_seed_rep,
    }
    print(f"[cube-encode] COMPLETE: {json.dumps(rep, indent=2)}", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Official `swm/OGBCube-v0` Evaluation & Arm Dispatcher (`batch_size = 1` exact!)
# ---------------------------------------------------------------------------


def _run_official_cube_eval(
    *,
    policy: Any,
    process: dict[str, Any],
    eval_trajs_path: Path,
    eval_budget: int = 30,
    goal_offset_steps: int = 20,
    chunk_size: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact official `H-JEPA` `swm/OGBCube-v0` evaluation on all 50 tasks of `goal_offset_20_pickup_val.pt`."""
    import stable_worldmodel as swm
    from torch.nn.attention import SDPBackend, sdpa_kernel

    t0 = time.perf_counter()
    payload = torch.load(eval_trajs_path, map_location="cpu", weights_only=False)
    n = len(payload["data"])
    ep_idx = payload.get("episodes_idx")
    ep_idx = list(ep_idx) if ep_idx is not None and len(ep_idx) else list(range(n))
    callables = [
        {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
        {
            "method": "set_target_pos",
            "args": {
                "cube_id": {"value": 0, "in_dataset": False},
                "target_pos": {"value": "goal_privileged_block_0_pos"},
                "target_quat": {"value": "goal_privileged_block_0_quat"},
            },
        },
    ]

    all_succ: list[int] = []
    all_steps: list[float] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = {
            **payload,
            "data": [dict(ep) for ep in payload["data"][start:end]],
            "episodes_idx": ep_idx[start:end],
        }
        solver = getattr(policy, "solver", None)
        for s in getattr(solver, "level_solvers", {1: solver}).values():
            if hasattr(s, "torch_gen"):
                s.torch_gen.manual_seed(seed + start)

        world = swm.World(
            env_name="swm/OGBCube-v0",
            num_envs=end - start,
            max_episode_steps=2 * eval_budget,
            image_shape=(224, 224),
            history_size=1,
            frame_skip=1,
            env_type="single",
            ob_type="states",
            multiview=False,
            width=224,
            height=224,
            visualize_info=False,
            terminate_at_goal=True,
        )
        try:
            world.set_policy(policy)
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                metrics = world.evaluate_from_dataset(
                    None,
                    episodes_idx=None,
                    start_steps=None,
                    goal_offset_steps=goal_offset_steps,
                    eval_budget=eval_budget,
                    callables=copy.deepcopy(callables),
                    load_eval_trajs_path=chunk,
                    process=process,
                    start_state_mode="dataset_full",
                    goal_state_mode="dataset_full",
                )
        finally:
            world.close()

        succ_c = np.asarray(metrics["episode_successes"], dtype=int).tolist()
        steps_c = np.asarray(metrics.get("steps_to_success", [np.nan] * (end - start)), dtype=float).tolist()
        all_succ.extend(succ_c)
        all_steps.extend(steps_c)
        print(f"  [cube] chunk {start:02d}-{end:02d}: SR={100.0 * np.mean(succ_c):.1f}% ({sum(succ_c)}/{len(succ_c)})", flush=True)

    succ_arr = np.asarray(all_succ, dtype=int)
    steps_arr = np.asarray(all_steps, dtype=float)
    fin_steps = steps_arr[np.isfinite(steps_arr)]
    return {
        "success_rate_pct": round(100.0 * float(succ_arr.mean()), 2),
        "n_success": int(succ_arr.sum()),
        "n_episodes": int(len(succ_arr)),
        "episode_successes": all_succ,
        "mean_steps_to_success": round(float(fin_steps.mean()), 2) if fin_steps.size > 0 else None,
        "eval_wall_s": round(time.perf_counter() - t0, 2),
    }


def _load_cube_normalizer(ckpt_dir: Path) -> dict[str, Any]:
    """Load exact `action` normalizer matching `cube_*.yaml` (`keys_to_cache: [action]`)."""
    from planning_eval import _normalizer_artifact_to_process  # type: ignore
    from data import load_normalizer_artifact  # type: ignore

    art = load_normalizer_artifact(ckpt_dir / "normalizer.pt")
    req_cols = ["action"] if "action" in art["stats"] else list(art["stats"].keys())
    return _normalizer_artifact_to_process(art, req_cols)


class CubeSubgoalSolver(AntMazeSubgoalSolver):
    """Exact Solver-protocol subgoal wrapper specialized for `OGBench-Cube` (supports adaptive horizon & choke-point zoom!)."""

    def __init__(
        self,
        *,
        hjepa_model: torch.nn.Module,
        inner_solver: Any,
        planner_factory: Callable[[int], Any],
        fixed_horizon: int = 2,
        receding_horizon: int = 2,
        enable_adaptive_horizon: bool = False,
        enable_choke_zoom: bool = False,
        cost_thresh: float | None = None,
        device: str = "cuda",
    ) -> None:
        super().__init__(
            hjepa_model=hjepa_model,
            inner_solver=inner_solver,
            planner_factory=planner_factory,
            goal_level=1,
            fixed_horizon=fixed_horizon,
            device=device,
        )
        self.receding_horizon = int(receding_horizon)
        self.enable_adaptive_horizon = bool(enable_adaptive_horizon)
        self.enable_choke_zoom = bool(enable_choke_zoom)
        self.cost_thresh = cost_thresh
        self.telemetry["extra_zoom_count"] = 0

    def solve(
        self,
        info_dict: dict,
        init_action: torch.Tensor | None = None,
        planning_horizon: int | None = None,
        steps_taken: int | None = None,
        eval_budget: int | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        if (steps_taken is None or int(steps_taken) == 0) or not self._initialized:
            _, z_goals = self._encode_level(info_dict, "goal")
            for i, pl in enumerate(self.planners):
                pl.reset_episode(z_goals[i, 0])
            self._initialized = True

        z_cur_l1, z_cur_g = self._encode_level(info_dict, "pixels")
        targets = []
        proposals = []
        h_proposals = []
        exact_veto_rows: list[int] = []
        for i, pl in enumerate(self.planners):
            out = pl.propose_subgoal(z_cur_g[i, 0])
            proposals.append(out)
            if hasattr(out, "target_emb"):
                targets.append(out.target_emb.to(self.device).reshape(1, -1))
                self.telemetry["zoom_depths"].append(int(out.zoom_depth))
                h_proposals.append(int(out.horizon_eff))
                self.telemetry["horizons"].append(int(out.horizon_eff))
                if out.used_direct_veto:
                    self.telemetry["veto_count"] += 1
            else:
                z_tgt, h_u, dep, v_flag = out
                targets.append(z_tgt.to(self.device).reshape(1, -1))
                self.telemetry["zoom_depths"].append(int(dep))
                h_proposals.append(int(h_u))
                self.telemetry["horizons"].append(int(h_u))
                if v_flag:
                    self.telemetry["veto_count"] += 1
                if (
                    dep > 0
                    and getattr(pl, "veto_mode", "") == "exact_cost"
                    and getattr(getattr(pl, "graph", None), "veto_allowed", False)
                    and getattr(pl, "_z_goal", None) is not None
                ):
                    exact_veto_rows.append(i)

        tgt_stack = torch.cat(targets, dim=0).unsqueeze(1)  # [B, 1, D]
        level_info = dict(info_dict)
        level_info["embed_0"] = z_cur_l1
        level_info["goal_embed_0"] = tgt_stack

        h_use = self.fixed_horizon
        if self.enable_adaptive_horizon and h_proposals:
            h_use = max(self.receding_horizon, min(self.fixed_horizon, int(round(float(np.median(h_proposals))))))
        if steps_taken is not None and eval_budget is not None:
            rem_steps = max(int(eval_budget) - int(steps_taken), int(self._config.action_block))
            rem_blocks = (rem_steps + int(self._config.action_block) - 1) // int(self._config.action_block)
            h_use = max(self.receding_horizon, min(h_use, rem_blocks))

        if exact_veto_rows:
            self.telemetry["veto_opportunities"] += len(exact_veto_rows)
            direct_targets = [
                (self.planners[i]._z_goal.to(self.device).reshape(1, -1) if i in exact_veto_rows else targets[i])
                for i in range(len(self.planners))
            ]
            direct_tgt_stack = torch.cat(direct_targets, dim=0).unsqueeze(1)  # [B, 1, D]
            direct_info = dict(level_info)
            direct_info["goal_embed_0"] = direct_tgt_stack
            res_direct = self.inner_solver.solve(
                direct_info, init_action=None, planning_horizon=h_use, steps_taken=steps_taken, eval_budget=eval_budget
            )
            cost_last_n = max(1, int(getattr(self._config, "cost_last_n", 1)))
            direct_costs, cost_window, cost_source = self._extract_direct_costs(
                res_direct, direct_tgt_stack, cost_last_n, h_use
            )
            self.telemetry["direct_cost_sources"].add(cost_source)
            accepted: set[int] = set()
            if direct_costs is not None:
                for i in exact_veto_rows:
                    thresh = float(cost_window) * (float(self.planners[i].d1) ** 2)
                    c_val = float(direct_costs[i].item()) if torch.is_tensor(direct_costs[i]) else float(direct_costs[i])
                    self.telemetry["direct_costs"].append(c_val)
                    self.telemetry["direct_cost_thresh"] = thresh
                    if c_val <= thresh:
                        accepted.add(i)
                        self.telemetry["veto_count"] += 1
            if len(accepted) == len(exact_veto_rows):
                res = res_direct
            else:
                res_wp = self.inner_solver.solve(
                    level_info, init_action=None, planning_horizon=h_use, steps_taken=steps_taken, eval_budget=eval_budget
                )
                if accepted:
                    res = self._splice_accepted_direct(res_wp, res_direct, accepted)
                else:
                    res = res_wp
        else:
            res = self.inner_solver.solve(
                level_info,
                init_action=None,
                planning_horizon=h_use,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
            )

        # Optional choke-point extra zoom (`PAT-013` / `ANTI-010`) via `ZoomJEPAPlanner.refine_if_difficult`!
        if self.enable_choke_zoom and "predictions" in res:
            pred_emb = res["predictions"].get("predicted_embed_0")  # [B, H+1, D]
            if torch.is_tensor(pred_emb) and pred_emb.shape[1] >= 2:
                pred_last = pred_emb[:, -1].to(self.device)
                err_sq = (pred_last - tgt_stack[:, 0]).pow(2).sum(dim=-1)  # [B]
                did_split = False
                new_targets = [t.clone() for t in targets]
                new_h_props = list(h_proposals)
                for i, pl in enumerate(self.planners):
                    if hasattr(pl, "refine_if_difficult") and hasattr(proposals[i], "target_emb"):
                        ref = pl.refine_if_difficult(z_cur_g[i, 0], proposals[i], float(err_sq[i].item()))
                        if ref is not None:
                            new_targets[i] = ref.target_emb.to(self.device).reshape(1, -1)
                            new_h_props[i] = int(ref.horizon_eff)
                            did_split = True
                            self.telemetry["extra_zoom_count"] += 1
                if did_split:
                    level_info["goal_embed_0"] = torch.cat(new_targets, dim=0).unsqueeze(1)
                    h_ref = h_use
                    if self.enable_adaptive_horizon:
                        h_ref = max(self.receding_horizon, min(self.fixed_horizon, int(round(float(np.median(new_h_props))))))
                    res = self.inner_solver.solve(
                        level_info,
                        init_action=None,
                        planning_horizon=h_ref,
                        steps_taken=steps_taken,
                        eval_budget=eval_budget,
                    )

        self.telemetry["solves"] += len(self.planners)
        self.telemetry["plan_wall_s"] += float(time.perf_counter() - t0)
        return res


def execute_cube_arm(
    arm_spec: dict[str, Any],
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute a Track W4 `OGBench-Cube` SOTA Boss Fight arm with 100% same-data parity & exact `batch_size=1`."""
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from torchvision.transforms import v2 as transforms
    from data import IMAGENET_STATS  # type: ignore
    from eval_config_utils import _build_policy_plan_config  # type: ignore
    from hierarchical_solver import build_hierarchical_solver  # type: ignore

    t_job = time.perf_counter()
    arm = str(arm_spec["arm"])
    run_id = str(arm_spec.get("run_id") or arm)
    seed = int(arm_spec.get("seed", 42))
    chunk_size = int(arm_spec.get("chunk_size", 10))
    gd_batch_size = int(arm_spec.get("gd_batch_size", 1))
    eval_budget = int(arm_spec.get("eval_budget", 30))
    goal_offset_steps = int(arm_spec.get("goal_offset_steps", 20))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_trajs = ds_root / "eval_trajs/ogbench/goal_offset_20_pickup_val.pt"

    img_tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**IMAGENET_STATS),
            transforms.Resize(size=224),
        ]
    )
    transform = {"pixels": img_tf, "goal": img_tf}
    extra_logs: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # ARMS 1–3: Exact Official Baselines (`Flat_cube_lewm`, `H_JEPA_L3`, `H_JEPA_L4`)
    # ------------------------------------------------------------------
    if arm == "Flat_cube_lewm":
        ck_dir = ck_root / f"cube/cube_lewm/seed{seed}"
        model = torch.load(ck_dir / "cube_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        l1 = model.get_level(1)
        l1.planning_context = 1
        process = _load_cube_normalizer(ck_dir)
        solver = swm.solver.GradientSolver(
            model=l1,
            n_steps=90,
            batch_size=gd_batch_size,
            var_scale=1.0,
            num_samples=800,
            action_noise=0.0,
            device=device,
            seed=seed,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.05},
        )
        receding_h = int(arm_spec.get("receding_horizon", 2))
        plan_cfg = swm.PlanConfig(horizon=4, receding_horizon=receding_h, action_block=5, cost_last_n=2)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_cube_eval(
            policy=policy,
            process=process,
            eval_trajs_path=eval_trajs,
            eval_budget=eval_budget,
            goal_offset_steps=goal_offset_steps,
            chunk_size=chunk_size,
            seed=seed,
        )

    elif arm in ("H_JEPA_L3", "H_JEPA_L4"):
        depth = 3 if arm == "H_JEPA_L3" else 4
        mname = f"cube_hjepa_l{depth}"
        ck_dir = ck_root / f"cube/{mname}/seed{seed}"
        model = torch.load(ck_dir / f"{mname}_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        for lv in range(1, model.num_levels + 1):
            model.get_level(lv).planning_context = 1
        process = _load_cube_normalizer(ck_dir)
        cfg = OmegaConf.load(f"/root/H-JEPA/h_jepa/config/eval/cube_l{depth}.yaml")
        cfg.seed = seed
        if "receding_horizon" in arm_spec:
            cfg.hierarchical_plan_config.receding_horizon = int(arm_spec["receding_horizon"])
        for lv in range(1, depth + 1):
            cfg.solver.solvers[f"level{lv}"].batch_size = gd_batch_size
        plan_cfg = _build_policy_plan_config(cfg)
        solver = build_hierarchical_solver(cfg, model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_cube_eval(
            policy=policy,
            process=process,
            eval_trajs_path=eval_trajs,
            eval_budget=eval_budget,
            goal_offset_steps=goal_offset_steps,
            chunk_size=chunk_size,
            seed=seed,
        )

    elif arm == "H_JEPA_L4_official_verbatim":
        # 100.0% untouched official `h_jepa/planning_eval.py` path (`chunk_size=1, batch_size=1`, verbatim `cube_l4.yaml`!)
        import planning_eval  # type: ignore

        ck_path = ck_root / f"cube/cube_hjepa_l4/seed{seed}/cube_hjepa_l4_object.ckpt"
        cfg = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/cube_l4.yaml")
        cfg.cache_dir = str(ds_root)
        cfg.seed = seed
        cfg.policy = str(ck_path)
        cfg.load_eval_trajs_path = str(eval_trajs)
        cfg.eval.eval_budget = eval_budget
        m_out = planning_eval.run_planning_eval(cfg, model=None, results_dir=out_dir)
        succ_list = [int(bool(x)) for x in m_out["episode_successes"]]
        steps_mean = m_out.get("steps_to_success_success_only")
        res = {
            "success_rate_pct": round(float(m_out["success_rate"]), 2),
            "n_success": int(sum(succ_list)),
            "n_episodes": int(len(succ_list)),
            "episode_successes": succ_list,
            "mean_steps_to_success": round(float(steps_mean), 2) if (steps_mean is not None and np.isfinite(steps_mean)) else None,
            "eval_wall_s": round(float(m_out.get("evaluation_time", 0.0)), 2),
        }

    # ------------------------------------------------------------------
    # ARMS 4–6: `ShortHops_PAT006`, `ZoomJEPA_v2_H2_RH2`, `ZoomJEPA_v2_Adaptive_RH1`
    #           on frozen flat `cube_lewm` (100% same 9,800 training episodes!)
    # ------------------------------------------------------------------
    else:
        ck_dir = ck_root / f"cube/cube_lewm/seed{seed}"
        model = torch.load(ck_dir / "cube_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        l1 = model.get_level(1)
        l1.planning_context = 1
        process = _load_cube_normalizer(ck_dir)

        cache = torch.load(ds_root / f"cube_lewm_s{seed}_latents.pt", map_location="cpu", weights_only=False)
        z_train = cache["z_train"]
        ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
        st_train = np.asarray(cache["step_train"], dtype=np.int64)
        z_val = cache["z_val"]
        ep_val = np.asarray(cache["ep_val"], dtype=np.int64)
        diag = cache["diag"]
        d1_ref = float(diag["d1"])
        d_rand_ref = float(diag["d_rand"])
        sat_ratio = float(diag["sat_ratio"])

        val_eps_list = [z_val[ep_val == e].float() for e in range(min(100, int(cache["n_val_eps"])))]
        extra_logs["data_parity"] = {
            "space": "cube_lewm_l1",
            "n_train_eps": int(cache["n_train_eps"]),
            "n_train_blocks": int(len(z_train)),
            "diag": diag,
        }

        h_local = int(arm_spec.get("horizon_local", 2))
        receding_h = int(arm_spec.get("receding_horizon", 2))
        lr_gd = float(arm_spec.get("gd_lr", 0.1))
        num_samples = int(arm_spec.get("num_samples", 400))
        cost_last_n = int(arm_spec.get("cost_last_n", min(2, h_local)))
        use_qm_cost = bool(arm_spec.get("use_qm_local_cost", False))
        mid_mode = str(arm_spec.get("mid_mode", "flow"))  # "flow" | "mse"

        enable_adapt = bool(arm_spec.get("enable_adaptive_horizon", False))
        enable_choke = bool(arm_spec.get("enable_choke_zoom", False))
        cost_thresh = min(1.35 * (d1_ref**2), 0.65 * (d_rand_ref**2))

        if arm.startswith("ShortHops_PAT006"):
            hop_h = int(arm_spec.get("hop_h", 2))
            margin_m = int(arm_spec.get("margin_m", 1))
            veto_mode = str(arm_spec.get("veto_mode", "l2_proxy"))
            attach_k = int(arm_spec.get("attach_k", 8))
            charge_goal_dist = bool(arm_spec.get("charge_goal_dist", True))
            print(
                f"[{run_id}] Building directed PAT-006 FastOfflineGraph on {len(z_train)} nodes "
                f"(100% of 9,800 eps, hop={hop_h}, m={margin_m}, attach_k={attach_k}, veto={veto_mode})...",
                flush=True,
            )
            graph = FastOfflineGraph(
                z_train, ep_train, st_train, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, chunk_size=1024, device=device
            )
            extra_logs["graph"] = {
                "n_nodes": graph.n_nodes,
                "nn_edges": graph.num_nn_edges,
                "build_s": graph.build_s,
                "d1": round(graph.d1, 4),
                "sat_ratio": round(graph.sat_ratio, 4),
                "veto_allowed": bool(graph.veto_allowed),
                "hop_h": hop_h,
                "margin_m": margin_m,
                "attach_k": attach_k,
                "charge_goal_dist": charge_goal_dist,
                "veto_mode": veto_mode,
            }
            print(f"[{run_id}] Graph ready in {graph.build_s}s: {extra_logs['graph']}", flush=True)
            cost_model: torch.nn.Module = l1
            planner_factory: Callable[[int], Any] = lambda i: _FastShortHopsAntPlanner(
                graph,
                hop_h=hop_h,
                margin_m=margin_m,
                horizon=h_local,
                veto_mode=veto_mode,
                attach_k=attach_k,
                charge_goal_dist=charge_goal_dist,
                device=device,
            )
        else:
            from zoom_jepa.fourroom_runner import QuasimetricLocalCostModel
            from zoom_jepa.models import DeterministicMSEMidpoint

            # Pure neural graph-free `Zoom-JEPA v2` — shared per-seed weights cache!
            shared_weights = Path(out_root) / f"cube_zoom_v2_weights_s{seed}.pt"
            mse_weights = Path(out_root) / f"cube_zoom_v2_mse_s{seed}.pt"
            qm_steps = int(arm_spec.get("qm_steps", 8000))
            mid_steps = int(arm_spec.get("mid_steps", 10000))
            force_retrain = bool(arm_spec.get("force_retrain", False))
            d_lat = int(z_train.shape[-1])
            max_ep_len = int(st_train.max()) + 1
            max_span = min(16, max(4, max_ep_len - 1))

            if shared_weights.exists() and not force_retrain:
                print(f"[{run_id}] Loading shared cached Zoom-JEPA v2 weights {shared_weights.name} (zero QM retraining!)...", flush=True)
                ck = torch.load(shared_weights, map_location="cpu", weights_only=False)
                qm = QuasimetricStepDistance(
                    latent_dim=d_lat, hidden_dim=512, n_blocks=3, rev_leak=0.05
                ).to(device).eval()
                qm.load_state_dict(ck["qm_state"])
                qm.requires_grad_(False)
                qm_logs = dict(ck["qm_logs"])
                if mid_mode == "mse":
                    if mse_weights.exists():
                        mck = torch.load(mse_weights, map_location="cpu", weights_only=False)
                        mid_model: torch.nn.Module = DeterministicMSEMidpoint(latent_dim=d_lat, hidden_dim=512, n_blocks=4).to(device).eval()
                        mid_model.load_state_dict(mck["mse_state"])
                        mid_logs = dict(mck.get("mse_logs", {}))
                        extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": "mse", "train_wall_s": 0.0, "loaded_from_cache": True}
                    else:
                        t_tr = time.perf_counter()
                        print(f"[{run_id}] Training DeterministicMSEMidpoint ({mid_steps} steps, ZERO GRAPH) reusing cached QM...", flush=True)
                        mid_model, mid_logs = train_midpoint_stitched(
                            z_train, ep_train, st_train, stitched=None, stitched_frac=0.0, mode="mse",
                            steps=mid_steps, batch_size=1024, min_span=2, max_span=max_span, seed=seed, device=device,
                        )
                        torch.save({"mse_state": mid_model.state_dict(), "mse_logs": mid_logs}, mse_weights)
                        if on_checkpoint is not None:
                            on_checkpoint()
                        extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": "mse", "train_wall_s": round(time.perf_counter() - t_tr, 2)}
                else:
                    mid_model = ConditionalMidpointFlow(latent_dim=d_lat, hidden_dim=512, n_blocks=4).to(device).eval()
                    mid_model.load_state_dict(ck["flow_state"])
                    flow_logs = dict(ck.get("flow_logs", {}))
                    extra_logs["train"] = {"qm": qm_logs, "flow": flow_logs, "mid_mode": "flow", "train_wall_s": 0.0, "loaded_from_cache": True}
            else:
                t_tr = time.perf_counter()
                d_cap = float(max(20.0, max_ep_len + 4))
                print(
                    f"[{run_id}] Training pure-neural ZERO-GRAPH Quasimetric ({qm_steps} steps, max_span={max_span}, d_cap={d_cap}) on ALL {len(z_train)} blocks...",
                    flush=True,
                )
                qm, qm_logs = train_quasimetric_stitched(
                    z_train, ep_train, st_train, stitched=None, z_val_eps=val_eps_list,
                    steps=qm_steps, batch_size=1024, max_span=max_span, d_cap=d_cap, seed=seed, device=device,
                )
                qm.requires_grad_(False)
                print(f"[{run_id}] Quasimetric done: {qm_logs}", flush=True)
                mid_model, mid_logs = train_midpoint_stitched(
                    z_train, ep_train, st_train, stitched=None, stitched_frac=0.0, mode=mid_mode,
                    steps=mid_steps, batch_size=1024, min_span=2, max_span=max_span, seed=seed, device=device,
                )
                print(f"[{run_id}] Midpoint ({mid_mode}) done: {mid_logs}", flush=True)
                extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": mid_mode, "train_wall_s": round(time.perf_counter() - t_tr, 2)}
                if mid_mode == "flow":
                    torch.save(
                        {"qm_state": qm.state_dict(), "flow_state": mid_model.state_dict(), "qm_logs": qm_logs, "flow_logs": mid_logs, "diag": diag},
                        shared_weights,
                    )
                else:
                    torch.save({"mse_state": mid_model.state_dict(), "mse_logs": mid_logs}, mse_weights)
                if on_checkpoint is not None:
                    on_checkpoint()

            qm_d_rand = float(qm_logs["qm/d_rand_mean"])
            h_max_cfg = float(arm_spec.get("h_max", 2.4))
            h_min_cfg = float(arm_spec.get("h_min", 1.2))
            pop_cfg = float(arm_spec.get("pop_thresh", 1.1))
            horizon_min_cfg = (1 if (enable_adapt and sat_ratio < 0.5 and receding_h == 1) else h_local)
            cost_model = QuasimetricLocalCostModel(l1, qm) if use_qm_cost else l1

            planner_factory = lambda i: ZoomJEPAPlanner(
                qm,
                mid_model,
                d1_ref=d1_ref,
                d_rand_ref=d_rand_ref,
                qm_d_rand=qm_d_rand,
                h_max=h_max_cfg,
                h_min=h_min_cfg,
                pop_thresh=pop_cfg,
                horizon_max=h_local,
                horizon_min=horizon_min_cfg,
                max_depth=4,
                num_flow_samples=8,
                ode_steps=8,
                use_persistent_stack=True,
                use_adaptive_horizon=enable_adapt,
                use_difficulty_zoom=enable_choke,
                seed=seed + i,
                name=run_id,
            )

        inner_solver = swm.solver.GradientSolver(
            model=cost_model,
            n_steps=90,
            batch_size=gd_batch_size,
            var_scale=1.0,
            num_samples=num_samples,
            action_noise=0.0,
            device=device,
            seed=seed,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": lr_gd},
        )
        plan_cfg = swm.PlanConfig(
            horizon=h_local, receding_horizon=receding_h, action_block=5, cost_last_n=cost_last_n
        )

        wrapper_solver = CubeSubgoalSolver(
            hjepa_model=model,
            inner_solver=inner_solver,
            planner_factory=planner_factory,
            fixed_horizon=h_local,
            receding_horizon=receding_h,
            enable_adaptive_horizon=enable_adapt,
            enable_choke_zoom=enable_choke,
            cost_thresh=cost_thresh,
            device=device,
        )
        policy = swm.policy.WorldModelPolicy(
            solver=wrapper_solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_cube_eval(
            policy=policy,
            process=process,
            eval_trajs_path=eval_trajs,
            eval_budget=eval_budget,
            goal_offset_steps=goal_offset_steps,
            chunk_size=chunk_size,
            seed=seed,
        )
        tel = wrapper_solver.telemetry
        tel_summary = wrapper_solver.build_telemetry_summary()
        tel_summary["mean_horizon"] = round(float(np.mean(tel["horizons"])), 3) if tel["horizons"] else float(h_local)
        tel_summary["extra_zoom_count"] = int(tel.get("extra_zoom_count", 0))
        extra_logs["telemetry"] = tel_summary

    summary = {
        "run_id": run_id,
        "arm": arm,
        "seed": seed,
        **res,
        **extra_logs,
        "wall_s": round(time.perf_counter() - t_job, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{run_id}] DONE SR={summary['success_rate_pct']}% ({summary['n_success']}/{summary['n_episodes']}) wall={summary['wall_s']}s", flush=True)
    return summary
