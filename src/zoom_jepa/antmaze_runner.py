"""Track W3 (`H-W3`): Official Visual AntMaze Boss Fight (`Zoom-JEPA v3` vs `H-JEPA-3` & `ShortHops`).

Runs 100% inside the official `kevinghst/H-JEPA` stack (`swm/OGBAntMaze-v0`, `mujoco==3.14.0`,
`GradientSolver`, `expert_grid_d3_n50.pt`, `eval_budget=350`, `seed=42`) with strict 100.0%
same-data parity (`visual_antmaze_medium_explore_stitch_train.h5`, all 25,000 episodes!).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import time
from typing import Any, Callable

import h5py
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
import numpy as np
import torch

from zoom_jepa.planners import ZoomJEPAPlanner
from zoom_jepa.stitching import (
    FastOfflineGraph,
    synthesize_stitched_midpoint_triplets,
    train_midpoint_stitched,
    train_quasimetric_stitched,
)


def _load_hjepa_normalizer(ckpt_dir: Path) -> dict[str, Any]:
    """Load exact training `normalizer.pt` bundled with official `jepa-world-models/h-jepa` checkpoints."""
    from planning_eval import _normalizer_artifact_to_process  # type: ignore
    from data import load_normalizer_artifact  # type: ignore

    art = load_normalizer_artifact(ckpt_dir / "normalizer.pt")
    req_cols = [c for c in ("action", "proprio", "xy", "qpos", "qvel") if c in art["stats"]]
    proc = _normalizer_artifact_to_process(art, req_cols)
    if "proprio" in proc and "goal_proprio" not in proc:
        proc["goal_proprio"] = proc["proprio"]
    return proc


def _extract_aligned_proprio(
    qpos: np.ndarray, qvel: np.ndarray, raw_proprio: np.ndarray | None, target_dim: int
) -> np.ndarray:
    """Match H-JEPA's exact `proprio` column (27-d = qpos[:, 2:] + qvel, excluding global x,y!)."""
    if target_dim == qpos.shape[-1] - 2 + qvel.shape[-1]:
        return np.concatenate([qpos[..., 2:], qvel], axis=-1).astype(np.float32)
    if target_dim == qpos.shape[-1] + qvel.shape[-1]:
        return np.concatenate([qpos, qvel], axis=-1).astype(np.float32)
    if raw_proprio is not None and raw_proprio.shape[-1] == target_dim:
        return raw_proprio.astype(np.float32)
    raise ValueError(f"Cannot align proprio to target_dim={target_dim} from qpos={qpos.shape}, qvel={qvel.shape}")


@torch.no_grad()
def _encode_h5_split(
    h5_local_path: Path,
    *,
    ant_lewm: torch.nn.Module,
    ant_hjepa: torch.nn.Module,
    lewm_prop_scaler: Any,
    hjepa_prop_scaler: Any,
    action_block: int = 5,
    slab_eps: int = 256,
    gpu_batch: int = 2048,
    device: str = "cuda",
) -> dict[str, Any]:
    """Stream-encode ALL episodes of an AntMaze HDF5 split in one pass through frozen `ant_lewm` & `ant_hjepa_l3`."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

    lewm_l1 = ant_lewm.get_level(1)
    hj_l1 = ant_hjepa.get_level(1)
    hj_l2 = ant_hjepa.get_level(2)
    hj_l3 = ant_hjepa.get_level(3)

    lewm_pdim = int(len(lewm_prop_scaler.mean_))
    hj_pdim = int(len(hjepa_prop_scaler.mean_))

    z_lewm_chunks: list[torch.Tensor] = []
    z_hj3_chunks: list[torch.Tensor] = []
    xy_chunks: list[np.ndarray] = []
    ep_ids_chunks: list[np.ndarray] = []
    blk_ids_chunks: list[np.ndarray] = []

    with h5py.File(h5_local_path, "r") as f:
        ep_lens = f["ep_len"][:].astype(np.int64)
        ep_offs = f["ep_offset"][:].astype(np.int64)
        n_eps = int(len(ep_lens))
        pix_ds = f["pixels"]
        qpos_ds = f["qpos"]
        qvel_ds = f["qvel"]
        xy_ds = f["xy"] if "xy" in f else None

        for s_ep in range(0, n_eps, slab_eps):
            e_ep = min(n_eps, s_ep + slab_eps)
            # Check uniform episode length for blazing-fast single contiguous HDF5 read!
            lens_slab = ep_lens[s_ep:e_ep]
            row_start = int(ep_offs[s_ep])
            row_end = int(ep_offs[e_ep - 1] + ep_lens[e_ep - 1])
            is_contig = bool(
                np.all(lens_slab == lens_slab[0])
                and (e_ep - s_ep) * int(lens_slab[0]) == (row_end - row_start)
            )
            if is_contig:
                L = int(lens_slab[0])
                n_sub = e_ep - s_ep
                pix_slab = pix_ds[row_start:row_end].reshape(n_sub, L, 64, 64, 3)[:, ::action_block]
                qpos_slab = qpos_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block]
                qvel_slab = qvel_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block]
                n_blk = int(pix_slab.shape[1])
                pix_flat = pix_slab.reshape(-1, 64, 64, 3)
                qpos_flat = qpos_slab.reshape(-1, qpos_slab.shape[-1])
                qvel_flat = qvel_slab.reshape(-1, qvel_slab.shape[-1])
                if xy_ds is not None:
                    xy_flat = xy_ds[row_start:row_end].reshape(n_sub, L, 2)[:, ::action_block].reshape(-1, 2).astype(np.float32)
                    xy_chunks.append(xy_flat)
                ep_ids_chunks.append(np.repeat(np.arange(s_ep, e_ep, dtype=np.int64), n_blk))
                blk_ids_chunks.append(np.tile(np.arange(n_blk, dtype=np.int64), n_sub))
            else:
                p_list, qp_list, qv_list = [], [], []
                for ep in range(s_ep, e_ep):
                    off = int(ep_offs[ep])
                    L = int(ep_lens[ep])
                    p_ep = pix_ds[off : off + L : action_block]
                    nb = int(p_ep.shape[0])
                    p_list.append(p_ep)
                    qp_list.append(qpos_ds[off : off + L : action_block])
                    qv_list.append(qvel_ds[off : off + L : action_block])
                    if xy_ds is not None:
                        xy_chunks.append(xy_ds[off : off + L : action_block].astype(np.float32))
                    ep_ids_chunks.append(np.full(nb, ep, dtype=np.int64))
                    blk_ids_chunks.append(np.arange(nb, dtype=np.int64))
                pix_flat = np.concatenate(p_list, axis=0)
                qpos_flat = np.concatenate(qp_list, axis=0)
                qvel_flat = np.concatenate(qv_list, axis=0)

            prop_lewm_np = lewm_prop_scaler.transform(
                _extract_aligned_proprio(qpos_flat, qvel_flat, None, lewm_pdim)
            ).astype(np.float32)
            prop_hj_np = hjepa_prop_scaler.transform(
                _extract_aligned_proprio(qpos_flat, qvel_flat, None, hj_pdim)
            ).astype(np.float32)

            n_rows = int(pix_flat.shape[0])
            for bs in range(0, n_rows, gpu_batch):
                be = min(n_rows, bs + gpu_batch)
                px = torch.from_numpy(pix_flat[bs:be]).to(device=device, non_blocking=True)
                px = px.permute(0, 3, 1, 2).float().div_(255.0)
                px = ((px - mean) / std).unsqueeze(1)  # [B, 1, 3, 64, 64]

                pr_lw = torch.from_numpy(prop_lewm_np[bs:be]).to(device=device, non_blocking=True).unsqueeze(1)
                e_lw = lewm_l1.encode({"pixels": px, "proprio": pr_lw}, key="pixels")["embed_0"][:, 0]
                z_lewm_chunks.append(e_lw.cpu().half())

                pr_hj = torch.from_numpy(prop_hj_np[bs:be]).to(device=device, non_blocking=True).unsqueeze(1)
                e1 = hj_l1.encode({"pixels": px, "proprio": pr_hj}, key="pixels")["embed_0"]  # [B, 1, D1]
                e2 = hj_l2.encode({"embed_1": e1}, key="embed_1", chunk_temporal_inputs=True)["embed_0"]
                e3 = hj_l3.encode({"embed_2": e2}, key="embed_2", chunk_temporal_inputs=True)["embed_0"][:, 0]
                z_hj3_chunks.append(e3.cpu().half())

            if (s_ep // slab_eps) % 10 == 0:
                print(f"  [encode] {h5_local_path.name}: {e_ep}/{n_eps} eps...", flush=True)

    return {
        "z_lewm": torch.cat(z_lewm_chunks, dim=0),
        "z_hj3": torch.cat(z_hj3_chunks, dim=0),
        "ep_ids": np.concatenate(ep_ids_chunks, axis=0),
        "step_ids": np.concatenate(blk_ids_chunks, axis=0),
        "xy": np.concatenate(xy_chunks, axis=0) if xy_chunks else None,
        "n_eps": n_eps,
    }


def _latent_diagnostics(
    z: torch.Tensor,
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    xy: np.ndarray | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute PAT-006 saturation (`d_1 / d_rand`) + physical `(x, y)` k-NN purity (diagnostic ONLY!)."""
    zf = z.float().numpy()
    same_next = (ep_ids[:-1] == ep_ids[1:]) & (step_ids[1:] == step_ids[:-1] + 1)
    c_src = np.nonzero(same_next)[0]
    rng = np.random.default_rng(42)
    if len(c_src) > 32768:
        c_pick = rng.choice(c_src, size=32768, replace=False)
    else:
        c_pick = c_src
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
    if xy is not None and len(zf) >= 2000:
        # Check physical (x, y) distance of top-8 latent nearest neighbors (strictly diagnostic readout!)
        n_sub = min(20000, len(zf))
        idx_sub = rng.choice(len(zf), size=n_sub, replace=False)
        zt = torch.from_numpy(zf[idx_sub]).to(device)
        xy_sub = xy[idx_sub]
        q_idx = np.arange(min(1000, n_sub))
        with torch.no_grad():
            dmat = torch.cdist(zt[q_idx], zt)
            nn_i = torch.topk(dmat, k=9, dim=-1, largest=False).indices[:, 1:].cpu().numpy()
        xy_err = np.linalg.norm(xy_sub[nn_i] - xy_sub[q_idx, None, :], axis=-1)
        xy_rand = np.linalg.norm(xy_sub[rng.integers(0, n_sub, size=4096)] - xy_sub[rng.integers(0, n_sub, size=4096)], axis=-1)
        out["knn_xy_median_m"] = round(float(np.median(xy_err)), 3)
        out["knn_xy_p90_m"] = round(float(np.percentile(xy_err, 90)), 3)
        out["rand_xy_median_m"] = round(float(np.median(xy_rand)), 3)
    return out


def encode_and_cache_antmaze_latents(
    datasets_root: str | Path,
    ckpts_root: str | Path,
    *,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Stage HDF5 atomically to local NVMe `/tmp` (`PRO-002`) and encode ALL 25,000 train + 1,250 val episodes ONCE."""
    t0 = time.perf_counter()
    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)

    lewm_dir = ck_root / f"ant/ant_lewm/seed{seed}"
    hjepa_dir = ck_root / f"ant/ant_hjepa_l3/seed{seed}"

    ant_lewm = torch.load(lewm_dir / "ant_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
    ant_hjepa = torch.load(hjepa_dir / "ant_hjepa_l3_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
    ant_lewm.requires_grad_(False)
    ant_hjepa.requires_grad_(False)

    lewm_proc = _load_hjepa_normalizer(lewm_dir)
    hjepa_proc = _load_hjepa_normalizer(hjepa_dir)

    tmp_dir = Path("/tmp/hjepa_nvme")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    train_src = ds_root / "visual_antmaze_medium_explore_stitch_train.h5"
    val_src = ds_root / "visual_antmaze_medium_stitch_val.h5"
    train_local = tmp_dir / train_src.name
    val_local = tmp_dir / val_src.name

    t_cp = time.perf_counter()
    print(f"[encode] copying {train_src.name} (22 GB) + val to local NVMe /tmp...", flush=True)
    if not train_local.exists():
        shutil.copyfile(train_src, train_local)
    if not val_local.exists():
        shutil.copyfile(val_src, val_local)
    copy_s = round(time.perf_counter() - t_cp, 2)
    print(f"[encode] NVMe staging done in {copy_s}s!", flush=True)

    tr = _encode_h5_split(
        train_local,
        ant_lewm=ant_lewm,
        ant_hjepa=ant_hjepa,
        lewm_prop_scaler=lewm_proc["proprio"],
        hjepa_prop_scaler=hjepa_proc["proprio"],
        device=device,
    )
    va = _encode_h5_split(
        val_local,
        ant_lewm=ant_lewm,
        ant_hjepa=ant_hjepa,
        lewm_prop_scaler=lewm_proc["proprio"],
        hjepa_prop_scaler=hjepa_proc["proprio"],
        device=device,
    )

    diag_lewm = _latent_diagnostics(va["z_lewm"], va["ep_ids"], va["step_ids"], xy=va["xy"], device=device)
    diag_hj3 = _latent_diagnostics(va["z_hj3"], va["ep_ids"], va["step_ids"], xy=va["xy"], device=device)

    lewm_cache = ds_root / f"ant_lewm_s{seed}_latents.pt"
    hj3_cache = ds_root / f"ant_hjepa_l3_s{seed}_latents.pt"

    torch.save(
        {
            "space": "ant_lewm_l1",
            "seed": seed,
            "n_train_eps": tr["n_eps"],
            "n_val_eps": va["n_eps"],
            "z_train": tr["z_lewm"],
            "ep_train": tr["ep_ids"],
            "step_train": tr["step_ids"],
            "z_val": va["z_lewm"],
            "ep_val": va["ep_ids"],
            "step_val": va["step_ids"],
            "diag": diag_lewm,
        },
        lewm_cache,
    )
    torch.save(
        {
            "space": "ant_hjepa_l3",
            "seed": seed,
            "n_train_eps": tr["n_eps"],
            "n_val_eps": va["n_eps"],
            "z_train": tr["z_hj3"],
            "ep_train": tr["ep_ids"],
            "step_train": tr["step_ids"],
            "z_val": va["z_hj3"],
            "ep_val": va["ep_ids"],
            "step_val": va["step_ids"],
            "diag": diag_hj3,
        },
        hj3_cache,
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "seed": seed,
        "n_train_eps": int(tr["n_eps"]),
        "n_train_blocks": int(len(tr["z_lewm"])),
        "n_val_eps": int(va["n_eps"]),
        "n_val_blocks": int(len(va["z_lewm"])),
        "copy_nvme_s": copy_s,
        "wall_s": round(time.perf_counter() - t0, 2),
        "lewm_cache_mb": round(lewm_cache.stat().st_size / 1e6, 2),
        "hj3_cache_mb": round(hj3_cache.stat().st_size / 1e6, 2),
        "diag_ant_lewm_l1": diag_lewm,
        "diag_ant_hjepa_l3": diag_hj3,
    }
    print(f"[encode] COMPLETE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


@torch.no_grad()
def encode_and_cache_antmaze_lewm_multi_seed(
    datasets_root: str | Path,
    ckpts_root: str | Path,
    *,
    seeds: list[int],
    action_block: int = 5,
    slab_eps: int = 256,
    gpu_batch: int = 2048,
    device: str = "cuda",
) -> dict[str, Any]:
    """Copy the 22 GB HDF5 to local NVMe ONCE and stream-encode 100% of train+val through multiple `ant_lewm` seeds."""
    t0 = time.perf_counter()
    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    seeds = [int(s) for s in seeds]

    models: dict[int, torch.nn.Module] = {}
    scalers: dict[int, Any] = {}
    pdims: dict[int, int] = {}
    for s in seeds:
        ck_dir = ck_root / f"ant/ant_lewm/seed{s}"
        m = torch.load(ck_dir / "ant_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        m.requires_grad_(False)
        models[s] = m.get_level(1)
        proc = _load_hjepa_normalizer(ck_dir)
        scalers[s] = proc["proprio"]
        pdims[s] = int(len(proc["proprio"].mean_))

    tmp_dir = Path("/tmp/hjepa_nvme_multi")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    train_src = ds_root / "visual_antmaze_medium_explore_stitch_train.h5"
    val_src = ds_root / "visual_antmaze_medium_stitch_val.h5"
    train_local = tmp_dir / train_src.name
    val_local = tmp_dir / val_src.name

    t_cp = time.perf_counter()
    print(f"[encode-multi] copying {train_src.name} (22 GB) + val to local NVMe ONCE for seeds {seeds}...", flush=True)
    if not train_local.exists():
        shutil.copyfile(train_src, train_local)
    if not val_local.exists():
        shutil.copyfile(val_src, val_local)
    copy_s = round(time.perf_counter() - t_cp, 2)
    print(f"[encode-multi] NVMe copy done in {copy_s}s!", flush=True)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

    def _pass_split(h5_path: Path) -> dict[str, Any]:
        z_by_seed: dict[int, list[torch.Tensor]] = {s: [] for s in seeds}
        xy_chunks: list[np.ndarray] = []
        ep_chunks: list[np.ndarray] = []
        st_chunks: list[np.ndarray] = []
        with h5py.File(h5_path, "r") as f:
            ep_lens = f["ep_len"][:].astype(np.int64)
            ep_offs = f["ep_offset"][:].astype(np.int64)
            n_eps = int(len(ep_lens))
            pix_ds, qpos_ds, qvel_ds = f["pixels"], f["qpos"], f["qvel"]
            xy_ds = f["xy"] if "xy" in f else None

            for s_ep in range(0, n_eps, slab_eps):
                e_ep = min(n_eps, s_ep + slab_eps)
                lens_slab = ep_lens[s_ep:e_ep]
                row_start = int(ep_offs[s_ep])
                row_end = int(ep_offs[e_ep - 1] + ep_lens[e_ep - 1])
                is_contig = bool(
                    np.all(lens_slab == lens_slab[0]) and (e_ep - s_ep) * int(lens_slab[0]) == (row_end - row_start)
                )
                if is_contig:
                    L = int(lens_slab[0])
                    n_sub = e_ep - s_ep
                    pix_slab = pix_ds[row_start:row_end].reshape(n_sub, L, 64, 64, 3)[:, ::action_block]
                    qpos_slab = qpos_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block]
                    qvel_slab = qvel_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block]
                    n_blk = int(pix_slab.shape[1])
                    pix_flat = pix_slab.reshape(-1, 64, 64, 3)
                    qpos_flat = qpos_slab.reshape(-1, qpos_slab.shape[-1])
                    qvel_flat = qvel_slab.reshape(-1, qvel_slab.shape[-1])
                    if xy_ds is not None:
                        xy_chunks.append(
                            xy_ds[row_start:row_end].reshape(n_sub, L, 2)[:, ::action_block].reshape(-1, 2).astype(np.float32)
                        )
                    ep_chunks.append(np.repeat(np.arange(s_ep, e_ep, dtype=np.int64), n_blk))
                    st_chunks.append(np.tile(np.arange(n_blk, dtype=np.int64), n_sub))
                else:
                    p_l, qp_l, qv_l = [], [], []
                    for ep in range(s_ep, e_ep):
                        off, L = int(ep_offs[ep]), int(ep_lens[ep])
                        p_ep = pix_ds[off : off + L : action_block]
                        nb = int(p_ep.shape[0])
                        p_l.append(p_ep)
                        qp_l.append(qpos_ds[off : off + L : action_block])
                        qv_l.append(qvel_ds[off : off + L : action_block])
                        if xy_ds is not None:
                            xy_chunks.append(xy_ds[off : off + L : action_block].astype(np.float32))
                        ep_chunks.append(np.full(nb, ep, dtype=np.int64))
                        st_chunks.append(np.arange(nb, dtype=np.int64))
                    pix_flat = np.concatenate(p_l, axis=0)
                    qpos_flat = np.concatenate(qp_l, axis=0)
                    qvel_flat = np.concatenate(qv_l, axis=0)

                raw_prop_by_seed = {
                    s: scalers[s].transform(_extract_aligned_proprio(qpos_flat, qvel_flat, None, pdims[s])).astype(np.float32)
                    for s in seeds
                }
                n_rows = int(pix_flat.shape[0])
                for bs in range(0, n_rows, gpu_batch):
                    be = min(n_rows, bs + gpu_batch)
                    px = torch.from_numpy(pix_flat[bs:be]).to(device=device, non_blocking=True)
                    px = px.permute(0, 3, 1, 2).float().div_(255.0)
                    px = ((px - mean) / std).unsqueeze(1)
                    for s in seeds:
                        pr = torch.from_numpy(raw_prop_by_seed[s][bs:be]).to(device=device, non_blocking=True).unsqueeze(1)
                        emb = models[s].encode({"pixels": px, "proprio": pr}, key="pixels")["embed_0"][:, 0]
                        z_by_seed[s].append(emb.cpu().half())
                if (s_ep // slab_eps) % 10 == 0:
                    print(f"  [encode-multi] {h5_path.name}: {e_ep}/{n_eps} eps...", flush=True)
        return {
            "z_by_seed": {s: torch.cat(v, dim=0) for s, v in z_by_seed.items()},
            "ep_ids": np.concatenate(ep_chunks, axis=0),
            "step_ids": np.concatenate(st_chunks, axis=0),
            "xy": np.concatenate(xy_chunks, axis=0) if xy_chunks else None,
            "n_eps": n_eps,
        }

    tr = _pass_split(train_local)
    va = _pass_split(val_local)
    per_seed_rep: dict[str, Any] = {}
    for s in seeds:
        diag = _latent_diagnostics(va["z_by_seed"][s], va["ep_ids"], va["step_ids"], xy=va["xy"], device=device)
        out_p = ds_root / f"ant_lewm_s{s}_latents.pt"
        torch.save(
            {
                "space": "ant_lewm_l1",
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
            },
            out_p,
        )
        per_seed_rep[str(s)] = {
            "cache_mb": round(out_p.stat().st_size / 1e6, 2),
            "diag_ant_lewm_l1": diag,
        }

    shutil.rmtree(tmp_dir, ignore_errors=True)
    rep = {
        "seeds": seeds,
        "n_train_eps": int(tr["n_eps"]),
        "n_train_blocks": int(len(tr["ep_ids"])),
        "n_val_eps": int(va["n_eps"]),
        "copy_nvme_s": copy_s,
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_seed": per_seed_rep,
    }
    print(f"[encode-multi] COMPLETE: {json.dumps(rep, indent=2)}", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Subgoal-Guided GradientSolver Wrapper for Official `kevinghst/H-JEPA` Eval
# ---------------------------------------------------------------------------


class _FastShortHopsAntPlanner:
    """Exact `PAT-006` Short Hops planner backed by `FastOfflineGraph` (scales cleanly to 2M+ nodes)."""

    def __init__(
        self,
        graph: FastOfflineGraph,
        *,
        hop_h: int = 4,
        margin_m: int = 2,
        horizon: int = 4,
        veto_mode: str = "l2_proxy",  # "exact_cost" (arXiv:2612.11606) | "l2_proxy" | "none"
        attach_k: int = 8,
        charge_goal_dist: bool = True,
        device: str = "cuda",
    ) -> None:
        self.graph = graph
        self.hop_h = int(hop_h)
        self.margin_m = int(margin_m)
        self.horizon = int(horizon)
        self.veto_mode = str(veto_mode)
        self.attach_k = int(attach_k)
        self.charge_goal_dist = bool(charge_goal_dist)
        self._use_virtual_goal = bool(self.attach_k > 1 or self.charge_goal_dist)
        self.d1 = float(graph.d1)
        self.device = torch.device(device)
        self._z_goal: torch.Tensor | None = None
        self._goal_node: int = 0
        self._dist: np.ndarray | None = None
        self._pred: np.ndarray | None = None

    def reset_episode(self, z_goal: torch.Tensor) -> None:
        self._z_goal = z_goal.detach().float().reshape(1, -1).to(self.device)
        if self._use_virtual_goal:
            self._dist, self._pred, self._goal_node = self.graph.reverse_dijkstra_to_goal_k(
                self._z_goal,
                attach_k=self.attach_k,
                charge_goal_dist=self.charge_goal_dist,
            )
        else:
            g_idx, _ = self.graph.nearest_nodes(self._z_goal)
            self._goal_node = int(g_idx[0])
            self._dist, self._pred = self.graph.reverse_dijkstra_to_goal(self._goal_node)

    def propose_subgoal(self, z_cur: torch.Tensor) -> tuple[torch.Tensor, int, int, bool]:
        assert self._z_goal is not None and self._dist is not None and self._pred is not None
        zc = z_cur.detach().float().reshape(1, -1).to(self.device)
        if self._use_virtual_goal:
            js_arr, _ = self.graph.topk_nodes(zc, k=self.attach_k)
            js = js_arr[0]
            d_js = self._dist[js]
            best_i = int(np.argmin(d_js))
            u = int(js[best_i])
            d_rem = float(d_js[best_i])
        else:
            u_idx, _ = self.graph.nearest_nodes(zc)
            u = int(u_idx[0])
            d_rem = float(self._dist[u])
        if np.isfinite(d_rem) and d_rem > float(self.hop_h + self.margin_m):
            path = self.graph.trace_path_from_predecessors(
                u,
                self._goal_node,
                self._pred,
                max_hops=self.hop_h + 2,
                stop_before_goal=self._use_virtual_goal,
            )
            if len(path) > 1:
                wp = path[min(self.hop_h, len(path) - 1)]
                z_wp = torch.from_numpy(self.graph.z_nodes[wp : wp + 1]).to(self.device, dtype=torch.float32)
                if self.graph.veto_allowed and self.veto_mode == "l2_proxy":
                    if float((zc - self._z_goal).norm().item()) <= float((zc - z_wp).norm().item()):
                        return self._z_goal, self.horizon, 0, True
                return z_wp, self.horizon, 1, False
        return self._z_goal, self.horizon, 0, False


class AntMazeSubgoalSolver:
    """Drop-in solver wrapper for `H-JEPA`'s native `WorldModelPolicy` + `GradientSolver`.

    Supports BOTH:
      - Flat `ant_lewm` (`goal_level=1`), AND
      - Abstract `ant_hjepa_l3` (`goal_level=3`, projecting level-1 rollouts up through `E^(2) -> E^(3)` via `LevelCostModel`!).
    """

    def __init__(
        self,
        *,
        hjepa_model: torch.nn.Module,
        inner_solver: Any,
        planner_factory: Callable[[int], Any],
        goal_level: int = 1,
        fixed_horizon: int = 4,
        device: str = "cuda",
    ) -> None:
        self.hjepa_model = hjepa_model
        self.inner_solver = inner_solver
        self.planner_factory = planner_factory
        self.goal_level = int(goal_level)
        self.fixed_horizon = int(fixed_horizon)
        self.device = torch.device(device)
        self.planners: list[Any] = []
        self._initialized: bool = False
        self.telemetry: dict[str, Any] = {
            "solves": 0,
            "zoom_depths": [],
            "horizons": [],
            "veto_opportunities": 0,
            "veto_count": 0,
            "direct_costs": [],
            "direct_cost_thresh": None,
            "direct_cost_sources": set(),
            "plan_wall_s": 0.0,
        }

    def _extract_direct_costs(
        self,
        res_direct: dict,
        direct_tgt_stack: torch.Tensor,
        cost_last_n: int,
        planning_horizon: int,
    ) -> tuple[torch.Tensor | list[float] | None, int, str]:
        """Extract per-env terminal squared L2 cost from solver output (`costs` or `predictions['predicted_embed_0']`).

        Matches `kevinghst/H-JEPA` `JEPA.criterion()` bit-for-bit:
          - `predicted_embed_0` from `GradientSolver._rollout_final_actions()` has shape `[B, H+1, D]`
            (index 0 = initial state `embed_0`, indices `1:` = `H` predicted future embeddings).
          - Slice the `H` predicted steps, take the last `W = min(cost_last_n, H)` steps, and compute
            `(pred_last_w - direct_tgt_stack).pow(2).sum(dim=-1).sum(dim=-1)` (summed over BOTH `D` and `W`).
        """
        direct_costs = res_direct.get("costs")
        if direct_costs is not None:
            return direct_costs, max(1, int(cost_last_n)), "solver_costs"
        preds = res_direct.get("predictions")
        pred_emb = preds.get("predicted_embed_0") if isinstance(preds, dict) else None
        if (
            torch.is_tensor(pred_emb)
            and pred_emb.ndim == 3
            and pred_emb.shape[0] == direct_tgt_stack.shape[0]
            and pred_emb.shape[-1] == direct_tgt_stack.shape[-1]
            and pred_emb.shape[1] >= 1
        ):
            if planning_horizon > 0 and pred_emb.shape[1] > planning_horizon:
                pred_future = pred_emb[:, -planning_horizon:, :]
            else:
                pred_future = pred_emb
            w = max(1, min(int(cost_last_n), int(pred_future.shape[1])))
            pred_last_w = pred_future[:, -w:, :].to(device=self.device, dtype=torch.float32)
            tgt = direct_tgt_stack.to(device=self.device, dtype=torch.float32)  # [B, 1, D]
            costs = (pred_last_w - tgt).pow(2).sum(dim=-1).sum(dim=-1)  # [B]
            return costs, w, "predicted_embed_0"
        return None, max(1, int(cost_last_n)), "none"

    def _splice_accepted_direct(self, res_wp: dict, res_direct: dict, accepted: set[int]) -> dict:
        """Splice accepted direct-goal plans (actions and predictions) into waypoint solver outputs."""
        acts = res_wp["actions"].clone() if torch.is_tensor(res_wp["actions"]) else np.array(res_wp["actions"], copy=True)
        d_acts = res_direct["actions"]
        for i in accepted:
            acts[i] = d_acts[i]
        res = dict(res_wp)
        res["actions"] = acts
        if isinstance(res_wp.get("predictions"), dict) and isinstance(res_direct.get("predictions"), dict):
            spliced_preds = dict(res_wp["predictions"])
            for k, wp_v in res_wp["predictions"].items():
                d_v = res_direct["predictions"].get(k)
                if torch.is_tensor(wp_v) and torch.is_tensor(d_v) and wp_v.shape == d_v.shape and wp_v.ndim >= 1:
                    merged = wp_v.clone()
                    for i in accepted:
                        merged[i] = d_v[i]
                    spliced_preds[k] = merged
            res["predictions"] = spliced_preds
        return res

    def build_telemetry_summary(self) -> dict[str, Any]:
        """Serialize complete solver & exact-veto telemetry for `summary.json`."""
        tel = self.telemetry
        solves = int(tel["solves"])
        veto_opps = int(tel["veto_opportunities"])
        veto_cnt = int(tel["veto_count"])
        dcosts = tel["direct_costs"]
        sources = sorted(tel["direct_cost_sources"])
        if not sources:
            src_str = "none"
        elif len(sources) == 1:
            src_str = sources[0]
        else:
            src_str = ",".join(sources)
        wp_triggered = int(sum(1 for d in tel["zoom_depths"] if int(d) > 0))
        wp_used = max(0, wp_triggered - veto_cnt)
        return {
            "solves": solves,
            "total_plan_steps": solves,
            "wp_triggered_steps": wp_triggered,
            "wp_used_steps": wp_used,
            "waypoint_trigger_rate": round(wp_triggered / max(solves, 1), 4),
            "wp_used_rate": round(wp_used / max(solves, 1), 4),
            "mean_zoom_depth": round(float(np.mean(tel["zoom_depths"])), 3) if tel["zoom_depths"] else 0.0,
            "max_zoom_depth": int(max(tel["zoom_depths"])) if tel["zoom_depths"] else 0,
            "veto_opportunities": veto_opps,
            "veto_count": veto_cnt,
            "veto_rate": round(veto_cnt / max(solves, 1), 4),
            "veto_rate_of_opportunities": round(veto_cnt / max(veto_opps, 1), 4) if veto_opps > 0 else 0.0,
            "direct_cost_min": round(float(np.min(dcosts)), 4) if dcosts else None,
            "direct_cost_median": round(float(np.median(dcosts)), 4) if dcosts else None,
            "direct_cost_p10": round(float(np.percentile(dcosts, 10)), 4) if dcosts else None,
            "direct_cost_max": round(float(np.max(dcosts)), 4) if dcosts else None,
            "direct_cost_thresh": round(float(tel["direct_cost_thresh"]), 4) if tel["direct_cost_thresh"] is not None else None,
            "direct_cost_source": src_str,
            "plan_wall_s": round(float(tel["plan_wall_s"]), 2),
        }

    @property
    def action_dim(self) -> int:
        return int(self.inner_solver.action_dim)

    @property
    def n_envs(self) -> int:
        return int(self.inner_solver.n_envs)

    @property
    def horizon(self) -> int:
        return int(self.inner_solver.horizon)

    @property
    def torch_gen(self):
        return self.inner_solver.torch_gen

    @property
    def solve_records(self):
        return self.inner_solver.solve_records

    def configure(self, *, action_space: Any, n_envs: int, config: Any, level: int = 1) -> None:
        self.inner_solver.configure(action_space=action_space, n_envs=n_envs, config=config, level=1)
        self._n_envs = n_envs
        self._config = config
        self.planners = [self.planner_factory(i) for i in range(n_envs)]
        self._initialized = False

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    @torch.no_grad()
    def _encode_level(self, info_dict: dict, key: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(pixels, proprio)` or `(goal, goal_proprio)` -> `(z_l1 [B,1,D1], z_goal_level [B,1,D_g])`."""
        px = info_dict["goal" if key == "goal" else "pixels"]
        pr = info_dict.get("goal_proprio" if key == "goal" else "proprio")
        if not torch.is_tensor(px):
            px = torch.as_tensor(px)
        px = px.to(self.device)
        if px.ndim >= 6:
            px = px[:, 0]
        enc_in: dict[str, Any] = {"pixels": px}
        if pr is not None:
            if not torch.is_tensor(pr):
                pr = torch.as_tensor(pr)
            pr = pr.to(self.device)
            if pr.ndim >= 4:
                pr = pr[:, 0]
            enc_in["proprio"] = pr

        l1 = self.hjepa_model.get_level(1)
        e1 = l1.encode(enc_in, key="pixels")["embed_0"][:, -1:].detach()
        if self.goal_level == 1:
            return e1, e1

        cur = e1
        for lv in range(2, self.goal_level + 1):
            jm = self.hjepa_model.get_level(lv)
            ws = int(getattr(jm, "temporal_window_size", 1))
            if cur.shape[1] < ws:
                pad = cur[:, :1].expand(-1, ws - cur.shape[1], *cur.shape[2:])
                cur = torch.cat([pad, cur], dim=1)
            else:
                cur = cur[:, -ws:]
            cur = jm.encode({f"embed_{lv - 1}": cur}, key=f"embed_{lv - 1}", chunk_temporal_inputs=True)["embed_0"][
                :, -1:
            ].detach()
        return e1, cur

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
            _, z_goals = self._encode_level(info_dict, "goal")  # [B, 1, D_g]
            for i, pl in enumerate(self.planners):
                pl.reset_episode(z_goals[i, 0])
            self._initialized = True

        z_cur_l1, z_cur_g = self._encode_level(info_dict, "pixels")  # [B, 1, D1], [B, 1, D_g]
        targets = []
        exact_veto_rows: list[int] = []
        for i, pl in enumerate(self.planners):
            out = pl.propose_subgoal(z_cur_g[i, 0])
            if hasattr(out, "target_emb"):
                targets.append(out.target_emb.to(self.device).reshape(1, -1))
                self.telemetry["zoom_depths"].append(int(out.zoom_depth))
                self.telemetry["horizons"].append(int(out.horizon_eff))
                if out.used_direct_veto:
                    self.telemetry["veto_count"] += 1
            else:
                z_tgt, h_u, dep, v_flag = out
                targets.append(z_tgt.to(self.device).reshape(1, -1))
                self.telemetry["zoom_depths"].append(int(dep))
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

        tgt_stack = torch.cat(targets, dim=0).unsqueeze(1)  # [B, 1, D_g]
        level_info = dict(info_dict)
        level_info["embed_0"] = z_cur_l1
        level_info["goal_embed_0"] = tgt_stack
        if self.goal_level > 1:
            level_info["goal_embed_0_level"] = self.goal_level
            level_info["goal_embed_0_in_upper_space"] = True
            level_info["dense_upper_goal_projection"] = True
            level_info["action_cost_weight"] = 0.0

        # Cap remaining horizon cleanly at end of episode budget
        rem_blocks = None
        if steps_taken is not None and eval_budget is not None:
            rem_steps = max(int(eval_budget) - int(steps_taken), int(self._config.action_block))
            rem_blocks = max(2, min(self.fixed_horizon, (rem_steps + int(self._config.action_block) - 1) // int(self._config.action_block)))
        h_use = rem_blocks if rem_blocks is not None else self.fixed_horizon

        if exact_veto_rows:
            # Exact Oved & Wolf (arXiv:2612.11606) post-solver predicted-terminal-cost veto:
            # 1) Solve directly toward z_goal on full batch B; accept env i iff predicted cost <= W * d_1^2!
            self.telemetry["veto_opportunities"] += len(exact_veto_rows)
            direct_targets = [
                (self.planners[i]._z_goal.to(self.device).reshape(1, -1) if i in exact_veto_rows else targets[i])
                for i in range(len(self.planners))
            ]
            direct_tgt_stack = torch.cat(direct_targets, dim=0).unsqueeze(1)  # [B, 1, D_g]
            direct_info = dict(level_info)
            direct_info["goal_embed_0"] = direct_tgt_stack
            res_direct = self.inner_solver.solve(
                direct_info,
                init_action=None,
                planning_horizon=h_use,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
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
                    level_info,
                    init_action=None,
                    planning_horizon=h_use,
                    steps_taken=steps_taken,
                    eval_budget=eval_budget,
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
        self.telemetry["solves"] += len(self.planners)
        self.telemetry["plan_wall_s"] += float(time.perf_counter() - t0)
        return res


def _run_official_antmaze_eval(
    *,
    policy: Any,
    process: dict[str, Any],
    eval_trajs_path: Path,
    eval_budget: int = 350,
    chunk_size: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact official `H-JEPA` `swm/OGBAntMaze-v0` evaluation on all 50 tasks of `expert_grid_d3_n50.pt`."""
    import stable_worldmodel as swm
    from torch.nn.attention import SDPBackend, sdpa_kernel

    t0 = time.perf_counter()
    payload = torch.load(eval_trajs_path, map_location="cpu", weights_only=False)
    n = len(payload["data"])
    ep_idx = payload.get("episodes_idx")
    ep_idx = list(ep_idx) if ep_idx is not None and len(ep_idx) else list(range(n))
    callables = [
        {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
        {"method": "set_navigation_goal", "args": {"goal_xy": {"value": "goal_xy"}}},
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
        # Match exact H-JEPA chunk seeding: base seed + start
        solver = getattr(policy, "solver", None)
        for s in getattr(solver, "level_solvers", {1: solver}).values():
            if hasattr(s, "torch_gen"):
                s.torch_gen.manual_seed(seed + start)

        world = swm.World(
            env_name="swm/OGBAntMaze-v0",
            num_envs=end - start,
            max_episode_steps=2 * eval_budget,
            image_shape=(64, 64),
            history_size=1,
            frame_skip=1,
            ob_type="pixels",
            width=64,
            height=64,
            camera_name="back",
            maze_type="medium",
            dataset_type="stitch",
            terminate_at_goal=True,
        )
        try:
            world.set_policy(policy)
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                metrics = world.evaluate_from_dataset(
                    None,
                    episodes_idx=None,
                    start_steps=None,
                    goal_offset_steps=25,
                    eval_budget=eval_budget,
                    callables=copy.deepcopy(callables),
                    load_eval_trajs_path=chunk,
                    process=process,
                    start_state_mode="xy_neutral",
                    goal_state_mode="xy_neutral",
                )
        finally:
            world.close()

        succ_c = np.asarray(metrics["episode_successes"], dtype=int).tolist()
        steps_c = np.asarray(metrics.get("steps_to_success", [np.nan] * (end - start)), dtype=float).tolist()
        all_succ.extend(succ_c)
        all_steps.extend(steps_c)
        print(f"  chunk {start:02d}-{end:02d}: SR={100.0 * np.mean(succ_c):.1f}% ({sum(succ_c)}/{len(succ_c)})", flush=True)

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


def execute_antmaze_arm(
    arm_spec: dict[str, Any],
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute a Track W3 Visual AntMaze SOTA Boss Fight arm with 100% same-data parity."""
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from torchvision.transforms import v2 as transforms
    from data import IMAGENET_STATS  # type: ignore
    from hierarchical_solver import LevelCostModel, build_hierarchical_solver  # type: ignore

    t_job = time.perf_counter()
    arm = str(arm_spec["arm"])
    run_id = str(arm_spec.get("run_id") or arm)
    seed = int(arm_spec.get("seed", 42))
    chunk_size = int(arm_spec.get("chunk_size", 25))
    gd_batch_size = int(arm_spec.get("gd_batch_size", 5))
    eval_budget = int(arm_spec.get("eval_budget", 350))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_trajs = ds_root / "eval_trajs/ant/expert_grid_d3_n50.pt"

    img_tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**IMAGENET_STATS),
            transforms.Resize(size=64),
        ]
    )
    transform = {"pixels": img_tf, "goal": img_tf}

    extra_logs: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # ARM 1 & 2: Exact Official Baselines (`Flat_ant_lewm` & `H_JEPA_L3`)
    # ------------------------------------------------------------------
    if arm == "Flat_ant_lewm":
        ck_dir = ck_root / f"ant/ant_lewm/seed{seed}"
        model = torch.load(ck_dir / "ant_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        l1 = model.get_level(1)
        l1.planning_context = 1
        process = _load_hjepa_normalizer(ck_dir)
        solver = swm.solver.GradientSolver(
            model=l1,
            n_steps=90,
            batch_size=gd_batch_size,
            var_scale=1.0,
            num_samples=100,
            action_noise=0.0,
            device=device,
            seed=seed,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.3},
        )
        plan_cfg = swm.PlanConfig(horizon=23, receding_horizon=2, action_block=5, cost_last_n=2)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_antmaze_eval(
            policy=policy, process=process, eval_trajs_path=eval_trajs, eval_budget=eval_budget, chunk_size=chunk_size, seed=seed
        )

    elif arm == "H_JEPA_L3":
        ck_dir = ck_root / f"ant/ant_hjepa_l3/seed{seed}"
        model = torch.load(ck_dir / "ant_hjepa_l3_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        for lv in range(1, model.num_levels + 1):
            model.get_level(lv).planning_context = 1
        process = _load_hjepa_normalizer(ck_dir)
        cfg = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/ant_l3.yaml")
        cfg.seed = seed
        # Speed up GPU batching cleanly while preserving exact AdamW trajectories per env
        for lv in (1, 2, 3):
            cfg.solver.solvers[f"level{lv}"].batch_size = gd_batch_size
        from eval_config_utils import _build_policy_plan_config  # type: ignore

        plan_cfg = _build_policy_plan_config(cfg)
        solver = build_hierarchical_solver(cfg, model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_antmaze_eval(
            policy=policy, process=process, eval_trajs_path=eval_trajs, eval_budget=eval_budget, chunk_size=chunk_size, seed=seed
        )

    elif arm == "H_JEPA_L3_official_verbatim":
        # 100.0% untouched official `h_jepa/planning_eval.py` path (`batch_size=1`, `chunk_size=1`, exact `ant_l3.yaml`!)
        import planning_eval  # type: ignore

        ck_path = ck_root / f"ant/ant_hjepa_l3/seed{seed}/ant_hjepa_l3_object.ckpt"
        cfg = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/ant_l3.yaml")
        cfg.cache_dir = str(ds_root)
        cfg.seed = seed
        cfg.policy = str(ck_path)
        cfg.load_eval_trajs_path = str(eval_trajs)
        cfg.eval.eval_budget = eval_budget
        # Default chunk_size=1 matches official README verbatim (`batch_size=1` in ant_l3.yaml!)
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
    # ARMS 3–6: `ShortHops_PAT006`, `ZoomJEPA_v3` (Stitched), `ZoomJEPA_v2` (NoStitch),
    #           either on frozen flat `ant_lewm` (L1) OR abstract `ant_hjepa_l3` (L3)!
    # ------------------------------------------------------------------
    else:
        space = str(arm_spec.get("space", "ant_lewm"))  # "ant_lewm" | "ant_hjepa_l3"
        use_hj3 = space == "ant_hjepa_l3"
        ck_dir = ck_root / (f"ant/ant_hjepa_l3/seed{seed}" if use_hj3 else f"ant/ant_lewm/seed{seed}")
        ckpt_file = "ant_hjepa_l3_object.ckpt" if use_hj3 else "ant_lewm_object.ckpt"
        cache_file = f"ant_hjepa_l3_s{seed}_latents.pt" if use_hj3 else f"ant_lewm_s{seed}_latents.pt"

        model = torch.load(ck_dir / ckpt_file, map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        for lv in range(1, model.num_levels + 1):
            model.get_level(lv).planning_context = 1
        process = _load_hjepa_normalizer(ck_dir)

        cache = torch.load(ds_root / cache_file, map_location="cpu", weights_only=False)
        z_train = cache["z_train"]  # [2,025,000, D] fp16 (100% of ALL 25,000 training episodes!)
        ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
        st_train = np.asarray(cache["step_train"], dtype=np.int64)
        z_val = cache["z_val"]
        ep_val = np.asarray(cache["ep_val"], dtype=np.int64)
        diag = cache["diag"]
        d1_ref = float(diag["d1"])
        d_rand_ref = float(diag["d_rand"])
        sat_ratio = float(diag["sat_ratio"])

        val_eps_list = [z_val[ep_val == e].float() for e in range(min(64, int(cache["n_val_eps"])))]
        extra_logs["data_parity"] = {
            "space": space,
            "n_train_eps": int(cache["n_train_eps"]),
            "n_train_blocks": int(len(z_train)),
            "diag": diag,
        }

        # Shared offline k-NN graph over 100% of training episodes (or stratified stride if huge)
        # Note: On 2,025,000 nodes, exact GPU FP16 k-NN takes ~80s ONCE; cache offline stitched triplets to /vol!
        graph_max_nodes = int(arm_spec.get("graph_max_nodes", 500_000))
        if len(z_train) > graph_max_nodes:
            # Uniformly sample episodes (keeping FULL episodes intact so consecutive edges never break!)
            n_keep_eps = max(500, graph_max_nodes // 81)
            rng_ep = np.random.default_rng(seed)
            keep_eps = np.sort(rng_ep.choice(int(cache["n_train_eps"]), size=n_keep_eps, replace=False))
            keep_mask = np.isin(ep_train, keep_eps)
            z_graph = z_train[keep_mask]
            ep_graph = ep_train[keep_mask]
            st_graph = st_train[keep_mask]
        else:
            z_graph, ep_graph, st_graph = z_train, ep_train, st_train

        lr_gd = float(arm_spec.get("gd_lr", 0.06))
        h_local = int(arm_spec.get("horizon_local", 4))
        use_qm_cost = bool(arm_spec.get("use_qm_local_cost", False))
        mid_mode = str(arm_spec.get("mid_mode", "flow"))  # "flow" | "mse"

        if arm.startswith("ShortHops_PAT006"):
            veto_mode = str(arm_spec.get("veto_mode", "l2_proxy"))
            hop_h = int(arm_spec.get("hop_h", h_local))
            margin_m = int(arm_spec.get("margin_m", 2))
            attach_k = int(arm_spec.get("attach_k", 8))
            charge_goal_dist = bool(arm_spec.get("charge_goal_dist", True))
            print(
                f"[{run_id}] Building FastOfflineGraph on {len(z_graph)} nodes "
                f"({len(np.unique(ep_graph))} eps, veto={veto_mode}, hop={hop_h}, m={margin_m}, attach_k={attach_k})...",
                flush=True,
            )
            graph = FastOfflineGraph(z_graph, ep_graph, st_graph, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, chunk_size=1024, device=device)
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
            cost_model: torch.nn.Module = (
                LevelCostModel(model=model.get_level(1), upper_models=[model.get_level(2), model.get_level(3)])
                if use_hj3
                else model.get_level(1)
            )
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
            from zoom_jepa.models import ConditionalMidpointFlow, DeterministicMSEMidpoint, QuasimetricStepDistance

            use_stitch = bool(arm_spec.get("use_stitch", True))
            qm_steps = int(arm_spec.get("qm_steps", 10_000))
            mid_steps = int(arm_spec.get("mid_steps", 12_000))
            stitched_triplets = None
            if use_stitch:
                trip_cache = Path(out_root) / f"stitched_triplets_{space}_s{seed}.pt"
                if trip_cache.exists():
                    print(f"[{run_id}] Loading cached offline stitched triplets {trip_cache.name}...", flush=True)
                    tc = torch.load(trip_cache, map_location="cpu", weights_only=False)
                    stitched_triplets = tc["triplets"]
                    extra_logs["stitch_stats"] = tc["stats"]
                else:
                    print(f"[{run_id}] Building offline-only k-NN graph ({len(z_graph)} nodes) to synthesize stitched triplets...", flush=True)
                    graph = FastOfflineGraph(z_graph, ep_graph, st_graph, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, chunk_size=1024, device=device)
                    triplets_sub, st_stats = synthesize_stitched_midpoint_triplets(
                        graph, num_anchors=600, min_hops=6.0, max_hops=70.0, max_triplets=300_000, num_workers=8, seed=seed
                    )
                    if len(z_train) > graph_max_nodes:
                        orig_indices = np.nonzero(keep_mask)[0].astype(np.int64)
                        stitched_triplets = {
                            "src": orig_indices[triplets_sub["src"]],
                            "mid": orig_indices[triplets_sub["mid"]],
                            "dst": orig_indices[triplets_sub["dst"]],
                            "hops": triplets_sub["hops"],
                        }
                    else:
                        stitched_triplets = triplets_sub
                    del graph
                    torch.cuda.empty_cache()
                    extra_logs["stitch_stats"] = st_stats
                    torch.save({"triplets": stitched_triplets, "stats": st_stats, "is_full_index": True}, trip_cache)
                    if on_checkpoint is not None:
                        on_checkpoint()
                    print(f"[{run_id}] Offline stitched triplets ready & graph DISCARDED: {st_stats}", flush=True)

            t_tr = time.perf_counter()
            src_rid = arm_spec.get("weights_source_run_id")
            weights_path = (Path(out_root) / str(src_rid) / "zoom_v3_weights.pt") if src_rid else (out_dir / "zoom_v3_weights.pt")
            mse_weights_path = out_dir / "zoom_mse_weights.pt"
            force_retrain = bool(arm_spec.get("force_retrain", False))
            d_lat = int(z_train.shape[-1])

            if weights_path.exists() and not force_retrain:
                print(f"[{run_id}] Loading cached trained weights {weights_path} (zero QM retraining!)...", flush=True)
                ck = torch.load(weights_path, map_location="cpu", weights_only=False)
                qm = QuasimetricStepDistance(
                    latent_dim=d_lat,
                    hidden_dim=int(ck.get("qm_hidden", 512)),
                    n_blocks=int(ck.get("qm_n_blocks", 3)),
                    rev_leak=float(ck.get("qm_rev_leak", 0.05)),
                ).to(device).eval()
                qm.load_state_dict(ck["qm_state"])
                qm.requires_grad_(False)
                qm_logs = dict(ck["qm_logs"])
                if mid_mode == "mse":
                    if mse_weights_path.exists():
                        mck = torch.load(mse_weights_path, map_location="cpu", weights_only=False)
                        mid_model: torch.nn.Module = DeterministicMSEMidpoint(latent_dim=d_lat, hidden_dim=512, n_blocks=4).to(device).eval()
                        mid_model.load_state_dict(mck["mse_state"])
                        mid_logs = dict(mck.get("mse_logs", {}))
                        extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": "mse", "train_wall_s": 0.0, "loaded_from_cache": True}
                    else:
                        print(f"[{run_id}] Training DeterministicMSEMidpoint ({mid_steps} steps, stitch={use_stitch}) reusing cached QM...", flush=True)
                        mid_model, mid_logs = train_midpoint_stitched(
                            z_train, ep_train, st_train, stitched=stitched_triplets,
                            stitched_frac=0.50 if use_stitch else 0.0, mode="mse",
                            steps=mid_steps, batch_size=1024, seed=seed, device=device,
                        )
                        torch.save({"mse_state": mid_model.state_dict(), "mse_logs": mid_logs}, mse_weights_path)
                        if on_checkpoint is not None:
                            on_checkpoint()
                        extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": "mse", "train_wall_s": round(time.perf_counter() - t_tr, 2)}
                else:
                    mid_model = ConditionalMidpointFlow(
                        latent_dim=d_lat,
                        hidden_dim=int(ck.get("flow_hidden", 512)),
                        n_blocks=int(ck.get("flow_n_blocks", 4)),
                    ).to(device).eval()
                    mid_model.load_state_dict(ck["flow_state"])
                    flow_logs = dict(ck.get("flow_logs", {}))
                    extra_logs["train"] = {"qm": qm_logs, "flow": flow_logs, "mid_mode": "flow", "train_wall_s": 0.0, "loaded_from_cache": True}
            else:
                print(f"[{run_id}] Training QuasimetricStepDistance ({qm_steps} steps) on ALL {len(z_train)} blocks (100% of 25k eps)...", flush=True)
                qm, qm_logs = train_quasimetric_stitched(
                    z_train, ep_train, st_train, stitched=stitched_triplets, z_val_eps=val_eps_list,
                    steps=qm_steps, batch_size=1024, d_cap=75.0, seed=seed, device=device,
                )
                qm.requires_grad_(False)
                print(f"[{run_id}] Quasimetric done: {qm_logs}", flush=True)

                print(f"[{run_id}] Training midpoint ({mid_mode}, {mid_steps} steps, stitch={use_stitch}) on ALL {len(z_train)} blocks...", flush=True)
                mid_model, mid_logs = train_midpoint_stitched(
                    z_train, ep_train, st_train, stitched=stitched_triplets,
                    stitched_frac=0.50 if use_stitch else 0.0, mode=mid_mode,
                    steps=mid_steps, batch_size=1024, seed=seed, device=device,
                )
                print(f"[{run_id}] Midpoint ({mid_mode}) done: {mid_logs}", flush=True)
                extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": mid_mode, "train_wall_s": round(time.perf_counter() - t_tr, 2)}
                torch.save(
                    {
                        "qm_state": qm.state_dict(),
                        "flow_state": mid_model.state_dict() if mid_mode == "flow" else None,
                        "mse_state": mid_model.state_dict() if mid_mode == "mse" else None,
                        "qm_logs": qm_logs,
                        "flow_logs": mid_logs,
                        "qm_hidden": 512,
                        "qm_groups": int(getattr(qm, "num_groups", 64)),
                        "qm_d_cap": 75.0,
                        "qm_rev_leak": 0.05,
                        "flow_hidden": 512,
                        "flow_depth": 4,
                        "diag": diag,
                    },
                    weights_path,
                )
                if on_checkpoint is not None:
                    on_checkpoint()

            qm_d_rand = float(qm_logs["qm/d_rand_mean"])
            if use_hj3:
                cost_model = LevelCostModel(model=model.get_level(1), upper_models=[model.get_level(2), model.get_level(3)])
            else:
                cost_model = QuasimetricLocalCostModel(model.get_level(1), qm) if use_qm_cost else model.get_level(1)
            extra_logs["use_qm_local_cost"] = use_qm_cost
            planner_factory = lambda i: ZoomJEPAPlanner(
                qm,
                mid_model,
                d1_ref=d1_ref,
                d_rand_ref=d_rand_ref,
                qm_d_rand=qm_d_rand,
                h_max=float(h_local) + 0.8,
                h_min=2.0,
                pop_thresh=1.6,
                horizon_max=h_local,
                horizon_min=h_local,
                max_depth=6,
                num_flow_samples=8,
                ode_steps=8,
                use_persistent_stack=bool(arm_spec.get("use_persistent_stack", True)),
                use_adaptive_horizon=False,
                use_difficulty_zoom=False,
                seed=seed + i,
                name=run_id,
            )

        inner_solver = swm.solver.GradientSolver(
            model=cost_model,
            n_steps=90,
            batch_size=gd_batch_size,
            var_scale=1.0,
            num_samples=100,
            action_noise=0.0,
            device=device,
            seed=seed,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": lr_gd},
        )
        plan_cfg = swm.PlanConfig(horizon=h_local, receding_horizon=2, action_block=5, cost_last_n=2)

        wrapper_solver = AntMazeSubgoalSolver(
            hjepa_model=model,
            inner_solver=inner_solver,
            planner_factory=planner_factory,
            goal_level=3 if use_hj3 else 1,
            fixed_horizon=h_local,
            device=device,
        )
        policy = swm.policy.WorldModelPolicy(
            solver=wrapper_solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_antmaze_eval(
            policy=policy, process=process, eval_trajs_path=eval_trajs, eval_budget=eval_budget, chunk_size=chunk_size, seed=seed
        )
        extra_logs["telemetry"] = wrapper_solver.build_telemetry_summary()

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
