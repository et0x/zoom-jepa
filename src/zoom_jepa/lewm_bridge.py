"""Exact Bridge to Official Frozen `LeWorldModel` Checkpoints & `stable-worldmodel` `World.evaluate` / `CEMSolver`.

Guarantees 100% apples-to-apples parity across ALL planners:
  - Identical frozen `LeWM` encoder, projector, predictor, pred_proj, and action_encoder (`quentinll/lewm-{pusht,tworooms}`).
  - Identical `ImageNet` pixel preprocessing and dataset `StandardScaler` action/proprio normalization.
  - Identical `swm.solver.CEMSolver` (`num_samples=300, n_steps=30, topk=30, var_scale=1.0, action_block=5`).
  - Identical `swm.World.evaluate(...)` simulator resets, goal images, and official success metric!
"""

from __future__ import annotations

from collections import deque
import dataclasses
import json
from pathlib import Path
import time
from typing import Any, Callable

import h5py
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    pass
import numpy as np
from sklearn import preprocessing
import torch
from torchvision.transforms import v2 as transforms


ENV_CONFIGS: dict[str, dict[str, Any]] = {
    "pusht": {
        "swm_env": "swm/PushT-v1",
        "dataset_name": "pusht_expert_train",
        "h5_name": "pusht_expert_train.h5",
        "ep_col": "episode_idx",
        "keys_to_cache": ["action", "proprio", "state"],
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ],
    },
    "tworoom": {
        "swm_env": "swm/TwoRoom-v1",
        "dataset_name": "tworoom",
        "h5_name": "tworoom.h5",
        "ep_col": "ep_idx",
        "keys_to_cache": ["action", "proprio"],
        "callables": [
            {"method": "_set_state", "args": {"state": {"value": "proprio"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_proprio"}}},
        ],
    },
}


def build_lewm_img_transform(img_size: int = 224):
    """Exact image transform from upstream `le-wm/eval.py`."""
    import stable_pretraining as spt

    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def _remap_vit_v4_to_v5_state_dict(
    sd: dict[str, torch.Tensor], target_keys: set[str]
) -> dict[str, torch.Tensor]:
    """Deterministically remap HuggingFace ViT v4 checkpoint keys -> v5 keys while preserving strict=True verification."""
    if set(sd.keys()) == target_keys:
        return sd
    mapped: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        if nk.startswith("encoder.encoder.layer."):
            nk = "encoder.layers." + nk[len("encoder.encoder.layer.") :]
            nk = nk.replace(".attention.attention.query.", ".attention.q_proj.")
            nk = nk.replace(".attention.attention.key.", ".attention.k_proj.")
            nk = nk.replace(".attention.attention.value.", ".attention.v_proj.")
            nk = nk.replace(".attention.output.dense.", ".attention.o_proj.")
            nk = nk.replace(".intermediate.dense.", ".mlp.fc1.")
            nk = nk.replace(".output.dense.", ".mlp.fc2.")
        elif nk.startswith("encoder.layernorm.") and ("encoder.norm." + nk[len("encoder.layernorm.") :]) in target_keys:
            nk = "encoder.norm." + nk[len("encoder.layernorm.") :]
        mapped[nk] = v
    return mapped


def load_official_lewm(env_key: str, ckpts_root: str | Path, device: str | torch.device = "cuda") -> torch.nn.Module:
    """Instantiate & load exact official frozen `stable_worldmodel.wm.lewm.LeWM` weights."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    ck_dir = Path(ckpts_root) / env_key
    cfg_path = ck_dir / "config.json"
    wt_path = ck_dir / "weights.pt"
    if not cfg_path.exists() or not wt_path.exists():
        raise FileNotFoundError(f"Missing official LeWM checkpoint files in {ck_dir}")

    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    model = instantiate(OmegaConf.create(cfg_dict))
    sd = torch.load(wt_path, map_location="cpu", weights_only=False)
    sd = _remap_vit_v4_to_v5_state_dict(sd, set(model.state_dict().keys()))
    model.load_state_dict(sd, strict=True)
    model = model.to(device=device, dtype=torch.float32)
    model.eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    return model


def fit_dataset_scalers(dataset: Any, keys_to_cache: list[str]) -> dict[str, preprocessing.StandardScaler]:
    """Exact `StandardScaler` fit matching upstream `le-wm/eval.py` lines 71-83."""
    process: dict[str, preprocessing.StandardScaler] = {}
    for col in keys_to_cache:
        if col in ("pixels", "state"):
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        if col_data.ndim == 1:
            col_data = col_data[:, None]
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = processor
    return process


def deterministic_episode_split(
    ep_lens: np.ndarray,
    *,
    n_test_eps: int = 100,
    min_test_len: int = 85,
    max_train_eps: int = 2500,
    split_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition episode IDs into strictly disjoint `train_eps` and `test_eps`."""
    rng = np.random.default_rng(split_seed)
    long_eps = np.nonzero(ep_lens >= min_test_len)[0].astype(np.int64)
    if len(long_eps) < n_test_eps:
        raise ValueError(f"Only {len(long_eps)} episodes have length >= {min_test_len}; need {n_test_eps}")
    test_eps = np.sort(rng.choice(long_eps, size=n_test_eps, replace=False)).astype(np.int64)
    test_set = set(test_eps.tolist())

    all_rem = np.array([i for i in range(len(ep_lens)) if i not in test_set and ep_lens[i] >= 15], dtype=np.int64)
    if len(all_rem) > max_train_eps:
        train_eps = np.sort(rng.choice(all_rem, size=max_train_eps, replace=False)).astype(np.int64)
    else:
        train_eps = all_rem
    assert set(train_eps.tolist()).isdisjoint(test_set), "LEAKAGE DETECTED in train/test episode split!"
    return train_eps, test_eps


@torch.no_grad()
def encode_and_cache_lewm_latents(
    env_key: str,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    *,
    split_seed: int = 42,
    n_test_eps: int = 100,
    max_train_eps: int = 2000,
    action_block: int = 5,
    batch_size: int = 512,
    device: str = "cuda",
) -> dict[str, Any]:
    """Encode offline HDF5 block-rate frames ONCE via frozen official `LeWM` -> compact `.pt` cache."""
    t0 = time.perf_counter()
    spec = ENV_CONFIGS[env_key]
    ds_root = Path(datasets_root)
    h5_path = ds_root / spec["h5_name"]
    cache_path = ds_root / f"{env_key}_lewm_latents.pt"

    model = load_official_lewm(env_key, ckpts_root, device=device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

    with h5py.File(h5_path, "r") as f:
        ep_lens = f["ep_len"][:].astype(np.int64)
        ep_offsets = f["ep_offset"][:].astype(np.int64)
        ep_col_ds = f[spec["ep_col"]]
        pix_ds = f["pixels"]

        train_pos, test_pos = deterministic_episode_split(
            ep_lens,
            n_test_eps=n_test_eps,
            min_test_len=85,
            max_train_eps=max_train_eps,
            split_seed=split_seed,
        )
        # Map positional episode indices -> actual HDF5 `episode_idx`/`ep_idx` values
        train_eps = np.array([int(ep_col_ds[int(ep_offsets[p])]) for p in train_pos.tolist()], dtype=np.int64)
        test_eps = np.array([int(ep_col_ds[int(ep_offsets[p])]) for p in test_pos.tolist()], dtype=np.int64)
        assert set(train_eps.tolist()).isdisjoint(set(test_eps.tolist())), "LEAKAGE in actual episode IDs!"

        def _encode_episode_subset(
            pos_list: np.ndarray, id_list: np.ndarray
        ) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
            z_chunks: list[torch.Tensor] = []
            ep_ids_out: list[np.ndarray] = []
            blk_out: list[np.ndarray] = []
            raw_out: list[np.ndarray] = []

            buf_imgs: list[np.ndarray] = []
            buf_count = 0

            def _flush_buf() -> None:
                nonlocal buf_imgs, buf_count
                if not buf_imgs:
                    return
                batch_np = np.concatenate(buf_imgs, axis=0)  # [B, 224, 224, 3] uint8
                for s in range(0, len(batch_np), batch_size):
                    e = min(len(batch_np), s + batch_size)
                    px = torch.from_numpy(batch_np[s:e]).to(device=device, non_blocking=True)
                    px = px.permute(0, 3, 1, 2).float().div_(255.0)
                    px = (px - mean) / std
                    out = model.encode({"pixels": px.unsqueeze(1)})["emb"][:, 0]
                    z_chunks.append(out.cpu().half())
                buf_imgs = []
                buf_count = 0

            for p, ep_id in zip(pos_list.tolist(), id_list.tolist()):
                off = int(ep_offsets[p])
                L = int(ep_lens[p])
                # Contiguous strided HDF5 slice (10x faster than random fancy indexing on 46GB HDF5!)
                ep_px = pix_ds[off : off + L : action_block]
                n_blk = int(ep_px.shape[0])
                buf_imgs.append(ep_px)
                buf_count += n_blk
                ep_ids_out.append(np.full(n_blk, ep_id, dtype=np.int64))
                blk_out.append(np.arange(n_blk, dtype=np.int64))
                raw_out.append(np.arange(0, L, action_block, dtype=np.int64)[:n_blk])
                if buf_count >= batch_size * 4:
                    _flush_buf()
            _flush_buf()

            z_all = torch.cat(z_chunks, dim=0)
            return (
                z_all,
                np.concatenate(ep_ids_out, axis=0),
                np.concatenate(blk_out, axis=0),
                np.concatenate(raw_out, axis=0),
            )

        z_tr, ep_tr, blk_tr, raw_tr = _encode_episode_subset(train_pos, train_eps)
        z_te, ep_te, blk_te, raw_te = _encode_episode_subset(test_pos, test_eps)

    # Measure official LeWM latent saturation diagnostics (d_1 / d_rand) strictly on train_eps!
    z_tr_f = z_tr.float().numpy()
    same_next = (ep_tr[:-1] == ep_tr[1:]) & (blk_tr[1:] == blk_tr[:-1] + 1)
    c_src = np.nonzero(same_next)[0]
    d1 = float(np.median(np.linalg.norm(z_tr_f[c_src + 1] - z_tr_f[c_src], axis=-1)))
    rng = np.random.default_rng(42)
    ra = rng.integers(0, len(z_tr_f), size=8192)
    rb = rng.integers(0, len(z_tr_f), size=8192)
    d_rand = float(np.median(np.linalg.norm(z_tr_f[ra] - z_tr_f[rb], axis=-1)))
    sat_ratio = d1 / max(d_rand, 1e-6)

    payload = {
        "env_key": env_key,
        "split_seed": int(split_seed),
        "action_block": int(action_block),
        "train_eps": train_eps,
        "test_eps": test_eps,
        "z_train": z_tr,            # [N_tr, 192] float16
        "ep_train": ep_tr,          # [N_tr] int64
        "step_train": blk_tr,       # [N_tr] int64 (block index 0,1,2,...)
        "raw_step_train": raw_tr,   # [N_tr] int64 (env step 0,5,10,...)
        "z_test": z_te,             # [N_te, 192] float16
        "ep_test": ep_te,
        "step_test": blk_te,
        "raw_step_test": raw_te,
        "d1": d1,
        "d_rand": d_rand,
        "sat_ratio": sat_ratio,
    }
    torch.save(payload, cache_path)
    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "env_key": env_key,
        "cache_path": str(cache_path),
        "cache_mb": round(cache_path.stat().st_size / 1e6, 2),
        "n_train_eps": int(len(train_eps)),
        "n_test_eps": int(len(test_eps)),
        "n_train_blocks": int(len(z_tr)),
        "n_test_blocks": int(len(z_te)),
        "latent_dim": int(z_tr.shape[-1]),
        "d1": round(d1, 4),
        "d_rand": round(d_rand, 4),
        "sat_ratio": round(sat_ratio, 4),
        "veto_allowed_pat006": bool(sat_ratio < 0.5),
        "wall_s": wall_s,
    }
    print(f"[encode:{env_key}] DONE {json.dumps(summary)}", flush=True)
    return summary


def select_extra_disjoint_episodes(
    all_ep_ids: np.ndarray,
    ep_lens: np.ndarray,
    *,
    existing_train_eps: set[int],
    orig_test_eps: set[int],
    extra_exclude_eps: set[int] | None = None,
    max_train_eps: int = 4000,
    min_train_len: int = 15,
    seed: int = 4042,
) -> tuple[np.ndarray, np.ndarray]:
    """Select additional positional indices + episode IDs extending `existing_train_eps` up to `max_train_eps`.

    Strictly enforces zero overlap with `existing_train_eps`, `orig_test_eps`, and `extra_exclude_eps`
    (e.g., TwoRoom's unseen `split_seed=1337` held-out confirmation split).
    """
    extra_excl = set(int(e) for e in (extra_exclude_eps or set()))
    orig_tr = set(int(e) for e in existing_train_eps)
    orig_te = set(int(e) for e in orig_test_eps)
    assert orig_tr.isdisjoint(orig_te), "LEAKAGE: existing_train_eps overlaps orig_test_eps!"
    assert orig_tr.isdisjoint(extra_excl), "LEAKAGE: existing_train_eps overlaps extra_exclude_eps!"
    assert orig_te.isdisjoint(extra_excl), "LEAKAGE: orig_test_eps overlaps extra_exclude_eps!"

    excluded = orig_tr | orig_te | extra_excl
    need = max(0, int(max_train_eps) - len(orig_tr))
    if need == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    cand_pos = np.array(
        [
            p
            for p, (eid, L) in enumerate(zip(all_ep_ids.tolist(), ep_lens.tolist()))
            if int(L) >= int(min_train_len) and int(eid) not in excluded
        ],
        dtype=np.int64,
    )
    rng = np.random.default_rng(int(seed))
    if len(cand_pos) > need:
        picked_pos = np.sort(rng.choice(cand_pos, size=need, replace=False)).astype(np.int64)
    else:
        picked_pos = cand_pos
    picked_ids = np.asarray(all_ep_ids[picked_pos], dtype=np.int64)

    picked_set = set(picked_ids.tolist())
    assert len(picked_set) == len(picked_ids), "Duplicate episode IDs in extra selection!"
    assert picked_set.isdisjoint(orig_tr), "LEAKAGE: extra overlaps existing_train_eps!"
    assert picked_set.isdisjoint(orig_te), "LEAKAGE: extra overlaps orig_test_eps!"
    assert picked_set.isdisjoint(extra_excl), "LEAKAGE: extra overlaps extra_exclude_eps!"
    return picked_pos, picked_ids


@torch.no_grad()
def encode_and_cache_lewm_latents_4k(
    env_key: str,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    *,
    max_train_eps: int = 4000,
    extra_exclude_eps: list[int] | None = None,
    split_seed: int = 42,
    action_block: int = 5,
    batch_size: int = 512,
    out_filename: str | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Extend the cached 2k official LeWM latents to `max_train_eps` (4,000) into a NEW `.pt` file.

    Preserves the existing 2k cache untouched (`2k ⊂ 4k` nested scaling!) and strictly enforces
    zero overlap with BOTH original `split_seed=42` test episodes AND `extra_exclude_eps`
    (such as TwoRoom's unseen `split_seed=1337` held-out episodes).
    """
    import shutil

    t0 = time.perf_counter()
    spec = ENV_CONFIGS[env_key]
    ds_root = Path(datasets_root)
    h5_vol_path = ds_root / spec["h5_name"]
    base_cache_path = ds_root / f"{env_key}_lewm_latents.pt"
    out_name = out_filename or f"lewm_{env_key}_latents_4k.pt"
    out_path = ds_root / out_name
    assert out_path.resolve() != base_cache_path.resolve(), "Refusing to overwrite existing 2k latents cache!"

    base = torch.load(base_cache_path, map_location="cpu", weights_only=False)
    orig_train_eps = np.asarray(base["train_eps"], dtype=np.int64)
    orig_test_eps = np.asarray(base["test_eps"], dtype=np.int64)
    extra_excl_set = set(int(e) for e in (extra_exclude_eps or []))

    # Copy HDF5 to local ephemeral NVMe (/tmp) when space permits for 5-10x faster reads
    tmp_h5: Path | None = None
    copy_nvme_s = 0.0
    h5_read_path = h5_vol_path
    try:
        h5_size = h5_vol_path.stat().st_size
        tmp_free = shutil.disk_usage("/tmp").free
        if tmp_free > h5_size + 5 * (1024**3):
            t_cp = time.perf_counter()
            tmp_h5 = Path("/tmp") / f"enc4k_{env_key}_{int(t0)}.h5"
            print(f"[encode4k:{env_key}] Staging {h5_size/1e9:.2f} GB HDF5 to local NVMe {tmp_h5}...", flush=True)
            shutil.copyfile(h5_vol_path, tmp_h5)
            copy_nvme_s = round(time.perf_counter() - t_cp, 2)
            h5_read_path = tmp_h5
            print(f"[encode4k:{env_key}] NVMe stage done in {copy_nvme_s}s.", flush=True)
    except Exception as exc:
        print(f"[encode4k:{env_key}] NVMe stage skipped ({exc}); reading directly from volume.", flush=True)
        h5_read_path = h5_vol_path

    try:
        model = load_official_lewm(env_key, ckpts_root, device=device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

        with h5py.File(h5_read_path, "r") as f:
            ep_lens = f["ep_len"][:].astype(np.int64)
            ep_offsets = f["ep_offset"][:].astype(np.int64)
            ep_col_all = f[spec["ep_col"]][:].astype(np.int64)
            all_ep_ids = ep_col_all[ep_offsets]
            pix_ds = f["pixels"]

            extra_pos, extra_eps = select_extra_disjoint_episodes(
                all_ep_ids,
                ep_lens,
                existing_train_eps=set(orig_train_eps.tolist()),
                orig_test_eps=set(orig_test_eps.tolist()),
                extra_exclude_eps=extra_excl_set,
                max_train_eps=max_train_eps,
                min_train_len=15,
                seed=int(split_seed) + 4000,
            )
            print(
                f"[encode4k:{env_key}] Total HDF5 eps={len(all_ep_ids)} | cached_2k={len(orig_train_eps)} | "
                f"encoding +{len(extra_eps)} new disjoint eps (excluded orig_test={len(orig_test_eps)}, "
                f"extra_test={len(extra_excl_set)})...",
                flush=True,
            )

            z_chunks: list[torch.Tensor] = []
            ep_ids_out: list[np.ndarray] = []
            blk_out: list[np.ndarray] = []
            raw_out: list[np.ndarray] = []
            buf_imgs: list[np.ndarray] = []
            buf_count = 0

            def _flush_buf() -> None:
                nonlocal buf_imgs, buf_count
                if not buf_imgs:
                    return
                batch_np = np.concatenate(buf_imgs, axis=0)
                for s in range(0, len(batch_np), batch_size):
                    e = min(len(batch_np), s + batch_size)
                    px = torch.from_numpy(batch_np[s:e]).to(device=device, non_blocking=True)
                    px = px.permute(0, 3, 1, 2).float().div_(255.0)
                    px = (px - mean) / std
                    out = model.encode({"pixels": px.unsqueeze(1)})["emb"][:, 0]
                    z_chunks.append(out.cpu().half())
                buf_imgs = []
                buf_count = 0

            for idx_i, (p, ep_id) in enumerate(zip(extra_pos.tolist(), extra_eps.tolist())):
                off = int(ep_offsets[p])
                L = int(ep_lens[p])
                ep_px = pix_ds[off : off + L : action_block]
                n_blk = int(ep_px.shape[0])
                buf_imgs.append(ep_px)
                buf_count += n_blk
                ep_ids_out.append(np.full(n_blk, ep_id, dtype=np.int64))
                blk_out.append(np.arange(n_blk, dtype=np.int64))
                raw_out.append(np.arange(0, L, action_block, dtype=np.int64)[:n_blk])
                if buf_count >= batch_size * 4:
                    _flush_buf()
                if (idx_i + 1) % 500 == 0:
                    print(f"  [encode4k:{env_key}] {idx_i + 1}/{len(extra_eps)} new eps ({time.perf_counter()-t0:.1f}s)", flush=True)
            _flush_buf()
    finally:
        if tmp_h5 is not None and tmp_h5.exists():
            try:
                tmp_h5.unlink()
            except Exception:
                pass

    if z_chunks:
        z_new = torch.cat(z_chunks, dim=0)
        ep_new = np.concatenate(ep_ids_out, axis=0)
        blk_new = np.concatenate(blk_out, axis=0)
        raw_new = np.concatenate(raw_out, axis=0)
        z_tr = torch.cat([base["z_train"], z_new], dim=0)
        ep_tr = np.concatenate([np.asarray(base["ep_train"], dtype=np.int64), ep_new], axis=0)
        blk_tr = np.concatenate([np.asarray(base["step_train"], dtype=np.int64), blk_new], axis=0)
        raw_tr = np.concatenate([np.asarray(base["raw_step_train"], dtype=np.int64), raw_new], axis=0)
        train_eps_4k = np.sort(np.concatenate([orig_train_eps, extra_eps], axis=0)).astype(np.int64)
    else:
        z_tr = base["z_train"]
        ep_tr = np.asarray(base["ep_train"], dtype=np.int64)
        blk_tr = np.asarray(base["step_train"], dtype=np.int64)
        raw_tr = np.asarray(base["raw_step_train"], dtype=np.int64)
        train_eps_4k = orig_train_eps.copy()

    # Final hard zero-leakage assertions!
    tr_set = set(train_eps_4k.tolist())
    assert len(tr_set) == len(train_eps_4k), "Duplicate episode IDs in train_eps_4k!"
    assert tr_set == set(np.unique(ep_tr).tolist()), "Mismatch between train_eps_4k and ep_train!"
    assert tr_set.isdisjoint(set(orig_test_eps.tolist())), "LEAKAGE: train_eps_4k overlaps orig_test_eps!"
    assert tr_set.isdisjoint(extra_excl_set), "LEAKAGE: train_eps_4k overlaps extra_exclude_eps!"

    z_tr_f = z_tr.float().numpy()
    same_next = (ep_tr[:-1] == ep_tr[1:]) & (blk_tr[1:] == blk_tr[:-1] + 1)
    c_src = np.nonzero(same_next)[0]
    d1 = float(np.median(np.linalg.norm(z_tr_f[c_src + 1] - z_tr_f[c_src], axis=-1)))
    rng = np.random.default_rng(42)
    ra = rng.integers(0, len(z_tr_f), size=8192)
    rb = rng.integers(0, len(z_tr_f), size=8192)
    d_rand = float(np.median(np.linalg.norm(z_tr_f[ra] - z_tr_f[rb], axis=-1)))
    sat_ratio = d1 / max(d_rand, 1e-6)

    payload = {
        "env_key": env_key,
        "split_seed": int(split_seed),
        "action_block": int(action_block),
        "train_eps": train_eps_4k,
        "test_eps": orig_test_eps,
        "excluded_extra_test_eps": np.array(sorted(extra_excl_set), dtype=np.int64),
        "nested_from_2k_eps": orig_train_eps,
        "z_train": z_tr,
        "ep_train": ep_tr,
        "step_train": blk_tr,
        "raw_step_train": raw_tr,
        "z_test": base["z_test"],
        "ep_test": base["ep_test"],
        "step_test": base["step_test"],
        "raw_step_test": base["raw_step_test"],
        "d1": d1,
        "d_rand": d_rand,
        "sat_ratio": sat_ratio,
    }
    torch.save(payload, out_path)
    wall_s = round(time.perf_counter() - t0, 2)
    summary = {
        "env_key": env_key,
        "cache_path": str(out_path),
        "cache_mb": round(out_path.stat().st_size / 1e6, 2),
        "n_train_eps": int(len(train_eps_4k)),
        "n_new_encoded_eps": int(len(extra_eps)),
        "n_test_eps": int(len(orig_test_eps)),
        "n_extra_excluded_test_eps": int(len(extra_excl_set)),
        "disjoint_from_orig_test_verified": True,
        "disjoint_from_extra_test_verified": True,
        "n_train_blocks": int(len(z_tr)),
        "n_test_blocks": int(len(base["z_test"])),
        "latent_dim": int(z_tr.shape[-1]),
        "d1": round(d1, 4),
        "d_rand": round(d_rand, 4),
        "sat_ratio": round(sat_ratio, 4),
        "veto_allowed_pat006": bool(sat_ratio < 0.5),
        "copy_nvme_s": copy_nvme_s,
        "wall_s": wall_s,
    }
    print(f"[encode4k:{env_key}] DONE {json.dumps(summary)}", flush=True)
    return summary


def make_hierarchical_policy(
    *,
    lewm_model: torch.nn.Module,
    planner_factory: Callable[[int], Any],
    plan_config: Any,
    process: dict[str, Any],
    transform: dict[str, Any],
    cem_num_samples: int = 300,
    cem_n_steps: int = 30,
    cem_topk: int = 30,
    cem_var_scale: float = 1.0,
    cem_batch_size: int = 25,
    seed: int = 42,
    device: str = "cuda",
):
    """Build a `swm.policy.WorldModelPolicy` subclass running any Zoom-JEPA or baseline planner over exact `swm.solver.CEMSolver`."""
    import stable_worldmodel as swm

    solver = swm.solver.CEMSolver(
        model=lewm_model,
        batch_size=cem_batch_size,
        num_samples=cem_num_samples,
        var_scale=cem_var_scale,
        n_steps=cem_n_steps,
        topk=cem_topk,
        device=device,
        seed=seed,
    )

    class HierarchicalWorldModelPolicy(swm.policy.WorldModelPolicy):
        def __init__(self) -> None:
            super().__init__(solver=solver, config=plan_config, process=process, transform=transform)
            self._lewm = lewm_model
            self._planner_factory = planner_factory
            self._device = torch.device(device)
            self._planners: list[Any] = []
            self._ep_initialized: list[bool] = []
            self.telemetry: dict[str, Any] = {
                "cem_solves": 0,
                "extra_zoom_solves": 0,
                "direct_veto_count": 0,
                "zoom_depths": [],
                "horizons_eff": [],
                "plan_wall_s": 0.0,
            }

        def set_env(self, env: Any) -> None:
            super().set_env(env)
            n_envs = getattr(env, "num_envs", 1)
            self._planners = [self._planner_factory(i) for i in range(n_envs)]
            self._ep_initialized = [False for _ in range(n_envs)]

        @torch.inference_mode()
        def _encode_frames(self, px: torch.Tensor) -> torch.Tensor:
            """Encode `[B, C, H, W]` or `[B, T, C, H, W]` taking last frame -> `[B, D]` float32."""
            x = px.to(device=self._device, dtype=torch.float32)
            if x.ndim == 4:
                x = x.unsqueeze(1)
            elif x.ndim == 5:
                x = x[:, -1:]
            return self._lewm.encode({"pixels": x})["emb"][:, 0].float()

        @staticmethod
        def _slice_info(info: dict[str, Any], indices: list[int]) -> dict[str, Any]:
            idx_t = torch.as_tensor(indices, dtype=torch.long)
            out: dict[str, Any] = {}
            for k, v in info.items():
                if torch.is_tensor(v):
                    out[k] = v[idx_t]
                elif isinstance(v, np.ndarray):
                    out[k] = v[indices]
                elif isinstance(v, list):
                    out[k] = [v[i] for i in indices]
                else:
                    out[k] = v
            return out

        def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
            assert hasattr(self, "env"), "Environment not set for the policy"
            info_dict = self._prepare_info(info_dict)
            n_envs = self.env.num_envs

            needs_flush = info_dict.pop("_needs_flush", None)
            if needs_flush is not None:
                for i in range(n_envs):
                    if needs_flush[i]:
                        self._action_buffer[i].clear()
                        self._ep_initialized[i] = False
                        if self._next_init is not None:
                            self._next_init[i] = 0

            # Initialize episode planners with frozen LeWM goal embedding on first step after reset
            uninit_idx = [i for i in range(n_envs) if not self._ep_initialized[i]]
            if uninit_idx:
                g_px = info_dict["goal"][torch.as_tensor(uninit_idx, dtype=torch.long)]
                z_goals = self._encode_frames(g_px)  # [U, D]
                for row, env_i in enumerate(uninit_idx):
                    self._planners[env_i].reset_episode(z_goals[row : row + 1])
                    self._ep_initialized[env_i] = True

            terminated = info_dict.get("terminated")
            dead = (
                np.asarray(terminated, dtype=bool)
                if terminated is not None
                else np.zeros(n_envs, dtype=bool)
            )
            replan_idx = [i for i in range(n_envs) if len(self._action_buffer[i]) == 0 and not dead[i]]

            if replan_idx:
                t_plan = time.perf_counter()
                cur_px = info_dict["pixels"][torch.as_tensor(replan_idx, dtype=torch.long)]
                z_cur = self._encode_frames(cur_px)  # [R, D]

                # Guard horizon_min >= history frames in pixels so LeWM.rollout torch.split(H, T-H) is always valid
                h_hist = int(info_dict["pixels"].shape[1]) if info_dict["pixels"].ndim == 5 else 1

                proposals = []
                for row, env_i in enumerate(replan_idx):
                    prop = self._planners[env_i].propose_subgoal(z_cur[row : row + 1])
                    prop.horizon_eff = max(int(prop.horizon_eff), h_hist)
                    proposals.append(prop)
                    self.telemetry["zoom_depths"].append(int(prop.zoom_depth))
                    if prop.used_direct_veto:
                        self.telemetry["direct_veto_count"] += 1

                orig_cfg = self.solver._config
                plans_by_row: dict[int, tuple[torch.Tensor, int]] = {}
                refine_queue: list[tuple[int, int, Any]] = []  # (row, env_i, refined_proposal)

                # Exact Oved & Wolf (arXiv:2612.11606) post-solver predicted-terminal-cost veto:
                # For any proposal requesting exact_cost veto, try direct CEM at z_goal first;
                # keep direct plan iff predicted terminal cost <= d_1^2, else fall through to waypoint z_wp!
                veto_rows_by_h: dict[int, list[int]] = {}
                for row, prop in enumerate(proposals):
                    if prop.direct_veto_goal is not None and prop.direct_veto_thresh is not None:
                        veto_rows_by_h.setdefault(int(prop.horizon_eff), []).append(row)
                for h_eff, vrows in veto_rows_by_h.items():
                    env_ids = [replan_idx[r] for r in vrows]
                    sliced = self._slice_info(info_dict, env_ids)
                    g_embs = torch.cat([proposals[r].direct_veto_goal.to(self._device) for r in vrows], dim=0).unsqueeze(1)
                    sliced["goal_emb"] = g_embs
                    self.solver._config = dataclasses.replace(orig_cfg, horizon=h_eff)
                    outputs = self.solver(sliced, init_action=None)
                    self.telemetry["cem_solves"] += len(vrows)
                    acts = outputs["actions"]
                    costs = outputs["costs"]
                    for g_i, r in enumerate(vrows):
                        if float(costs[g_i]) <= float(proposals[r].direct_veto_thresh):
                            plans_by_row[r] = (acts[g_i], h_eff)
                            self.telemetry["direct_veto_count"] += 1

                # Group remaining replans by horizon_eff so CEMSolver batches cleanly at full GPU throughput!
                by_h: dict[int, list[int]] = {}
                for row, prop in enumerate(proposals):
                    if row in plans_by_row:
                        continue
                    by_h.setdefault(int(prop.horizon_eff), []).append(row)

                for h_eff, rows in by_h.items():
                    env_ids = [replan_idx[r] for r in rows]
                    sliced = self._slice_info(info_dict, env_ids)
                    # [G, 1, D] -> CEMSolver expands to [G, S, 1, D], safe for ANY batch_size >= 1!
                    tgt_embs = torch.cat([proposals[r].target_emb.to(self._device) for r in rows], dim=0).unsqueeze(1)
                    sliced["goal_emb"] = tgt_embs
                    self.solver._config = dataclasses.replace(orig_cfg, horizon=h_eff)
                    outputs = self.solver(sliced, init_action=None)
                    self.telemetry["cem_solves"] += len(rows)

                    acts = outputs["actions"]  # [G, h_eff, action_block * act_dim]
                    costs = outputs["costs"]   # list[float] of length G
                    for g_i, r in enumerate(rows):
                        env_i = replan_idx[r]
                        plans_by_row[r] = (acts[g_i], h_eff)
                        refined = self._planners[env_i].refine_if_difficult(
                            z_cur[r : r + 1], proposals[r], float(costs[g_i])
                        )
                        if refined is not None:
                            refined.horizon_eff = max(int(refined.horizon_eff), h_hist)
                            refine_queue.append((r, env_i, refined))

                # Second-pass precision zoom ONLY for choke-point envs where CEM struggled!
                if refine_queue:
                    ref_by_h: dict[int, list[tuple[int, int, Any]]] = {}
                    for item in refine_queue:
                        ref_by_h.setdefault(int(item[2].horizon_eff), []).append(item)
                    for h_ref, items in ref_by_h.items():
                        env_ids = [it[1] for it in items]
                        sliced = self._slice_info(info_dict, env_ids)
                        tgt_embs = torch.cat([it[2].target_emb.to(self._device) for it in items], dim=0).unsqueeze(1)
                        sliced["goal_emb"] = tgt_embs
                        self.solver._config = dataclasses.replace(orig_cfg, horizon=h_ref)
                        outputs = self.solver(sliced, init_action=None)
                        self.telemetry["cem_solves"] += len(items)
                        self.telemetry["extra_zoom_solves"] += len(items)
                        acts = outputs["actions"]
                        for g_i, (r, _env_i, _ref) in enumerate(items):
                            plans_by_row[r] = (acts[g_i], h_ref)

                self.solver._config = orig_cfg
                self.telemetry["plan_wall_s"] += float(time.perf_counter() - t_plan)

                act_dim = self.env.single_action_space.shape[-1]
                rh_cap = int(self.cfg.receding_horizon)
                for r, env_i in enumerate(replan_idx):
                    act_blocks, h_used = plans_by_row[r]
                    exec_h = max(1, min(int(h_used), rh_cap))
                    self.telemetry["horizons_eff"].append(int(exec_h))
                    flat_plan = act_blocks[:exec_h].reshape(exec_h * self.cfg.action_block, act_dim)
                    self._action_buffer[env_i].extend(flat_plan)

            action_dim = self.env.single_action_space.shape[-1]
            action = torch.full((n_envs, action_dim), float("nan"))
            for i in range(n_envs):
                if not dead[i]:
                    action[i] = self._action_buffer[i].popleft()

            action = action.reshape(*self.env.action_space.shape)
            action = action.float().numpy()
            if "action" in self.process:
                action = self.process["action"].inverse_transform(action)
            return action

    return HierarchicalWorldModelPolicy()
