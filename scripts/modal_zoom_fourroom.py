"""Standalone Modal Harness for Track W5 (`H-W5`): Official `FourRoom Distractors` SOTA Boss Fight.

Reuses the exact cached `kevinghst/H-JEPA` Modal image (same layers as `modal_zoom_cube.py`).

CLI usage:
  python scripts/modal_zoom_fourroom.py stage --seeds 42 43 44
  python scripts/modal_zoom_fourroom.py encode-all --seeds 42 43 44
  python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s42_baselines.json
  python scripts/modal_zoom_fourroom.py gifs --tasks 0 1 2 3
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import ssl as _ssl
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _install_local_ssl_ca_hook() -> None:
    ca = os.environ.get("SSL_CERT_FILE")
    if ca and os.path.exists(ca):
        orig_ctx = _ssl.create_default_context

        def _env_aware_ctx(*args, **kwargs):
            ctx = orig_ctx(*args, **kwargs)
            try:
                ctx.load_verify_locations(cafile=ca)
            except Exception:
                pass
            return ctx

        _ssl.create_default_context = _env_aware_ctx  # type: ignore[assignment]
    try:
        import grpclib.client  # type: ignore

        orig_get_ssl = grpclib.client.Channel._get_default_ssl_context

        def _env_aware_grpc_ssl(self, *, verify_paths=None):
            ctx = orig_get_ssl(self, verify_paths=verify_paths)
            if ca and os.path.exists(ca):
                ctx.load_verify_locations(cafile=ca)
            return ctx

        grpclib.client.Channel._get_default_ssl_context = _env_aware_grpc_ssl
    except ImportError:
        pass


_install_local_ssl_ca_hook()
import modal  # noqa: E402

APP_NAME = "jepa-zoom-fourroom"
VOLUME_NAME = os.environ.get("ZOOM_JEPA_MODAL_VOLUME", "zoom-jepa-vol")
VOLUME_MOUNT = "/vol"

_LOCAL_IGNORE = [
    ".git",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "*.png",
    "*.gif",
    "*.mp4",
    "*.pt",
    "*.pth",
    "*.h5",
]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _build_fourroom_image() -> modal.Image:
    # Bit-identical layer recipe to `modal_zoom_cube.py` so Modal hits 100% image cache!
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "git",
            "curl",
            "zstd",
            "libgl1",
            "libglib2.0-0",
            "libegl1",
            "libosmesa6",
            "libglew2.2",
            "libglfw3",
            "libsdl2-2.0-0",
        )
        .pip_install(
            "torch==2.7.1",
            "torchvision==0.22.1",
            "torchaudio==2.7.1",
            "numpy>=1.26,<2.3",
            "scipy>=1.13",
            "scikit-learn>=1.5",
            "einops>=0.8",
            "h5py>=3.11",
            "hdf5plugin>=4.4",
            "loguru",
            "tabulate",
            "tqdm",
            "typer",
            "rich",
            "hydra-core>=1.3",
            "omegaconf>=2.3",
            "transformers>=4.50.0",
            "datasets>=4.0.0",
            "lightning>=2.5",
            "torchmetrics",
            "stable-pretraining==0.1.7",
            "huggingface_hub>=0.26",
            "hf_transfer",
            "gymnasium==1.2.3",
            "mujoco==3.14.0",
            "dm_control==1.0.47",
            "ogbench==1.2.1",
            "pygame",
            "pymunk",
            "shapely",
            "opencv-python-headless",
            "imageio",
            "pillow",
        )
        .run_commands(
            "git clone --depth 1 https://github.com/kevinghst/H-JEPA.git /root/H-JEPA",
            "pip install --no-deps -e /root/H-JEPA",
        )
        .env(
            {
                "MUJOCO_GL": "egl",
                "SDL_VIDEODRIVER": "dummy",
                "SDL_AUDIODRIVER": "dummy",
                "PYGAME_HIDE_SUPPORT_PROMPT": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_HOME": "/tmp/hf_cache",
                "HJEPA_HOME": f"{VOLUME_MOUNT}/datasets/hjepa_official",
            }
        )
    )
    if modal.is_local():
        img = img.add_local_dir(
            str(REPO_ROOT / "src"),
            remote_path="/root/repo/src",
            ignore=_LOCAL_IGNORE,
        )
    return img


image = _build_fourroom_image()


def _prep_remote() -> None:
    for p in ("/root/repo/src", "/root/repo", "/root/H-JEPA", "/root/H-JEPA/h_jepa"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["HJEPA_HOME"] = f"{VOLUME_MOUNT}/datasets/hjepa_official"


@app.function(cpu=8, memory=32768, image=image, volumes={VOLUME_MOUNT: vol}, timeout=1800)
def stage_fourroom_official_remote(seeds: list[int] | None = None) -> dict[str, Any]:
    """Download official `FourRoom Distractors` HDF5 train/val, 50-task eval_trajs, & 3-seed checkpoints."""
    _prep_remote()
    vol.reload()
    import h5py
    import hdf5plugin  # noqa: F401
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    seeds = seeds or [42, 43, 44]
    ds_root = Path(VOLUME_MOUNT) / "datasets" / "hjepa_official"
    ck_root = Path(VOLUME_MOUNT) / "checkpoints" / "hjepa_official"
    ds_root.mkdir(parents=True, exist_ok=True)
    ck_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"seeds": seeds, "files": {}}

    ds_files = [
        "fourroom_tp35_d1.h5",
        "fourroom_tp35_d1_val.h5",
        "eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt",
    ]
    for rel in ds_files:
        dst = ds_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size < 10_000:
            print(f"[stage-fourroom] downloading dataset {rel}...", flush=True)
            dl = hf_hub_download(repo_id="jepa-world-models/h-jepa", filename=rel, repo_type="dataset")
            shutil.copy2(dl, dst)
        report["files"][rel] = round(dst.stat().st_size / 1e6, 2)

    for s in seeds:
        for model_name in ("fourroom_lewm", "fourroom_hjepa_l3", "fourroom_hwm_l3"):
            for fname in (f"{model_name}_object.ckpt", "normalizer.pt"):
                rel = f"fourroom/{model_name}/seed{s}/{fname}"
                dst = ck_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or dst.stat().st_size < 100:
                    print(f"[stage-fourroom] downloading model {rel}...", flush=True)
                    dl = hf_hub_download(repo_id="jepa-world-models/h-jepa", filename=rel, repo_type="model")
                    shutil.copy2(dl, dst)
                report["files"][rel] = round(dst.stat().st_size / 1e6, 2)

    for h5n in ("fourroom_tp35_d1.h5", "fourroom_tp35_d1_val.h5"):
        with h5py.File(ds_root / h5n, "r") as f:
            el = f["ep_len"][:]
            report[f"h5_{h5n}"] = {
                "keys": sorted(list(f.keys())),
                "pixels_shape": tuple(int(x) for x in f["pixels"].shape),
                "num_episodes": int(len(el)),
                "ep_len_min_med_max": [int(el.min()), int(np.median(el)), int(el.max())],
            }

    ev = torch.load(ds_root / "eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt", map_location="cpu", weights_only=False)
    report["eval_trajs_n"] = len(ev["data"])
    report["eval_trajs_ep0_keys"] = list(ev["data"][0].keys())

    for model_name in ("fourroom_lewm", "fourroom_hjepa_l3", "fourroom_hwm_l3"):
        obj = torch.load(ck_root / f"fourroom/{model_name}/seed{seeds[0]}/{model_name}_object.ckpt", map_location="cpu", weights_only=False)
        report[f"ckpt_{model_name}_levels"] = int(getattr(obj, "num_levels", 1))
        report[f"ckpt_{model_name}_l1_enc"] = type(obj.get_level(1).encoder).__name__

    try:
        from zoom_jepa.fourroom_runner import _load_fourroom_world_cfg
        import stable_worldmodel as swm

        wcfg, _ = _load_fourroom_world_cfg(eval_budget=210)
        w = swm.World(**{**wcfg, "num_envs": 1}, image_shape=(224, 224))
        w.reset(seed=42)
        report["sim_smoke_ok"] = True
        w.close()
    except Exception as exc:
        report["sim_smoke_ok"] = False
        report["sim_smoke_err"] = repr(exc)

    report["wall_s"] = round(time.perf_counter() - t0, 2)
    vol.commit()
    return report


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=3600)
def encode_fourroom_all_seeds_remote(seeds: list[int] | None = None) -> dict[str, Any]:
    """Single-pass NVMe encoding of 100% `fourroom_tp35_d1.h5` (+ val) through ALL 3 `fourroom_lewm` seeds."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.fourroom_runner import encode_fourroom_multi_seed

    try:
        res = encode_fourroom_multi_seed(
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            seeds=list(seeds or [42, 43, 44]),
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=7200)
def run_fourroom_boss_fight_remote(arm_spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one Track W5 `FourRoom Distractors` arm on exact `fourroom_tp35_cross2_goal75_n50_d1.pt`."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.fourroom_runner import execute_fourroom_arm

    try:
        res = execute_fourroom_arm(
            arm_spec,
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            out_root=f"{VOLUME_MOUNT}/results/zoom_fourroom",
            on_checkpoint=vol.commit,
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=3600)
def render_fourroom_gifs_remote(
    task_indices: list[int],
    seed: int = 42,
    eval_budget: int = 210,
    use_qm_local_cost: bool = False,
    gif_subdir: str = "gifs",
) -> dict[str, Any]:
    """Record 4 arms side-by-side on `FourRoom Distractors` showcase tasks and render 4-panel HD GIFs."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.fourroom_gifs import render_fourroom_comparison_gifs

    try:
        res = render_fourroom_comparison_gifs(
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            results_root=f"{VOLUME_MOUNT}/results/zoom_fourroom",
            task_indices=[int(x) for x in task_indices],
            seed=int(seed),
            eval_budget=int(eval_budget),
            use_qm_local_cost=bool(use_qm_local_cost),
            gif_subdir=str(gif_subdir),
        )
    finally:
        vol.commit()
    return res


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Modal runner for Track W5 FourRoom Distractors SOTA Boss Fight.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stage")
    p_st.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_st.add_argument("--out-json", default="results/zoom_fourroom/stage_manifest.json")

    p_en = sub.add_parser("encode-all")
    p_en.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_en.add_argument("--out-json", default="results/zoom_fourroom/encode_manifest.json")

    p_rn = sub.add_parser("run")
    p_rn.add_argument("--jobs-file", required=True)
    p_rn.add_argument("--out-dir", default="results/zoom_fourroom")
    p_rn.add_argument("--manifest-name", default="sweep_manifest.json")

    p_gf = sub.add_parser("gifs")
    p_gf.add_argument("--tasks", type=int, nargs="+", required=True)
    p_gf.add_argument("--seed", type=int, default=42)
    p_gf.add_argument("--eval-budget", type=int, default=210)
    p_gf.add_argument("--use-qm-cost", action="store_true")
    p_gf.add_argument("--gif-subdir", default="gifs")
    p_gf.add_argument("--out-dir", default="results/zoom_fourroom/gifs")

    args = ap.parse_args()
    if args.cmd == "stage":
        with app.run():
            rep = stage_fourroom_official_remote.remote(list(args.seeds))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "encode-all":
        with app.run():
            rep = encode_fourroom_all_seeds_remote.remote(list(args.seeds))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "run":
        jobs = json.loads(Path(args.jobs_file).read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with app.run():
            futs = [run_fourroom_boss_fight_remote.spawn(j) for j in jobs]
            results = []
            for j, f in zip(jobs, futs):
                r = f.get()
                results.append(r)
                rid = str(r.get("run_id") or j.get("run_id") or "arm")
                r_dir = out_dir / rid
                r_dir.mkdir(parents=True, exist_ok=True)
                (r_dir / "summary.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
                print(f"[OK] {rid} SR={r.get('success_rate_pct')}% wall={r.get('wall_s')}s", flush=True)
        man = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "wall_s": round(time.perf_counter() - t0, 2),
            "summaries": results,
        }
        (out_dir / args.manifest_name).write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"FOURROOM_SWEEP_DONE ok={len(results)}/{len(jobs)} wall={man['wall_s']}s")
    elif args.cmd == "gifs":
        with app.run():
            rep = render_fourroom_gifs_remote.remote(
                list(args.tasks), args.seed, args.eval_budget, bool(args.use_qm_cost), args.gif_subdir
            )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "fourroom_gif_manifest.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        for g in rep.get("gifs", []):
            for key in ("gif_name", "final_png_name"):
                fname = g[key]
                raw = b"".join(vol.read_file(f"results/zoom_fourroom/{args.gif_subdir}/{fname}"))
                (out_dir / fname).write_bytes(raw)
                print(f"[downloaded] {out_dir / fname} ({len(raw) / 1e6:.2f} MB)", flush=True)
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    _cli()
