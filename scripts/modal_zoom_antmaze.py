"""Standalone Modal Harness for Track W3 (`H-W3`): Visual AntMaze Boss Fight (`Zoom-JEPA v3` vs Official `H-JEPA-3`).

Uses exact official `kevinghst/H-JEPA` pinned environment (`mujoco==3.14.0`, `dm_control==1.0.47`,
`ogbench==1.2.1`, `gymnasium==1.2.3`, `torch==2.7.1`, `stable-pretraining==0.1.7`) in a dedicated image
standalone Modal runner for Visual AntMaze benchmarks.

Persistent Modal Volume (`ZOOM_JEPA_MODAL_VOLUME`, default `zoom-jepa-vol`) subpaths:
  - `/vol/datasets/hjepa_official/`    (official HF `jepa-world-models/h-jepa` AntMaze HDF5 + eval_trajs + cached latents)
  - `/vol/checkpoints/hjepa_official/` (official seed42 `ant_lewm` + `ant_hjepa_l3` checkpoints + normalizer.pt)
  - `/vol/results/zoom_antmaze/`       (stitched triplets, trained Zoom-JEPA v3 heads, and exact 50-task metrics)

CLI usage:
  python scripts/modal_zoom_antmaze.py stage
  python scripts/modal_zoom_antmaze.py encode
  python scripts/modal_zoom_antmaze.py run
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
    """Trust host SSL_CERT_FILE alongside certifi in grpclib and aiohttp/Modal blob uploads."""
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

APP_NAME = "jepa-zoom-antmaze"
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


def _build_antmaze_image() -> modal.Image:
    """Build exact `kevinghst/H-JEPA` pinned environment for bit-exact Visual AntMaze (`mujoco==3.14.0`)."""
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "git",
            "curl",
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
        # Clone exact official kevinghst/H-JEPA repo and install its `stable_worldmodel` package cleanly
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


image = _build_antmaze_image()


def _prep_remote() -> None:
    for p in ("/root/repo/src", "/root/repo", "/root/H-JEPA", "/root/H-JEPA/h_jepa"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["HJEPA_HOME"] = f"{VOLUME_MOUNT}/datasets/hjepa_official"


@app.function(cpu=8, memory=32768, image=image, volumes={VOLUME_MOUNT: vol}, timeout=3600)
def stage_antmaze_official_remote(seeds: list[int] | None = None) -> dict[str, Any]:
    """Download official `jepa-world-models/h-jepa` Visual AntMaze dataset, eval tasks, & seed checkpoints onto `/vol`."""
    _prep_remote()
    vol.reload()
    import h5py
    import hdf5plugin  # noqa: F401
    import numpy as np
    import torch
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    seeds = seeds or [42]
    ds_root = Path(VOLUME_MOUNT) / "datasets" / "hjepa_official"
    ck_root = Path(VOLUME_MOUNT) / "checkpoints" / "hjepa_official"
    ds_root.mkdir(parents=True, exist_ok=True)
    ck_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"seeds": seeds, "files": {}}

    # 1. Download official Visual AntMaze train & val HDF5 + official 50-task eval_trajs!
    ds_files = [
        "visual_antmaze_medium_explore_stitch_train.h5",
        "visual_antmaze_medium_stitch_val.h5",
        "eval_trajs/ant/expert_grid_d3_n50.pt",
    ]
    for rel in ds_files:
        dst = ds_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size < 10_000:
            print(f"[stage] downloading dataset jepa-world-models/h-jepa/{rel}...", flush=True)
            dl = hf_hub_download(repo_id="jepa-world-models/h-jepa", filename=rel, repo_type="dataset")
            shutil.copy2(dl, dst)
        report["files"][rel] = round(dst.stat().st_size / 1e6, 2)

    # 2. Download official frozen checkpoints (`ant_lewm` + `ant_hjepa_l3`) for requested seeds
    for s in seeds:
        for model_name in ("ant_lewm", "ant_hjepa_l3"):
            for fname in (f"{model_name}_object.ckpt", "normalizer.pt"):
                rel = f"ant/{model_name}/seed{s}/{fname}"
                dst = ck_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or dst.stat().st_size < 100:
                    print(f"[stage] downloading model jepa-world-models/h-jepa/{rel}...", flush=True)
                    dl = hf_hub_download(repo_id="jepa-world-models/h-jepa", filename=rel, repo_type="model")
                    shutil.copy2(dl, dst)
                report["files"][rel] = round(dst.stat().st_size / 1e6, 2)

    # 3. Inspect HDF5 train/val schemas & exact episode statistics
    for h5_name in ("visual_antmaze_medium_explore_stitch_train.h5", "visual_antmaze_medium_stitch_val.h5"):
        p = ds_root / h5_name
        with h5py.File(p, "r") as f:
            keys = sorted(list(f.keys()))
            shapes = {k: tuple(f[k].shape) for k in keys if isinstance(f[k], h5py.Dataset)}
            dtypes = {k: str(f[k].dtype) for k in keys if isinstance(f[k], h5py.Dataset)}
            ep_lens = f["ep_len"][:] if "ep_len" in f else None
        info: dict[str, Any] = {"keys": keys, "shapes": shapes, "dtypes": dtypes}
        if ep_lens is not None:
            info["num_episodes"] = int(len(ep_lens))
            info["ep_len_min_med_max"] = [int(ep_lens.min()), int(np.median(ep_lens)), int(ep_lens.max())]
            info["total_blocks_stride5"] = int(sum((int(L) + 4) // 5 for L in ep_lens))
        report[f"h5_{h5_name}"] = info

    # 4. Inspect eval_trajs payload & smoke-test `ant_lewm` + `ant_hjepa_l3` + `swm/OGBAntMaze-v0`!
    ev = torch.load(ds_root / "eval_trajs/ant/expert_grid_d3_n50.pt", map_location="cpu", weights_only=False)
    report["eval_trajs_keys"] = list(ev.keys()) if isinstance(ev, dict) else type(ev).__name__
    if isinstance(ev, dict) and "data" in ev:
        report["eval_trajs_n"] = len(ev["data"])
        if ev["data"]:
            report["eval_trajs_ep0_keys"] = list(ev["data"][0].keys())

    # Inspect loaded checkpoint classes & latent dims
    for model_name in ("ant_lewm", "ant_hjepa_l3"):
        ck_p = ck_root / f"ant/{model_name}/seed{seeds[0]}/{model_name}_object.ckpt"
        obj = torch.load(ck_p, map_location="cpu", weights_only=False)
        report[f"ckpt_{model_name}_type"] = type(obj).__name__
        if hasattr(obj, "num_levels"):
            report[f"ckpt_{model_name}_num_levels"] = int(obj.num_levels)
            for lv in range(1, obj.num_levels + 1):
                jm = obj.get_level(lv)
                report[f"ckpt_{model_name}_l{lv}_stride"] = int(getattr(jm, "temporal_stride", 1))
                report[f"ckpt_{model_name}_l{lv}_enc"] = type(getattr(jm, "encoder", None)).__name__
        elif hasattr(obj, "encoder"):
            report[f"ckpt_{model_name}_enc"] = type(obj.encoder).__name__

    # Smoke-test `swm/OGBAntMaze-v0` simulator (note: EGL may need GPU or OSMesa on CPU — test cleanly!)
    try:
        os.environ["MUJOCO_GL"] = "osmesa"
        import stable_worldmodel as swm

        w = swm.World(
            env_name="swm/OGBAntMaze-v0",
            num_envs=1,
            max_episode_steps=20,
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
        w.reset(seed=42)
        report["sim_smoke_ok"] = True
        w.close()
    except Exception as exc:
        report["sim_smoke_ok"] = False
        report["sim_smoke_err"] = repr(exc)

    report["wall_s"] = round(time.perf_counter() - t0, 2)
    vol.commit()
    return report


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=7200)
def encode_antmaze_latents_remote(seed: int = 42) -> dict[str, Any]:
    """Encode 100% of `visual_antmaze_medium_explore_stitch_train.h5` (+ val) through frozen `ant_lewm` & `ant_hjepa_l3`."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.antmaze_runner import encode_and_cache_antmaze_latents

    res = encode_and_cache_antmaze_latents(
        datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
        ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
        seed=seed,
    )
    vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=7200)
def encode_antmaze_lewm_multi_remote(seeds: list[int]) -> dict[str, Any]:
    """Single-NVMe-copy single-pass encoding of 100% train+val through multiple `ant_lewm` seeds."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.antmaze_runner import encode_and_cache_antmaze_lewm_multi_seed

    res = encode_and_cache_antmaze_lewm_multi_seed(
        datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
        ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
        seeds=list(seeds),
    )
    vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=3600)
def render_antmaze_gifs_remote(
    task_indices: list[int], seed: int = 42, eval_budget: int = 350, gif_subdir: str = "gifs"
) -> dict[str, Any]:
    """Record 4 arms side-by-side on showcase AntMaze tasks and render dual-view 4-panel animated GIFs."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.antmaze_gifs import render_antmaze_comparison_gifs

    try:
        res = render_antmaze_comparison_gifs(
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            results_root=f"{VOLUME_MOUNT}/results/zoom_antmaze",
            task_indices=[int(x) for x in task_indices],
            seed=int(seed),
            eval_budget=int(eval_budget),
            gif_subdir=str(gif_subdir),
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=10800)
def run_antmaze_boss_fight_remote(arm_spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one or more Track W3 Visual AntMaze arms on exact official `expert_grid_d3_n50.pt`."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.antmaze_runner import execute_antmaze_arm

    try:
        res = execute_antmaze_arm(
            arm_spec,
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            out_root=f"{VOLUME_MOUNT}/results/zoom_antmaze",
            on_checkpoint=vol.commit,
        )
    finally:
        vol.commit()
    return res


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Modal runner for Track W3 Visual AntMaze SOTA Boss Fight.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stage")
    p_st.add_argument("--seeds", type=int, nargs="+", default=[42])
    p_st.add_argument("--out-json", default="results/zoom_antmaze/stage_manifest.json")

    p_en = sub.add_parser("encode")
    p_en.add_argument("--seed", type=int, default=42)
    p_en.add_argument("--out-json", default="results/zoom_antmaze/encode_manifest.json")

    p_em = sub.add_parser("encode-multi")
    p_em.add_argument("--seeds", type=int, nargs="+", default=[43, 44])
    p_em.add_argument("--out-json", default="results/zoom_antmaze/encode_manifest_s43_s44.json")

    p_gf = sub.add_parser("gifs")
    p_gf.add_argument("--tasks", type=int, nargs="+", default=[2, 5, 15, 23, 10])
    p_gf.add_argument("--seed", type=int, default=42)
    p_gf.add_argument("--eval-budget", type=int, default=350)
    p_gf.add_argument("--gif-subdir", default="gifs")
    p_gf.add_argument("--out-dir", default="results/zoom_antmaze/gifs")

    p_rn = sub.add_parser("run")
    p_rn.add_argument("--jobs-file", required=True)
    p_rn.add_argument("--out-dir", default="results/zoom_antmaze")
    p_rn.add_argument("--manifest-name", default="sweep_manifest.json")

    args = ap.parse_args()
    if args.cmd == "stage":
        with app.run():
            rep = stage_antmaze_official_remote.remote(list(args.seeds))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "encode":
        with app.run():
            rep = encode_antmaze_latents_remote.remote(args.seed)
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "encode-multi":
        with app.run():
            rep = encode_antmaze_lewm_multi_remote.remote(list(args.seeds))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "gifs":
        with app.run():
            rep = render_antmaze_gifs_remote.remote(list(args.tasks), args.seed, args.eval_budget, args.gif_subdir)
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "antmaze_gif_manifest.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        for g in rep.get("gifs", []):
            for key in ("gif_name", "final_png_name"):
                fname = g[key]
                raw = b"".join(vol.read_file(f"results/zoom_antmaze/{args.gif_subdir}/{fname}"))
                (out_dir / fname).write_bytes(raw)
                print(f"[downloaded] {out_dir / fname} ({len(raw) / 1e6:.2f} MB)", flush=True)
        print(json.dumps(rep, indent=2))
    elif args.cmd == "run":
        jobs = json.loads(Path(args.jobs_file).read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with app.run():
            futs = [run_antmaze_boss_fight_remote.spawn(j) for j in jobs]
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
        print(f"ANTMAZE_SWEEP_DONE ok={len(results)}/{len(jobs)} wall={man['wall_s']}s")


if __name__ == "__main__":
    _cli()
