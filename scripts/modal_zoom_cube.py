"""Standalone Modal Harness for 3D Robotic Manipulation (`OGBench-Cube`) Evaluation.

Uses exact pinned `kevinghst/H-JEPA` stack (`mujoco==3.14.0`, `dm_control==1.0.47`,
`ogbench==1.2.1`, `gymnasium==1.2.3`, `torch==2.7.1`, `stable-pretraining==0.1.7`, plus `zstd`).

CLI usage:
  python scripts/modal_zoom_cube.py stage --seeds 42 43 44
  python scripts/modal_zoom_cube.py encode-all --seeds 42 43 44
  python scripts/modal_zoom_cube.py run --jobs-file configs/zoom_cube_s42_all6.json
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

APP_NAME = "jepa-zoom-cube"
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


def _build_cube_image() -> modal.Image:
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


image = _build_cube_image()


def _prep_remote() -> None:
    for p in ("/root/repo/src", "/root/repo", "/root/H-JEPA", "/root/H-JEPA/h_jepa"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["HJEPA_HOME"] = f"{VOLUME_MOUNT}/datasets/hjepa_official"


@app.function(cpu=8, memory=32768, image=image, volumes={VOLUME_MOUNT: vol}, timeout=1800)
def stage_cube_official_remote(seeds: list[int] | None = None) -> dict[str, Any]:
    """Download official `jepa-world-models/h-jepa` OGBench-Cube eval tasks & checkpoints (`lewm`, `hjepa_l3`, `hjepa_l4`)."""
    _prep_remote()
    vol.reload()
    import torch
    from huggingface_hub import hf_hub_download

    t0 = time.perf_counter()
    seeds = seeds or [42, 43, 44]
    ds_root = Path(VOLUME_MOUNT) / "datasets" / "hjepa_official"
    ck_root = Path(VOLUME_MOUNT) / "checkpoints" / "hjepa_official"
    ds_root.mkdir(parents=True, exist_ok=True)
    ck_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {"seeds": seeds, "files": {}}

    # 1. Official 50-task pickup-and-place eval payload
    rel_ev = "eval_trajs/ogbench/goal_offset_20_pickup_val.pt"
    dst_ev = ds_root / rel_ev
    dst_ev.parent.mkdir(parents=True, exist_ok=True)
    if not dst_ev.exists() or dst_ev.stat().st_size < 10_000:
        print(f"[stage-cube] downloading dataset {rel_ev}...", flush=True)
        dl = hf_hub_download(repo_id="jepa-world-models/h-jepa", filename=rel_ev, repo_type="dataset")
        shutil.copy2(dl, dst_ev)
    report["files"][rel_ev] = round(dst_ev.stat().st_size / 1e6, 2)

    # 2. Official frozen checkpoints for `cube_lewm`, `cube_hjepa_l3`, `cube_hjepa_l4` across all seeds
    for s in seeds:
        for model_name in ("cube_lewm", "cube_hjepa_l3", "cube_hjepa_l4"):
            for fname in (f"{model_name}_object.ckpt", "normalizer.pt"):
                rel = f"cube/{model_name}/seed{s}/{fname}"
                dst = ck_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists() or dst.stat().st_size < 100:
                    print(f"[stage-cube] downloading model {rel}...", flush=True)
                    dl = hf_hub_download(repo_id="jepa-world-models/h-jepa", filename=rel, repo_type="model")
                    shutil.copy2(dl, dst)
                report["files"][rel] = round(dst.stat().st_size / 1e6, 2)

    ev = torch.load(dst_ev, map_location="cpu", weights_only=False)
    report["eval_trajs_n"] = len(ev["data"])
    report["eval_trajs_ep0_keys"] = list(ev["data"][0].keys())

    # Inspect seed-42 checkpoint structures & normalizer keys
    for model_name in ("cube_lewm", "cube_hjepa_l3", "cube_hjepa_l4"):
        ck_p = ck_root / f"cube/{model_name}/seed{seeds[0]}/{model_name}_object.ckpt"
        obj = torch.load(ck_p, map_location="cpu", weights_only=False)
        norm_p = ck_root / f"cube/{model_name}/seed{seeds[0]}/normalizer.pt"
        nart = torch.load(norm_p, map_location="cpu", weights_only=False)
        report[f"ckpt_{model_name}_levels"] = int(getattr(obj, "num_levels", 1))
        report[f"ckpt_{model_name}_l1_enc"] = type(obj.get_level(1).encoder).__name__
        report[f"ckpt_{model_name}_norm_keys"] = sorted(list(nart.get("stats", {}).keys()))

    # Smoke-test `swm/OGBCube-v0` simulator on CPU (OSMesa)
    try:
        os.environ["MUJOCO_GL"] = "osmesa"
        import stable_worldmodel as swm

        w = swm.World(
            env_name="swm/OGBCube-v0",
            num_envs=1,
            max_episode_steps=20,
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
        w.reset(seed=42)
        report["sim_smoke_ok"] = True
        report["sim_info_keys"] = sorted(list(w.infos.keys()))
        w.close()
    except Exception as exc:
        report["sim_smoke_ok"] = False
        report["sim_smoke_err"] = repr(exc)

    report["wall_s"] = round(time.perf_counter() - t0, 2)
    vol.commit()
    return report


@app.function(
    gpu="A100-40GB",
    cpu=8,
    memory=65536,
    ephemeral_disk=524288,
    image=image,
    volumes={VOLUME_MOUNT: vol},
    timeout=7200,
)
def encode_cube_all_seeds_remote(seeds: list[int] | None = None) -> dict[str, Any]:
    """Stream 46 GB `quentinll/lewm-cube` to 200 GB NVMe `/tmp`, split reproducible, & encode ALL 3 seeds in 1 pass."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.cube_runner import download_and_encode_cube_multi_seed

    try:
        res = download_and_encode_cube_multi_seed(
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            seeds=list(seeds or [42, 43, 44]),
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=3600)
def render_cube_gifs_remote(
    task_indices: list[int],
    seed: int = 42,
    eval_budget: int = 30,
    zoom_receding_horizon: int = 2,
    zoom_adaptive: bool = False,
    gif_subdir: str = "gifs",
    eval_seed: int | None = None,
    render_tasks: list[int] | None = None,
) -> dict[str, Any]:
    """Record 4 arms side-by-side on `OGBench-Cube` showcase tasks and render 4-panel HD animated GIFs."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.cube_gifs import render_cube_comparison_gifs

    try:
        res = render_cube_comparison_gifs(
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            results_root=f"{VOLUME_MOUNT}/results/zoom_cube",
            task_indices=[int(x) for x in task_indices],
            seed=int(seed),
            eval_budget=int(eval_budget),
            zoom_receding_horizon=int(zoom_receding_horizon),
            zoom_adaptive=bool(zoom_adaptive),
            gif_subdir=str(gif_subdir),
            eval_seed=None if eval_seed is None else int(eval_seed),
            render_tasks=None if render_tasks is None else [int(x) for x in render_tasks],
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=65536, image=image, volumes={VOLUME_MOUNT: vol}, timeout=7200)
def run_cube_eval_remote(arm_spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one OGBench-Cube evaluation arm on exact `goal_offset_20_pickup_val.pt` (`batch_size=1`)."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.cube_runner import execute_cube_arm

    try:
        res = execute_cube_arm(
            arm_spec,
            datasets_root=f"{VOLUME_MOUNT}/datasets/hjepa_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/hjepa_official",
            out_root=f"{VOLUME_MOUNT}/results/zoom_cube",
            on_checkpoint=vol.commit,
        )
    finally:
        vol.commit()
    return res


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Modal runner for OGBench-Cube 3D manipulation evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stage")
    p_st.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_st.add_argument("--out-json", default="results/zoom_cube/stage_manifest.json")

    p_en = sub.add_parser("encode-all")
    p_en.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p_en.add_argument("--out-json", default="results/zoom_cube/encode_manifest.json")

    p_gf = sub.add_parser("gifs")
    p_gf.add_argument("--tasks", type=int, nargs="+", required=True)
    p_gf.add_argument("--seed", type=int, default=42)
    p_gf.add_argument("--eval-seed", type=int, default=None)
    p_gf.add_argument("--render-tasks", type=int, nargs="+", default=None)
    p_gf.add_argument("--eval-budget", type=int, default=30)
    p_gf.add_argument("--zoom-rh", type=int, default=2)
    p_gf.add_argument("--zoom-adaptive", action="store_true")
    p_gf.add_argument("--gif-subdir", default="gifs")
    p_gf.add_argument("--out-dir", default="results/zoom_cube/gifs")

    p_rn = sub.add_parser("run")
    p_rn.add_argument("--jobs-file", required=True)
    p_rn.add_argument("--out-dir", default="results/zoom_cube")
    p_rn.add_argument("--manifest-name", default="sweep_manifest.json")

    args = ap.parse_args()
    if args.cmd == "stage":
        with app.run():
            rep = stage_cube_official_remote.remote(list(args.seeds))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "encode-all":
        with app.run():
            rep = encode_cube_all_seeds_remote.remote(list(args.seeds))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "gifs":
        with app.run():
            rep = render_cube_gifs_remote.remote(
                list(args.tasks),
                args.seed,
                args.eval_budget,
                args.zoom_rh,
                bool(args.zoom_adaptive),
                args.gif_subdir,
                args.eval_seed,
                args.render_tasks,
            )
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cube_gif_manifest.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
        for g in rep.get("gifs", []):
            for key in ("gif_name", "final_png_name"):
                fname = g[key]
                raw = b"".join(vol.read_file(f"results/zoom_cube/{args.gif_subdir}/{fname}"))
                (out_dir / fname).write_bytes(raw)
                print(f"[downloaded] {out_dir / fname} ({len(raw) / 1e6:.2f} MB)", flush=True)
        print(json.dumps(rep, indent=2))
    elif args.cmd == "run":
        jobs = json.loads(Path(args.jobs_file).read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with app.run():
            futs = [run_cube_eval_remote.spawn(j) for j in jobs]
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
        print(f"CUBE_SWEEP_DONE ok={len(results)}/{len(jobs)} wall={man['wall_s']}s")


if __name__ == "__main__":
    _cli()
