"""Standalone Modal GPU/CPU Harness for Adaptive Coarse-to-Fine `Zoom-JEPA` (Push-T & TwoRoom).

Standalone Modal runner for Push-T & TwoRoom LeWM benchmarks.
Uses persistent Modal Volume (`ZOOM_JEPA_MODAL_VOLUME`, default `zoom-jepa-vol`) under dedicated subpaths:
  - `/vol/datasets/lewm_official/`   (official HuggingFace `quentinll/lewm-{pusht,tworooms}` HDF5 + cached 192-d latents)
  - `/vol/checkpoints/lewm_official/` (official frozen `quentinll/lewm-{pusht,tworooms}` weights + configs)
  - `/vol/results/zoom_jepa/`         (trained Zoom-JEPA heads, paired eval summaries, and rollout GIFs)

CLI usage:
  python scripts/modal_zoom_jepa.py stage --envs pusht tworoom
  python scripts/modal_zoom_jepa.py encode --envs pusht tworoom
  python scripts/modal_zoom_jepa.py run --env pusht --out-dir results/zoom_jepa
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tarfile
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

import ssl as _ssl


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

APP_NAME = "jepa-zoom-planner"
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


def _build_image() -> modal.Image:
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install(
            "git",
            "zstd",
            "libgl1",
            "libglib2.0-0",
            "libegl1",
            "libosmesa6",
            "libsdl2-2.0-0",
            "libsdl2-image-2.0-0",
            "libsdl2-ttf-2.0-0",
        )
        .pip_install(
            "torch==2.5.1",
            "torchvision==0.20.1",
            "numpy>=1.26,<2.3",
            "scipy>=1.13",
            "scikit-learn>=1.5",
            "einops>=0.8",
            "h5py>=3.11",
            "hdf5plugin>=4.4",
            "zstandard>=0.23",
            "huggingface_hub>=0.26",
            "hf_transfer",
            "pillow>=10.4",
            "imageio>=2.35",
            "hydra-core>=1.3",
            "omegaconf>=2.3",
            "transformers>=4.45",
            "timm>=1.0",
            "gymnasium>=0.29",
            "pygame>=2.6",
            "pymunk>=6.8",
            "shapely>=2.0",
            "opencv-python-headless>=4.10",
            "stable-pretraining",
            "stable-worldmodel",
        )
        .pip_install("torch==2.6.0", "torchvision==0.21.0")
        .run_commands("git clone --depth 1 https://github.com/lucas-maes/le-wm.git /root/le-wm")
        .env(
            {
                "SDL_VIDEODRIVER": "dummy",
                "SDL_AUDIODRIVER": "dummy",
                "MUJOCO_GL": "egl",
                "PYGAME_HIDE_SUPPORT_PROMPT": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "PYTHONUNBUFFERED": "1",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "HF_HOME": "/tmp/hf_cache",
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


image = _build_image()

ENV_SPECS: dict[str, dict[str, str]] = {
    "pusht": {
        "model_repo": "quentinll/lewm-pusht",
        "dataset_repo": "quentinll/lewm-pusht",
        "dataset_file": "pusht_expert_train.h5.zst",
        "h5_name": "pusht_expert_train.h5",
        "swm_env": "swm/PushT-v1",
    },
    "tworoom": {
        "model_repo": "quentinll/lewm-tworooms",
        "dataset_repo": "quentinll/lewm-tworooms",
        "dataset_file": "tworoom.tar.zst",
        "h5_name": "tworoom.h5",
        "swm_env": "swm/TwoRoom-v1",
    },
}


def _prep_remote() -> None:
    for p in ("/root/repo/src", "/root/repo", "/root/le-wm"):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["STABLEWM_HOME"] = f"{VOLUME_MOUNT}/datasets/lewm_official"
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["SDL_AUDIODRIVER"] = "dummy"


@app.function(cpu=8, memory=32768, image=image, volumes={VOLUME_MOUNT: vol}, timeout=3600)
def stage_lewm_official_remote(envs: list[str]) -> dict[str, Any]:
    """Download official HuggingFace `quentinll/lewm-{pusht,tworooms}` checkpoints & datasets to `/vol`
    and verify both HDF5 schemas, checkpoint weight keys, and `stable-worldmodel` simulators."""
    _prep_remote()
    vol.reload()
    import h5py
    import hdf5plugin  # noqa: F401
    import torch
    import zstandard as zstd
    from huggingface_hub import hf_hub_download

    ds_root = Path(VOLUME_MOUNT) / "datasets" / "lewm_official"
    ck_root = Path(VOLUME_MOUNT) / "checkpoints" / "lewm_official"
    ds_root.mkdir(parents=True, exist_ok=True)
    ck_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {}
    for env_key in envs:
        spec = ENV_SPECS[env_key]
        t0 = time.perf_counter()
        env_info: dict[str, Any] = {"env": env_key, "swm_env": spec["swm_env"]}

        # 1. Download frozen official LeWM checkpoint (config.json + weights.pt)
        ck_dir = ck_root / env_key
        ck_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "weights.pt"):
            dst = ck_dir / fname
            if not dst.exists() or dst.stat().st_size < 100:
                dl = hf_hub_download(repo_id=spec["model_repo"], filename=fname, repo_type="model")
                shutil.copy2(dl, dst)
        cfg_dict = json.loads((ck_dir / "config.json").read_text(encoding="utf-8"))
        sd = torch.load(ck_dir / "weights.pt", map_location="cpu", weights_only=False)
        env_info["ckpt_type"] = type(sd).__name__
        if isinstance(sd, dict):
            top_keys = list(sd.keys())[:12]
            env_info["ckpt_top_keys"] = top_keys
            if "state_dict" in sd and isinstance(sd["state_dict"], dict):
                env_info["ckpt_n_tensors"] = len(sd["state_dict"])
                env_info["ckpt_sample_sd_keys"] = list(sd["state_dict"].keys())[:10]
            else:
                env_info["ckpt_n_tensors"] = len(sd)
        env_info["config_target"] = cfg_dict.get("_target_")
        env_info["ckpt_size_mb"] = round((ck_dir / "weights.pt").stat().st_size / 1e6, 2)

        # 2. Download & decompress official HDF5 dataset onto /vol/datasets/lewm_official/
        h5_dst = ds_root / spec["h5_name"]
        if not h5_dst.exists() or h5_dst.stat().st_size < 1_000_000:
            # Reuse existing tworoom.h5 on /vol if available & identical? Always pull official for 100% parity!
            tmp_dir = Path("/tmp/lewm_stage")
            tmp_dir.mkdir(parents=True, exist_ok=True)
            print(f"[stage:{env_key}] downloading {spec['dataset_repo']}/{spec['dataset_file']}...", flush=True)
            arc_path = Path(
                hf_hub_download(
                    repo_id=spec["dataset_repo"],
                    filename=spec["dataset_file"],
                    repo_type="dataset",
                    local_dir=str(tmp_dir / env_key),
                )
            )
            print(f"[stage:{env_key}] decompressing {arc_path.name} ({arc_path.stat().st_size/1e6:.1f} MB)...", flush=True)
            if arc_path.name.endswith(".tar.zst"):
                # Stream decompress .tar.zst using system zstd + tar into tmp, then locate .h5
                ext_dir = tmp_dir / f"{env_key}_extract"
                ext_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["tar", "--zstd", "-xf", str(arc_path), "-C", str(ext_dir)],
                    check=True,
                )
                h5_cands = list(ext_dir.rglob("*.h5"))
                if not h5_cands:
                    raise FileNotFoundError(f"No .h5 found after extracting {arc_path}: {list(ext_dir.rglob('*'))[:20]}")
                shutil.move(str(h5_cands[0]), str(h5_dst))
                shutil.rmtree(ext_dir, ignore_errors=True)
            elif arc_path.name.endswith(".h5.zst"):
                tmp_h5 = tmp_dir / f"{env_key}_raw.h5"
                subprocess.run(["zstd", "-d", "-f", str(arc_path), "-o", str(tmp_h5)], check=True)
                shutil.move(str(tmp_h5), str(h5_dst))
            else:
                shutil.copy2(arc_path, h5_dst)
            shutil.rmtree(tmp_dir / env_key, ignore_errors=True)

        # 3. Inspect HDF5 schema & episode statistics
        with h5py.File(h5_dst, "r") as f:
            keys = sorted(list(f.keys()))
            shapes = {k: tuple(f[k].shape) for k in keys if isinstance(f[k], h5py.Dataset)}
            dtypes = {k: str(f[k].dtype) for k in keys if isinstance(f[k], h5py.Dataset)}
            ep_lens = f["ep_len"][:] if "ep_len" in f else None
        env_info["h5_path"] = str(h5_dst)
        env_info["h5_size_gb"] = round(h5_dst.stat().st_size / 1e9, 3)
        env_info["h5_keys"] = keys
        env_info["h5_shapes"] = shapes
        env_info["h5_dtypes"] = dtypes
        if ep_lens is not None:
            import numpy as np

            env_info["num_episodes"] = int(len(ep_lens))
            env_info["ep_len_min_med_max"] = [int(ep_lens.min()), int(np.median(ep_lens)), int(ep_lens.max())]
            env_info["n_eps_ge_85"] = int((ep_lens >= 85).sum())

        # 4. Smoke-test `stable_worldmodel` simulator + `LeWM` class instantiation + inspect APIs!
        try:
            import inspect
            import stable_worldmodel as swm

            env_info["swm_version"] = getattr(swm, "__version__", "unknown")
            env_info["has_swm_lewm"] = hasattr(swm.wm, "lewm") if hasattr(swm, "wm") else False
            if env_info["has_swm_lewm"]:
                env_info["lewm_methods"] = [m for m in dir(swm.wm.lewm.LeWM) if not m.startswith("__")][:30]
            if hasattr(swm, "solver") and hasattr(swm.solver, "CEMSolver"):
                env_info["cem_sig"] = str(inspect.signature(swm.solver.CEMSolver.__init__))
            if hasattr(swm.wm, "utils") and hasattr(swm.wm.utils, "load_pretrained"):
                env_info["load_pretrained_sig"] = str(inspect.signature(swm.wm.utils.load_pretrained))
            # Try loading official LeWM directly from HF repo or local ck_dir
            try:
                if hasattr(swm.wm, "lewm") and hasattr(swm.wm.lewm.LeWM, "from_pretrained"):
                    m_test = swm.wm.lewm.LeWM.from_pretrained(str(ck_dir))
                    env_info["lewm_from_pretrained_ok"] = True
                    env_info["lewm_n_params"] = int(sum(p.numel() for p in m_test.parameters()))
                    del m_test
                else:
                    env_info["lewm_from_pretrained_ok"] = False
            except Exception as m_exc:
                env_info["lewm_from_pretrained_ok"] = False
                env_info["lewm_from_pretrained_err"] = repr(m_exc)

            w = swm.World(env_name=spec["swm_env"], num_envs=1, max_episode_steps=20, image_shape=(224, 224))
            w.reset(seed=42)
            env_info["sim_smoke_ok"] = True
            env_info["world_eval_sig"] = str(inspect.signature(w.evaluate)) if hasattr(w, "evaluate") else None
            if hasattr(w, "close"):
                w.close()
        except Exception as exc:
            env_info["sim_smoke_ok"] = False
            env_info["sim_smoke_err"] = repr(exc)

        env_info["wall_s"] = round(time.perf_counter() - t0, 2)
        report[env_key] = env_info
        print(f"[stage:{env_key}] DONE in {env_info['wall_s']}s: {json.dumps(env_info)[:600]}", flush=True)

    vol.commit()
    return report


@app.function(cpu=2, memory=8192, image=image, volumes={VOLUME_MOUNT: vol}, timeout=300)
def inspect_swm_api_remote() -> dict[str, Any]:
    """Dump exact official config.json + stable_worldmodel LeWM/CEM/WorldModelPolicy/World.evaluate source."""
    _prep_remote()
    vol.reload()
    import inspect
    import stable_worldmodel as swm

    out: dict[str, Any] = {}
    for k in ("pusht", "tworoom"):
        p = Path(VOLUME_MOUNT) / "checkpoints" / "lewm_official" / k / "config.json"
        if p.exists():
            out[f"config_{k}"] = json.loads(p.read_text(encoding="utf-8"))
    out["lewm_src"] = inspect.getsource(swm.wm.lewm.LeWM)
    out["load_pretrained_src"] = inspect.getsource(swm.wm.utils.load_pretrained)
    out["cem_src"] = inspect.getsource(swm.solver.CEMSolver)
    out["policy_src"] = inspect.getsource(swm.policy.WorldModelPolicy)
    out["world_eval_src"] = inspect.getsource(swm.World.evaluate)
    w = swm.World(env_name="swm/PushT-v1", num_envs=1, max_episode_steps=10, image_shape=(224, 224))
    env0 = w.envs.envs[0].unwrapped
    out["pusht_cls"] = str(type(env0))
    for fn in ("_set_state", "_set_goal_state", "eval_state", "step", "_compute_success", "_get_info", "render"):
        if hasattr(env0, fn):
            out[f"pusht_{fn}"] = inspect.getsource(getattr(env0, fn))
    out["world_eval_ds"] = inspect.getsource(w._evaluate_from_dataset)
    w.close()
    return out


@app.function(gpu="A100-40GB", cpu=8, memory=49152, image=image, volumes={VOLUME_MOUNT: vol}, timeout=7200)
def encode_lewm_latents_remote(env_key: str, split_seed: int = 42, n_test_eps: int = 100) -> dict[str, Any]:
    """Encode official HDF5 episodes ONCE through the frozen official LeWM encoder -> compact 192-d float16 cache."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.lewm_bridge import encode_and_cache_lewm_latents

    res = encode_and_cache_lewm_latents(
        env_key=env_key,
        datasets_root=f"{VOLUME_MOUNT}/datasets/lewm_official",
        ckpts_root=f"{VOLUME_MOUNT}/checkpoints/lewm_official",
        split_seed=split_seed,
        n_test_eps=n_test_eps,
    )
    vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=49152, image=image, volumes={VOLUME_MOUNT: vol}, timeout=10800)
def run_zoom_jepa_suite_remote(job_spec: dict[str, Any]) -> dict[str, Any]:
    """Train Zoom-JEPA heads (strictly on train_eps latents) & run paired simulator evaluation on frozen LeWM."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.runner import execute_zoom_jepa_benchmark

    res = execute_zoom_jepa_benchmark(
        job_spec,
        datasets_root=f"{VOLUME_MOUNT}/datasets/lewm_official",
        ckpts_root=f"{VOLUME_MOUNT}/checkpoints/lewm_official",
        out_root=f"{VOLUME_MOUNT}/results/zoom_jepa",
    )
    vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=49152, image=image, volumes={VOLUME_MOUNT: vol}, timeout=10800)
def run_zoom_jepa_v2_audit_remote(env_key: str) -> dict[str, Any]:
    """Scale-invariant TwoRoom calibration + Push-T ShortHops fairness audit."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.runner import execute_zoom_jepa_v2_audit

    res = execute_zoom_jepa_v2_audit(
        env_key=env_key,
        datasets_root=f"{VOLUME_MOUNT}/datasets/lewm_official",
        ckpts_root=f"{VOLUME_MOUNT}/checkpoints/lewm_official",
        out_root=f"{VOLUME_MOUNT}/results/zoom_jepa",
    )
    vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=49152, image=image, volumes={VOLUME_MOUNT: vol}, timeout=10800)
def run_zoom_jepa_hardening_remote(job_spec: dict[str, Any]) -> dict[str, Any]:
    """Paper hardening on Push-T & TwoRoom (exact Oved & Wolf veto, RH parity, 3-seed rev_leak=0.05)."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.runner import execute_zoom_jepa_hardening

    try:
        res = execute_zoom_jepa_hardening(
            job_spec,
            datasets_root=f"{VOLUME_MOUNT}/datasets/lewm_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/lewm_official",
            out_root=f"{VOLUME_MOUNT}/results/zoom_jepa",
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=49152, image=image, volumes={VOLUME_MOUNT: vol}, timeout=7200)
def encode_lewm_latents_4k_remote(
    env_key: str,
    max_train_eps: int = 4000,
    extra_exclude_eps: list[int] | None = None,
    split_seed: int = 42,
    out_filename: str | None = None,
) -> dict[str, Any]:
    """Extend cached 2k official LeWM latents to 4,000 strictly disjoint training episodes into a NEW `.pt` file."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.lewm_bridge import encode_and_cache_lewm_latents_4k

    try:
        res = encode_and_cache_lewm_latents_4k(
            env_key=env_key,
            datasets_root=f"{VOLUME_MOUNT}/datasets/lewm_official",
            ckpts_root=f"{VOLUME_MOUNT}/checkpoints/lewm_official",
            max_train_eps=max_train_eps,
            extra_exclude_eps=extra_exclude_eps,
            split_seed=split_seed,
            out_filename=out_filename,
        )
    finally:
        vol.commit()
    return res


@app.function(gpu="A100-40GB", cpu=8, memory=49152, image=image, volumes={VOLUME_MOUNT: vol}, timeout=1800)
def render_comparison_gifs_remote(
    env_key: str,
    episode_specs: list[dict[str, Any]],
    use_4k: bool = False,
) -> dict[str, Any]:
    """Render 4-panel animated comparison GIFs (`Goal | Flat | ShortHops | Zoom-JEPA v2`) on exact paired 75-step episodes."""
    _prep_remote()
    vol.reload()
    from zoom_jepa.render_comparisons import render_env_comparison_gifs

    res = render_env_comparison_gifs(
        env_key=env_key,
        episode_specs=episode_specs,
        datasets_root=f"{VOLUME_MOUNT}/datasets/lewm_official",
        ckpts_root=f"{VOLUME_MOUNT}/checkpoints/lewm_official",
        out_root=f"{VOLUME_MOUNT}/results/zoom_jepa",
        use_4k=use_4k,
    )
    vol.commit()
    return res


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Modal runner for Zoom-JEPA Push-T and TwoRoom evaluation.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stage")
    p_st.add_argument("--envs", nargs="+", default=["pusht", "tworoom"], choices=["pusht", "tworoom"])
    p_st.add_argument("--out-json", default="results/zoom_jepa/stage_manifest.json")

    sub.add_parser("inspect-swm")

    p_en = sub.add_parser("encode")
    p_en.add_argument("--envs", nargs="+", default=["pusht", "tworoom"], choices=["pusht", "tworoom"])
    p_en.add_argument("--split-seed", type=int, default=42)
    p_en.add_argument("--n-test-eps", type=int, default=100)
    p_en.add_argument("--out-json", default="results/zoom_jepa/encode_manifest.json")

    p_rn = sub.add_parser("run")
    p_rn.add_argument("--jobs-file", required=True)
    p_rn.add_argument("--out-dir", default="results/zoom_jepa")

    p_v2 = sub.add_parser("v2-audit")
    p_v2.add_argument("--envs", nargs="+", default=["tworoom", "pusht"], choices=["pusht", "tworoom"])
    p_v2.add_argument("--out-dir", default="results/zoom_jepa")

    p_hd = sub.add_parser("harden")
    p_hd.add_argument("--jobs-file", required=True)
    p_hd.add_argument("--out-dir", default="results/zoom_jepa")
    p_hd.add_argument("--manifest-name", default="hardening_manifest.json")
    p_hd.add_argument("--wave", choices=["all", "1", "2"], default="all")

    p_en4 = sub.add_parser("encode-4k")
    p_en4.add_argument("--envs", nargs="+", default=["pusht", "tworoom"], choices=["pusht", "tworoom"])
    p_en4.add_argument("--max-train-eps", type=int, default=4000)
    p_en4.add_argument("--split-seed", type=int, default=42)
    p_en4.add_argument("--tworoom-fresh-summary", default="results/zoom_jepa/tworoom_fresh_heldout_h75/summary.json")
    p_en4.add_argument("--out-json", default="results/zoom_jepa/encode_4k_manifest.json")

    p_gif = sub.add_parser("render-gifs")
    p_gif.add_argument("--out-dir", default="results/zoom_jepa/gifs")

    p_gif2 = sub.add_parser("render-gifs-v2")
    p_gif2.add_argument("--envs", nargs="+", default=["pusht", "tworoom"], choices=["pusht", "tworoom"])
    p_gif2.add_argument("--out-dir", default="results/gifs_v2")

    args = ap.parse_args()
    if args.cmd == "stage":
        with app.run():
            rep = stage_lewm_official_remote.remote(list(args.envs))
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "inspect-swm":
        with app.run():
            rep = inspect_swm_api_remote.remote()
        out_p = Path("results/zoom_jepa/swm_api_dump.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"Wrote {out_p} keys={list(rep.keys())}")
    elif args.cmd == "encode":
        with app.run():
            futs = [encode_lewm_latents_remote.spawn(e, args.split_seed, args.n_test_eps) for e in args.envs]
            rep = {e: f.get() for e, f in zip(args.envs, futs)}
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
            futs = [run_zoom_jepa_suite_remote.spawn(j) for j in jobs]
            results = []
            for j, f in zip(jobs, futs):
                r = f.get()
                results.append(r)
                rid = str(r.get("run_id") or j.get("run_id") or "run")
                r_dir = out_dir / rid
                r_dir.mkdir(parents=True, exist_ok=True)
                (r_dir / "summary.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
                print(f"[OK] {rid} wall={r.get('wall_s')}s", flush=True)
        man = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "wall_s": round(time.perf_counter() - t0, 2),
            "jobs": len(jobs),
            "summaries": results,
        }
        (out_dir / "sweep_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"ZOOM_JEPA_SWEEP_DONE ok={len(results)}/{len(jobs)} wall={man['wall_s']}s")
    elif args.cmd == "v2-audit":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with app.run():
            futs = [run_zoom_jepa_v2_audit_remote.spawn(e) for e in args.envs]
            res_map = {}
            for e, f in zip(args.envs, futs):
                r = f.get()
                res_map[e] = r
                r_dir = out_dir / r["run_id"]
                r_dir.mkdir(parents=True, exist_ok=True)
                (r_dir / "summary.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
                print(f"[OK] {r['run_id']} wall={r['wall_s']}s", flush=True)
        print(f"V2_AUDIT_DONE wall={round(time.perf_counter() - t0, 2)}s")
    elif args.cmd == "encode-4k":
        fresh_excl_tworoom: list[int] = []
        if "tworoom" in args.envs:
            fsum_p = Path(args.tworoom_fresh_summary)
            assert fsum_p.exists(), f"Missing TwoRoom fresh summary for leakage exclusion: {fsum_p}"
            fsum = json.loads(fsum_p.read_text(encoding="utf-8"))
            fresh_excl_tworoom = [int(e) for e in fsum["fresh_eval_episodes"]]
            assert len(fresh_excl_tworoom) == 100, f"Expected 100 fresh eval eps, got {len(fresh_excl_tworoom)}"
        with app.run():
            futs = [
                encode_lewm_latents_4k_remote.spawn(
                    e,
                    int(args.max_train_eps),
                    fresh_excl_tworoom if e == "tworoom" else [],
                    int(args.split_seed),
                    f"lewm_{e}_latents_4k.pt",
                )
                for e in args.envs
            ]
            rep = {e: f.get() for e, f in zip(args.envs, futs)}
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2))
    elif args.cmd == "harden":
        jobs = json.loads(Path(args.jobs_file).read_text(encoding="utf-8"))
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        job_ids = {str(j.get("run_id") or "") for j in jobs}
        wave1 = [j for j in jobs if str(j.get("load_ckpt_from_run") or "") not in job_ids]
        wave2 = [j for j in jobs if str(j.get("load_ckpt_from_run") or "") in job_ids]
        waves_to_run = (
            [(1, wave1), (2, wave2)]
            if args.wave == "all"
            else ([(1, wave1)] if args.wave == "1" else [(2, wave2)])
        )
        results = []
        with app.run():
            for w_idx, wave in waves_to_run:
                if not wave:
                    continue
                print(f"[harden] Launching Wave {w_idx} ({len(wave)} parallel jobs)...", flush=True)
                futs = [run_zoom_jepa_hardening_remote.spawn(j) for j in wave]
                for j, f in zip(wave, futs):
                    r = f.get()
                    results.append(r)
                    rid = str(r.get("run_id") or j.get("run_id") or "harden")
                    r_dir = out_dir / rid
                    r_dir.mkdir(parents=True, exist_ok=True)
                    (r_dir / "summary.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
                    print(f"[OK] {rid} wall={r.get('wall_s')}s", flush=True)
        man = {"wall_s": round(time.perf_counter() - t0, 2), "jobs": len(jobs), "summaries": results}
        (out_dir / args.manifest_name).write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"HARDEN_DONE ok={len(results)}/{len(jobs)} wall={man['wall_s']}s")
    elif args.cmd == "render-gifs-v2":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # Strictly unanimous 3-seed episodes (Flat=0, Zoom 4k=3/3, ShortHops 4k unanimous 3/3 or 0/3)
        specs_by_env = {
            "pusht": [
                {"tag": "both_1", "ep_id": 3151, "start_step": 50, "slot": 13},
                {"tag": "both_2", "ep_id": 3605, "start_step": 26, "slot": 16},
                {"tag": "both_3", "ep_id": 5378, "start_step": 58, "slot": 23},
                {"tag": "both_4", "ep_id": 5858, "start_step": 57, "slot": 24},
            ],
            "tworoom": [
                {"tag": "heldout_both", "ep_id": 2030, "start_step": 2, "slot": 25},
            ],
        }
        specs_by_env = {e: specs_by_env[e] for e in args.envs}
        t0 = time.perf_counter()
        man_path = out_dir / "lewm_2d_gif_manifest_v2.json"
        manifest: dict[str, Any] = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
        with app.run():
            futs = {
                e: render_comparison_gifs_remote.spawn(e, eps, True)
                for e, eps in specs_by_env.items()
            }
            for e, fut in futs.items():
                r = fut.get()
                saved = []
                for item in r["rendered"]:
                    gif_b = item.pop("gif_bytes")
                    png_b = item.pop("png_bytes")
                    g_dst = out_dir / f"{e}_ep{item['ep_id']}_{item['tag']}_4k.gif"
                    p_dst = out_dir / f"{e}_ep{item['ep_id']}_{item['tag']}_4k_final.png"
                    g_dst.write_bytes(gif_b)
                    p_dst.write_bytes(png_b)
                    item["local_gif"] = str(g_dst)
                    item["local_png"] = str(p_dst)
                    saved.append(item)
                manifest[e] = {"wall_s": r["wall_s"], "items": saved}
                for it in saved:
                    print(f"[GIF-v2 OK] {e} ep={it['ep_id']} outcomes={it['outcomes']} steps={it['steps_used']}", flush=True)
        (out_dir / "lewm_2d_gif_manifest_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"RENDER_GIFS_V2_DONE wall={round(time.perf_counter() - t0, 2)}s")
    elif args.cmd == "render-gifs":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        specs_by_env = {
            "pusht": [
                {"tag": "zoom_only_1", "ep_id": 894, "start_step": 9, "slot": 0},
                {"tag": "zoom_only_2", "ep_id": 1275, "start_step": 27, "slot": 2},
                {"tag": "both_beat_flat", "ep_id": 1410, "start_step": 36, "slot": 3},
                {"tag": "zoom_only_3", "ep_id": 3046, "start_step": 42, "slot": 12},
            ],
            "tworoom": [
                {"tag": "zoom_only_1", "ep_id": 693, "start_step": 17, "slot": 2},
                {"tag": "zoom_only_2", "ep_id": 904, "start_step": 12, "slot": 5},
                {"tag": "both_beat_flat", "ep_id": 446, "start_step": 2, "slot": 0},
                {"tag": "zoom_only_3", "ep_id": 1653, "start_step": 10, "slot": 14},
            ],
        }
        t0 = time.perf_counter()
        manifest: dict[str, Any] = {}
        with app.run():
            futs = {
                e: render_comparison_gifs_remote.spawn(e, eps)
                for e, eps in specs_by_env.items()
            }
            for e, fut in futs.items():
                r = fut.get()
                saved = []
                for item in r["rendered"]:
                    gif_b = item.pop("gif_bytes")
                    png_b = item.pop("png_bytes")
                    stem = f"{e}_ep{item['ep_id']}_{item['tag']}"
                    g_dst = out_dir / f"{stem}.gif"
                    p_dst = out_dir / f"{stem}_final.png"
                    g_dst.write_bytes(gif_b)
                    p_dst.write_bytes(png_b)
                    item["local_gif"] = str(g_dst)
                    item["local_png"] = str(p_dst)
                    saved.append(item)
                manifest[e] = {"wall_s": r["wall_s"], "items": saved}
                print(f"[GIF OK] {e} wall={r['wall_s']}s n={len(saved)}", flush=True)
        (out_dir / "gif_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"RENDER_GIFS_DONE wall={round(time.perf_counter() - t0, 2)}s")


if __name__ == "__main__":
    _cli()
