"""Side-by-Side Comparison GIF Renderer for Track W (`Flat LeWM` vs `ShortHops PAT-006` vs `Zoom-JEPA v2`).

Renders crisp 4-panel animated GIFs (`[ Target Goal | Flat LeWM + CEM | ShortHops (PAT-006) | Zoom-JEPA v2 ]`)
directly from official `swm.World.evaluate(...)` rollouts on exact paired held-out 75-step episodes,
with live step counters, PASS/FAIL borders, and Zoom-JEPA live `(depth, H_eff, EXTRA ZOOM)` HUD!
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from zoom_jepa.lewm_bridge import (
    ENV_CONFIGS,
    build_lewm_img_transform,
    fit_dataset_scalers,
    load_official_lewm,
    make_hierarchical_policy,
)
from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance
from zoom_jepa.planners import FlatDirectPlanner, ShortHopsPAT006Planner, ZoomJEPAPlanner


def _to_rgb_uint8(arr: Any) -> np.ndarray:
    """Convert raw simulator pixel observation (`HWC` or `CHW`, uint8 or float) to `(224, 224, 3)` uint8."""
    if torch.is_tensor(arr):
        arr = arr.detach().cpu().numpy()
    a = np.asarray(arr)
    while a.ndim > 3:
        a = a[-1]
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
        a = np.transpose(a, (1, 2, 0))
    if a.dtype != np.uint8:
        if a.max() <= 1.5:
            a = np.clip(a * 255.0, 0, 255).astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).astype(np.uint8)
    if a.shape[0] != 224 or a.shape[1] != 224:
        a = np.asarray(Image.fromarray(a).resize((224, 224), Image.Resampling.BILINEAR))
    # CRITICAL: `.copy()` so in-place observation buffer updates inside swm.World never overwrite prior frames!
    return np.ascontiguousarray(a, dtype=np.uint8).copy()


def _record_planner_rollouts(
    *,
    env_key: str,
    dataset: Any,
    process: dict[str, Any],
    transform: dict[str, Any],
    lewm_model: torch.nn.Module,
    planner_factory: Any,
    episodes_idx: list[int],
    start_steps: list[int],
    goal_offset: int = 75,
    eval_budget: int = 150,
    seed: int = 117,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run exact `swm.World.evaluate` while capturing per-step raw RGB frames + live planner HUD per episode."""
    import stable_worldmodel as swm

    spec = ENV_CONFIGS[env_key]
    n_envs = len(episodes_idx)
    plan_cfg = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=5)
    policy = make_hierarchical_policy(
        lewm_model=lewm_model,
        planner_factory=planner_factory,
        plan_config=plan_cfg,
        process=process,
        transform=transform,
        cem_num_samples=300,
        cem_n_steps=30,
        cem_topk=30,
        cem_var_scale=1.0,
        cem_batch_size=n_envs,
        seed=seed,
        device=device,
    )

    frames_per_env: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    goals_per_env: list[np.ndarray | None] = [None for _ in range(n_envs)]
    hud_per_env: list[list[dict[str, Any]]] = [[] for _ in range(n_envs)]
    done_step: list[int | None] = [None for _ in range(n_envs)]
    last_hud: list[dict[str, Any]] = [{"depth": 0, "h_eff": 5, "extra_zoom": False, "veto": False} for _ in range(n_envs)]

    orig_get_action = policy.get_action

    def _wrapped_get_action(info_dict: dict, **kwargs: Any) -> np.ndarray:
        raw_px = info_dict.get("pixels")
        raw_goal = info_dict.get("goal")
        term = info_dict.get("terminated")
        dead = np.asarray(term, dtype=bool) if term is not None else np.zeros(n_envs, dtype=bool)

        # Capture goal & current frame BEFORE policy mutates/normalizes info_dict
        for i in range(n_envs):
            if goals_per_env[i] is None and raw_goal is not None:
                goals_per_env[i] = _to_rgb_uint8(raw_goal[i])
            if raw_px is not None:
                if not dead[i]:
                    frames_per_env[i].append(_to_rgb_uint8(raw_px[i]))
                elif done_step[i] is None:
                    done_step[i] = len(frames_per_env[i])
                    frames_per_env[i].append(_to_rgb_uint8(raw_px[i]))

        # Track whether a replan occurred on this step via telemetry counts
        prev_z_len = len(policy.telemetry["zoom_depths"])
        prev_ez = int(policy.telemetry["extra_zoom_solves"])
        prev_veto = int(policy.telemetry["direct_veto_count"])
        replan_mask = [len(policy._action_buffer[i]) == 0 and not dead[i] for i in range(n_envs)]

        actions = orig_get_action(info_dict, **kwargs)

        if any(replan_mask):
            replan_ids = [i for i, flg in enumerate(replan_mask) if flg]
            new_depths = policy.telemetry["zoom_depths"][prev_z_len:]
            new_h = policy.telemetry["horizons_eff"][prev_z_len:]
            ez_fired = int(policy.telemetry["extra_zoom_solves"]) > prev_ez
            veto_fired = int(policy.telemetry["direct_veto_count"]) > prev_veto
            for k, env_i in enumerate(replan_ids):
                d_val = int(new_depths[k]) if k < len(new_depths) else 0
                h_val = int(new_h[k]) if k < len(new_h) else 5
                last_hud[env_i] = {
                    "depth": d_val,
                    "h_eff": h_val,
                    "extra_zoom": bool(ez_fired and d_val >= 1),
                    "veto": bool(veto_fired),
                }

        for i in range(n_envs):
            if len(hud_per_env[i]) < len(frames_per_env[i]):
                hud_per_env[i].append(dict(last_hud[i]))
        return actions

    policy.get_action = _wrapped_get_action  # type: ignore[method-assign]

    world = swm.World(
        env_name=spec["swm_env"],
        num_envs=n_envs,
        max_episode_steps=2 * eval_budget,
        image_shape=(224, 224),
    )
    world.set_policy(policy)
    metrics = world.evaluate(
        dataset=dataset,
        episodes_idx=episodes_idx,
        start_steps=start_steps,
        goal_offset=goal_offset,
        eval_budget=eval_budget,
        callables=copy.deepcopy(spec["callables"]),
        video=None,
    )
    if hasattr(world, "close"):
        world.close()

    ep_succ = np.asarray(metrics["episode_successes"], dtype=int).tolist()
    return {
        "successes": ep_succ,
        "frames": frames_per_env,
        "goals": goals_per_env,
        "hud": hud_per_env,
    }


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_font_2d(draw: ImageDraw.ImageDraw, text: str, max_width: float, start_size: int = 13, min_size: int = 9) -> ImageFont.ImageFont:
    for sz in range(int(start_size), int(min_size) - 1, -1):
        fnt = _load_font(sz)
        if draw.textlength(text, font=fnt) <= max_width:
            return fnt
    return _load_font(min_size)


def _compose_side_by_side_gif(
    *,
    env_label: str,
    ep_id: int,
    start_step: int,
    goal_img: np.ndarray,
    panels: list[dict[str, Any]],  # [{"title", "frames", "hud", "success", "accent"}]
    out_gif: Path,
    out_png: Path,
    stride: int = 2,
    fps: int = 12,
) -> dict[str, Any]:
    """Compose a crisp 4-panel horizontal comparison GIF (`Goal | Flat | ShortHops | Zoom-JEPA v2`) + summary PNG."""
    W_TILE, H_TILE = 224, 224
    PAD = 10
    TOP_BANNER = 44
    HEADER_H = 38
    FOOTER_H = 28
    n_cols = 1 + len(panels)  # Goal + 3 planners
    W_ALL = PAD + n_cols * (W_TILE + PAD)
    H_ALL = TOP_BANNER + HEADER_H + H_TILE + FOOTER_H + PAD

    font_title = _load_font(14)
    font_hdr = _load_font(13)
    font_sub = _load_font(12)

    # Sanity-check real pixel motion in every panel BEFORE composing GIF
    motion_stats: dict[str, float] = {}
    for p in panels:
        f0 = p["frames"][0].astype(np.float32)
        f_mid = p["frames"][len(p["frames"]) // 2].astype(np.float32)
        f_end = p["frames"][-1].astype(np.float32)
        motion_stats[p["title"]] = round(
            max(float(np.abs(f_end - f0).mean()), float(np.abs(f_mid - f0).mean())), 3
        )
    if max(motion_stats.values()) < 0.05:
        raise RuntimeError(f"Zero pixel motion detected in rendered frames! motion_stats={motion_stats}")

    max_len = max(len(p["frames"]) for p in panels)
    step_indices = list(range(0, max_len, stride))
    if step_indices[-1] != max_len - 1:
        step_indices.append(max_len - 1)
    # Hold the final frame for ~1.5s so viewers can inspect the final outcome clearly!
    frame_schedule = step_indices + [max_len - 1] * int(fps * 1.5)

    gif_frames: list[np.ndarray] = []
    for t in frame_schedule:
        canvas = Image.new("RGB", (W_ALL, H_ALL), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)

        # Global title bar
        draw.rectangle([0, 0, W_ALL, TOP_BANNER], fill=(26, 30, 40))
        draw.text(
            (PAD + 4, 13),
            f"{env_label}  |  75-Step Goal (Held-Out Ep #{ep_id}, t0={start_step})  |  Step {t:03d} / 150",
            fill=(240, 244, 250),
            font=font_title,
        )

        # Panel 0: Target Goal
        x0 = PAD
        y_hdr = TOP_BANNER
        y_img = TOP_BANNER + HEADER_H
        draw.rectangle([x0, y_hdr + 4, x0 + W_TILE, y_img - 2], fill=(42, 48, 64))
        draw.text((x0 + 8, y_hdr + 11), "TARGET GOAL (t+75)", fill=(255, 220, 120), font=font_hdr)
        canvas.paste(Image.fromarray(goal_img), (x0, y_img))
        draw.rectangle([x0 - 2, y_img - 2, x0 + W_TILE + 1, y_img + H_TILE + 1], outline=(255, 205, 85), width=2)
        draw.text((x0 + 8, y_img + H_TILE + 6), "Exact Frozen LeWM Goal", fill=(180, 190, 210), font=font_sub)

        # Panels 1..3: Planners
        for idx, p in enumerate(panels):
            px = PAD + (idx + 1) * (W_TILE + PAD)
            p_frames = p["frames"]
            p_hud = p["hud"]
            solved = bool(p["success"])
            n_pf = len(p_frames)
            t_clamped = min(t, n_pf - 1)
            finished_now = t >= (n_pf - 1)

            # Header bar
            hdr_bg = (36, 44, 60)
            if finished_now:
                hdr_bg = (22, 92, 52) if solved else (120, 32, 36)
            draw.rectangle([px, y_hdr + 4, px + W_TILE, y_img - 2], fill=hdr_bg)
            badge = " [PASS]" if (finished_now and solved) else (" [FAIL]" if finished_now else "")
            hdr_txt = f"{p['title']}{badge}"
            hdr_fnt = _fit_font_2d(draw, hdr_txt, W_TILE - 12, start_size=13, min_size=9)
            draw.text((px + 6, y_hdr + 11), hdr_txt, fill=(245, 248, 252), font=hdr_fnt)

            # Frame image
            canvas.paste(Image.fromarray(p_frames[t_clamped]), (px, y_img))

            # Color border
            border_col = p["accent"]
            if finished_now:
                border_col = (60, 220, 120) if solved else (235, 75, 75)
            draw.rectangle([px - 2, y_img - 2, px + W_TILE + 1, y_img + H_TILE + 1], outline=border_col, width=3)

            # Live Footer HUD
            h_info = p_hud[min(t_clamped, len(p_hud) - 1)] if p_hud else {}
            if p["kind"] == "zoom":
                ez_tag = " ZOOM!" if h_info.get("extra_zoom") else ""
                foot = f"depth={h_info.get('depth', 0)}  H={h_info.get('h_eff', 5)}{ez_tag}  (t={t_clamped})"
                f_col = (120, 235, 255) if not ez_tag else (255, 210, 80)
            elif p["kind"] == "shorthops":
                v_tag = " veto" if h_info.get("veto") else ""
                foot = f"graph_wp={h_info.get('depth', 0)}{v_tag}  H=5  (t={t_clamped})"
                f_col = (200, 185, 255)
            else:
                foot = f"direct -> goal  H=5  (t={t_clamped})"
                f_col = (190, 195, 205)
            draw.text((px + 6, y_img + H_TILE + 6), foot, fill=f_col, font=font_sub)

        gif_frames.append(np.asarray(canvas))

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(out_gif), gif_frames, fps=fps, loop=0)
    # Save crisp final-frame PNG strip for instant visual inspection
    Image.fromarray(gif_frames[-1]).save(str(out_png))
    return {
        "gif_path": str(out_gif),
        "png_path": str(out_png),
        "gif_mb": round(out_gif.stat().st_size / 1e6, 2),
        "n_frames": len(gif_frames),
        "motion_mean_abs_diff": motion_stats,
        "outcomes": {p["title"]: bool(p["success"]) for p in panels},
        "steps_used": {p["title"]: len(p["frames"]) for p in panels},
    }


def render_env_comparison_gifs(
    env_key: str,
    episode_specs: list[dict[str, Any]],  # [{"tag", "ep_id", "start_step", "slot"}]
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
    seed: int = 42,
    use_4k: bool = False,
) -> dict[str, Any]:
    """Roll out `Flat_LeWM_CEM`, `ShortHops` (re-impl., k=8), and `Zoom-JEPA v2` on exact paired 75-step episodes and compose GIFs."""
    import stable_worldmodel as swm

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = ENV_CONFIGS[env_key]
    ds_root = Path(datasets_root)
    v1_dir = Path(out_root) / f"zoom_jepa_{env_key}_v1"
    gif_dir = Path(out_root) / ("gifs_v2" if use_4k else "gifs")
    gif_dir.mkdir(parents=True, exist_ok=True)

    # Load cached latents & exact saved trained weights (ZERO retraining!)
    lat_name = f"lewm_{env_key}_latents_4k.pt" if use_4k else f"{env_key}_lewm_latents.pt"
    cache = torch.load(ds_root / lat_name, map_location="cpu", weights_only=False)
    z_train = cache["z_train"].float()
    ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
    st_train = np.asarray(cache["step_train"], dtype=np.int64)
    d1_ref = float(cache["d1"])
    d_rand_ref = float(cache["d_rand"])
    D = int(z_train.shape[-1])

    if use_4k:
        ck_path = Path(out_root) / f"{env_key}_zoom_v2_4k_h75_s{seed}" / f"zoom_v2_unified_{env_key}_rl5_s{seed}.pt"
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        qm_d_rand = float(ck["qm_logs"]["qm/d_rand_mean"])
        qm = QuasimetricStepDistance(latent_dim=D, rev_leak=0.05).to(device)
        qm.load_state_dict(ck["qm_state"])
        qm.eval()
        flow = ConditionalMidpointFlow(latent_dim=D).to(device)
        flow.load_state_dict(ck["flow_state"])
        flow.eval()
        sh_proto = ShortHopsPAT006Planner(
            z_train.numpy(),
            ep_train,
            st_train,
            k_nn=8,
            cutoff_mult=2.0,
            phi_jump=2.0,
            hop_h=5,
            margin_m=2,
            horizon=5,
            veto_mode="exact_cost",
            attach_k=8,
            charge_goal_dist=True,
            device=device,
        )
    else:
        v1_ckpt = torch.load(v1_dir / "zoom_jepa_100pct.pt", map_location="cpu", weights_only=False)
        v1_sum = json.loads((v1_dir / "summary.json").read_text(encoding="utf-8"))
        qm_d_rand = float(v1_sum["train_logs_100"]["qm"]["qm/d_rand_mean"])
        qm = QuasimetricStepDistance(latent_dim=D).to(device)
        qm.load_state_dict(v1_ckpt["qm_state"])
        qm.eval()
        flow = ConditionalMidpointFlow(latent_dim=D).to(device)
        flow.load_state_dict(v1_ckpt["flow_state"])
        flow.eval()
        sh_proto = ShortHopsPAT006Planner(
            z_train.numpy(), ep_train, st_train, hop_h=5, margin_m=2, horizon=5, device=device
        )

    def _clone_sh() -> ShortHopsPAT006Planner:
        return sh_proto.clone()

    swm_cache = Path("/tmp/swm_cache")
    swm_ds_dir = swm_cache / "datasets"
    swm_ds_dir.mkdir(parents=True, exist_ok=True)
    h5_link = swm_ds_dir / spec["h5_name"]
    if not h5_link.exists():
        h5_link.symlink_to(ds_root / spec["h5_name"])

    dataset = swm.data.HDF5Dataset(
        spec["dataset_name"],
        keys_to_cache=spec["keys_to_cache"],
        cache_dir=swm_cache,
    )
    process = fit_dataset_scalers(dataset, spec["keys_to_cache"])
    transform = {
        "pixels": build_lewm_img_transform(224),
        "goal": build_lewm_img_transform(224),
    }
    lewm_model = load_official_lewm(env_key, ckpts_root, device=device)

    ep_ids = [int(s["ep_id"]) for s in episode_specs]
    st_ids = [int(s["start_step"]) for s in episode_specs]
    slots = [int(s.get("slot", i)) for i, s in enumerate(episode_specs)]

    print(f"[render:{env_key}] Rolling out 3 planners on {len(ep_ids)} paired 75-step episodes...", flush=True)
    rec_flat = _record_planner_rollouts(
        env_key=env_key,
        dataset=dataset,
        process=process,
        transform=transform,
        lewm_model=lewm_model,
        planner_factory=lambda i: FlatDirectPlanner(horizon=5),
        episodes_idx=ep_ids,
        start_steps=st_ids,
        seed=seed + 75,
        device=device,
    )
    rec_sh = _record_planner_rollouts(
        env_key=env_key,
        dataset=dataset,
        process=process,
        transform=transform,
        lewm_model=lewm_model,
        planner_factory=lambda i: _clone_sh(),
        episodes_idx=ep_ids,
        start_steps=st_ids,
        seed=seed + 75,
        device=device,
    )
    rec_zoom = _record_planner_rollouts(
        env_key=env_key,
        dataset=dataset,
        process=process,
        transform=transform,
        lewm_model=lewm_model,
        planner_factory=lambda i: ZoomJEPAPlanner(
            qm,
            flow,
            d1_ref=d1_ref,
            d_rand_ref=d_rand_ref,
            qm_d_rand=qm_d_rand,
            use_persistent_stack=True,
            use_adaptive_horizon=True,
            use_difficulty_zoom=True,
            seed=seed + slots[i],
            name="ZoomJEPA_v2",
        ),
        episodes_idx=ep_ids,
        start_steps=st_ids,
        seed=seed + 75,
        device=device,
    )

    env_label = "Push-T (swm/PushT-v1)" if env_key == "pusht" else "TwoRoom (swm/TwoRoom-v1)"
    rendered: list[dict[str, Any]] = []
    for idx, s in enumerate(episode_specs):
        tag = str(s["tag"])
        stem = f"{env_key}_ep{s['ep_id']}_{tag}"
        out_gif = gif_dir / f"{stem}.gif"
        out_png = gif_dir / f"{stem}_final.png"
        goal_img = rec_zoom["goals"][idx]
        assert goal_img is not None
        meta = _compose_side_by_side_gif(
            env_label=env_label,
            ep_id=int(s["ep_id"]),
            start_step=int(s["start_step"]),
            goal_img=goal_img,
            panels=[
                {
                    "title": "Flat LeWM + CEM",
                    "kind": "flat",
                    "frames": rec_flat["frames"][idx],
                    "hud": rec_flat["hud"][idx],
                    "success": rec_flat["successes"][idx],
                    "accent": (140, 150, 165),
                },
                {
                    "title": "ShortHops (k=8, 4k)" if use_4k else "ShortHops (PAT-006)",
                    "kind": "shorthops",
                    "frames": rec_sh["frames"][idx],
                    "hud": rec_sh["hud"][idx],
                    "success": rec_sh["successes"][idx],
                    "accent": (165, 130, 245),
                },
                {
                    "title": "Zoom-JEPA v2 (4k)" if use_4k else "Zoom-JEPA v2",
                    "kind": "zoom",
                    "frames": rec_zoom["frames"][idx],
                    "hud": rec_zoom["hud"][idx],
                    "success": rec_zoom["successes"][idx],
                    "accent": (55, 200, 245),
                },
            ],
            out_gif=out_gif,
            out_png=out_png,
            stride=2,
            fps=12,
        )
        meta["tag"] = tag
        meta["ep_id"] = int(s["ep_id"])
        meta["start_step"] = int(s["start_step"])
        meta["gif_bytes"] = out_gif.read_bytes()
        meta["png_bytes"] = out_png.read_bytes()
        rendered.append(meta)
        print(
            f"[render:{env_key}] {stem}.gif ({meta['gif_mb']} MB) outcomes={meta['outcomes']} steps={meta['steps_used']}",
            flush=True,
        )

    return {
        "env_key": env_key,
        "wall_s": round(time.perf_counter() - t0, 2),
        "rendered": rendered,
    }
