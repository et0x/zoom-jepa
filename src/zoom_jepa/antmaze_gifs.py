"""4-Panel Dual-View Live Animated Comparison GIF Renderer for Visual AntMaze (`Track W3b`).

Renders side-by-side animated GIFs comparing:
  1. Official `Flat_ant_lewm` (`H=23`, frozen flat `ant_lewm`)
  2. `ShortHops` (`PAT-006`, 500k-node test-time replay graph on frozen flat `ant_lewm`)
  3. Official `H-JEPA-3` (3-level hierarchical world model & 3-level planner)
  4. `Zoom-JEPA v3` (Ours: offline-stitched, 0-graph test time on frozen flat `ant_lewm`)

Each panel shows BOTH:
  - Top: High-contrast top-down exact `OGBAntMaze-Medium` maze map with glowing trajectory trail,
    start circle, 1.0 m goal tolerance ring + star, and live ant marker.
  - Bottom: Actual 64x64 back-facing RGB camera view (`AGENT VIEW`, 2x crisp upscale) beside
    the 64x64 target goal image (`TARGET GOAL`) that the JEPA models receive.

Hard anti-static verification ensures every frame is deep-copied (`np.ascontiguousarray(...).copy()`)
and asserts real pixel + coordinate motion across the rollout.
"""

from __future__ import annotations

from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from zoom_jepa.antmaze_runner import (
    AntMazeSubgoalSolver,
    _FastShortHopsAntPlanner,
    _load_hjepa_normalizer,
)
from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance
from zoom_jepa.planners import ZoomJEPAPlanner
from zoom_jepa.stitching import FastOfflineGraph


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: float,
    start_size: int = 13,
    min_size: int = 9,
    bold: bool = True,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Shrink font cleanly until `text` fits strictly within `max_width` pixels (zero border clipping)."""
    for sz in range(int(start_size), int(min_size) - 1, -1):
        fnt = _load_font(sz, bold=bold)
        if draw.textlength(text, font=fnt) <= max_width:
            return fnt
    return _load_font(min_size, bold=bold)


def _to_rgb_uint8(arr: Any) -> np.ndarray:
    """Safely deep-copy any `(H,W,3)` or `(3,H,W)` image buffer into contiguous uint8 RGB."""
    a = arr.detach().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr)
    while a.ndim > 3:
        a = a[-1]
    if a.ndim == 3 and a.shape[0] == 3 and a.shape[-1] != 3:
        a = np.transpose(a, (1, 2, 0))
    if a.dtype != np.uint8:
        if float(a.max()) <= 1.5:
            a = np.clip(a * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            a = np.clip(a, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(a, dtype=np.uint8).copy()


def _record_policy_rollouts(
    *,
    policy: Any,
    process: dict[str, Any],
    eval_trajs_path: Path,
    task_indices: list[int],
    eval_budget: int = 350,
    seed: int = 42,
    arm_label: str = "arm",
) -> dict[str, Any]:
    """Run exact official `swm/OGBAntMaze-v0` step loop on `task_indices` and record deep-copied frames + xy trails."""
    import stable_worldmodel as swm
    from stable_worldmodel.world import _find_env_method, _pad_loaded_eval_trajectories
    from torch.nn.attention import SDPBackend, sdpa_kernel

    t0 = time.perf_counter()
    payload = torch.load(eval_trajs_path, map_location="cpu", weights_only=False)
    all_data = payload["data"]
    columns = payload["columns"]
    ep_idx_full = payload.get("episodes_idx")
    ep_idx_full = list(ep_idx_full) if ep_idx_full is not None and len(ep_idx_full) else list(range(len(all_data)))

    sel_data = [copy.deepcopy(dict(all_data[idx])) for idx in task_indices]
    sel_data = _pad_loaded_eval_trajectories(sel_data, columns)
    n_envs = len(task_indices)

    solver = getattr(policy, "solver", None)
    for s in getattr(solver, "level_solvers", {1: solver}).values():
        if hasattr(s, "torch_gen"):
            s.torch_gen.manual_seed(seed)

    world = swm.World(
        env_name="swm/OGBAntMaze-v0",
        num_envs=n_envs,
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
    callables = [
        {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
        {"method": "set_navigation_goal", "args": {"goal_xy": {"value": "goal_xy"}}},
    ]

    try:
        world.set_policy(policy)

        init_step_per_env: dict[str, list[Any]] = defaultdict(list)
        goal_step_per_env: dict[str, list[Any]] = defaultdict(list)
        for ep in sel_data:
            for col in columns:
                if col.startswith("goal"):
                    continue
                if col.startswith("pixels"):
                    ep[col] = ep[col].permute(0, 2, 3, 1)
                if not isinstance(ep[col], (torch.Tensor, np.ndarray)):
                    continue
                init_d = ep[col][0]
                goal_d = ep[col][-1]
                if not isinstance(init_d, (np.ndarray, torch.Tensor)):
                    continue
                init_d = init_d.numpy() if isinstance(init_d, torch.Tensor) else init_d
                goal_d = goal_d.numpy() if isinstance(goal_d, torch.Tensor) else goal_d
                init_step_per_env[col].append(init_d)
                goal_step_per_env[col].append(goal_d)

        init_step = {k: np.stack(v) for k, v in copy.deepcopy(init_step_per_env).items()}
        if "step_idx" in init_step:
            init_step["dataset_step_idx"] = init_step["step_idx"].copy()
            init_step["step_idx"] = np.zeros_like(init_step["step_idx"])

        goal_step = {}
        for key, value in goal_step_per_env.items():
            gk = "goal" if key == "pixels" else f"goal_{key}"
            goal_step[gk] = np.stack(value)

        seeds_arr = init_step.get("seed")
        options = [{} for _ in range(n_envs)]
        world.reset(seed=seeds_arr, options=options)
        world._apply_xy_neutral_eval_state(init_step, goal_step, "xy_neutral", "xy_neutral")
        init_step.update(copy.deepcopy(goal_step))

        for i, env in enumerate(world.envs.unwrapped.envs):
            for spec in callables:
                method = _find_env_method(env, spec["method"])
                if method is None:
                    continue
                prepared = {
                    aname: copy.deepcopy(init_step[adata["value"]][i])
                    for aname, adata in spec.get("args", spec).items()
                    if adata["value"] in init_step
                }
                method(**prepared)
            set_goal_info = _find_env_method(env, "set_current_goal_info")
            if set_goal_info is not None:
                gi = {k: copy.deepcopy(init_step[k][i]) for k in ("goal", "goal_xy", "goal_qpos", "goal_qvel", "goal_proprio") if k in init_step}
                if gi:
                    set_goal_info(**gi)

        # Extract exact OGBench maze layout metadata for pixel-accurate top-down map
        raw_env = world.envs.unwrapped.envs[0].unwrapped
        if not hasattr(raw_env, "maze_map") and hasattr(raw_env, "env"):
            raw_env = raw_env.env
        maze_map = np.asarray(raw_env.maze_map, dtype=np.int32).copy()
        H_m, W_m = maze_map.shape
        maze_unit = float(getattr(raw_env, "_maze_unit", 4.0))
        offset_x = float(getattr(raw_env, "_offset_x", 4.0))
        offset_y = float(getattr(raw_env, "_offset_y", 4.0))
        goal_tol = float(getattr(raw_env, "_goal_tol", 1.0))
        cell_xy = np.zeros((H_m, W_m, 2), dtype=np.float32)
        for ri in range(H_m):
            for cj in range(W_m):
                cell_xy[ri, cj, 0] = cj * maze_unit - offset_x
                cell_xy[ri, cj, 1] = ri * maze_unit - offset_y

        shape_prefix = world.infos["pixels"].shape[:2]
        init_b = {k: np.broadcast_to(v[:, None, ...], shape_prefix + v.shape[1:]) for k, v in init_step.items()}
        goal_b = {k: np.broadcast_to(v[:, None, ...], shape_prefix + v.shape[1:]) for k, v in goal_step.items()}
        world.infos.update(copy.deepcopy(init_b))
        world.infos.update(copy.deepcopy(goal_b))

        goal_rgbs = [_to_rgb_uint8(goal_b["goal"][i, -1]) for i in range(n_envs)]
        goal_xys = [np.asarray(goal_b["goal_xy"][i, -1], dtype=np.float32).copy() for i in range(n_envs)]

        frames_per_env: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        xys_per_env: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        solved_step = np.full(n_envs, -1, dtype=np.int32)

        def _capture_step() -> None:
            px_all = world.infos["pixels"]
            xy_all = world.infos["xy"]
            for i in range(n_envs):
                if solved_step[i] >= 0 and len(frames_per_env[i]) > 0:
                    frames_per_env[i].append(frames_per_env[i][-1].copy())
                    xys_per_env[i].append(xys_per_env[i][-1].copy())
                else:
                    frames_per_env[i].append(_to_rgb_uint8(px_all[i, -1]))
                    xys_per_env[i].append(np.asarray(xy_all[i, -1], dtype=np.float32).copy())

        _capture_step()

        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            for step in range(eval_budget):
                world.infos.update(copy.deepcopy(goal_b))
                world.step()
                newly = np.logical_and(world.terminateds, solved_step < 0)
                if newly.any():
                    # Capture exact goal-reaching frame BEFORE freezing on subsequent steps!
                    px_all = world.infos["pixels"]
                    xy_all = world.infos["xy"]
                    for i in np.nonzero(newly)[0]:
                        frames_per_env[i].append(_to_rgb_uint8(px_all[i, -1]))
                        xys_per_env[i].append(np.asarray(xy_all[i, -1], dtype=np.float32).copy())
                        solved_step[i] = step + 1
                    for i in range(n_envs):
                        if not newly[i]:
                            if solved_step[i] >= 0:
                                frames_per_env[i].append(frames_per_env[i][-1].copy())
                                xys_per_env[i].append(xys_per_env[i][-1].copy())
                            else:
                                frames_per_env[i].append(_to_rgb_uint8(px_all[i, -1]))
                                xys_per_env[i].append(np.asarray(xy_all[i, -1], dtype=np.float32).copy())
                else:
                    _capture_step()
                world.envs.unwrapped._autoreset_envs = np.zeros((n_envs,))
    finally:
        world.close()

    # Hard anti-static pixel + physical motion verification
    motion_stats = []
    for i in range(n_envs):
        fr = frames_per_env[i]
        xys = np.stack(xys_per_env[i], axis=0)
        mid = len(fr) // 2
        px_diff = float(np.mean(np.abs(fr[mid].astype(np.float32) - fr[0].astype(np.float32))))
        xy_disp = float(np.linalg.norm(xys - xys[0:1], axis=-1).max())
        assert px_diff > 0.5, f"[{arm_label}] task={task_indices[i]} STATIC camera frames detected (diff={px_diff})!"
        assert xy_disp > 0.15, f"[{arm_label}] task={task_indices[i]} STATIC ant xy detected (disp={xy_disp})!"
        motion_stats.append(
            {
                "task_idx": int(task_indices[i]),
                "solved": bool(solved_step[i] >= 0),
                "solved_step": int(solved_step[i]) if solved_step[i] >= 0 else None,
                "px_diff_mid": round(px_diff, 2),
                "max_xy_disp_m": round(xy_disp, 2),
                "final_dist_m": round(float(np.linalg.norm(xys[-1] - goal_xys[i])), 2),
            }
        )

    print(f"[gifs:{arm_label}] recorded {n_envs} tasks in {time.perf_counter() - t0:.1f}s -> {motion_stats}", flush=True)
    return {
        "arm_label": arm_label,
        "frames": frames_per_env,
        "xys": [np.stack(x, axis=0) for x in xys_per_env],
        "goal_rgbs": goal_rgbs,
        "goal_xys": goal_xys,
        "solved_step": solved_step.tolist(),
        "maze_map": maze_map,
        "cell_xy": cell_xy,
        "maze_unit": maze_unit,
        "goal_tol": goal_tol,
        "motion_stats": motion_stats,
    }


def _build_maze_base_canvas(
    maze_map: np.ndarray,
    cell_xy: np.ndarray,
    maze_unit: float,
    size: int = 256,
    pad: int = 12,
) -> tuple[Image.Image, Any]:
    """Pre-render crisp architectural dark-slate top-down AntMaze background + world-to-pixel mapper."""
    H_m, W_m = maze_map.shape
    half = 0.5 * maze_unit
    x_min = float(cell_xy[:, :, 0].min()) - half
    x_max = float(cell_xy[:, :, 0].max()) + half
    y_min = float(cell_xy[:, :, 1].min()) - half
    y_max = float(cell_xy[:, :, 1].max()) + half
    span = max(x_max - x_min, y_max - y_min, 1e-6)
    usable = float(size - 2 * pad)
    scale = usable / span
    ox = pad + 0.5 * (usable - (x_max - x_min) * scale)
    oy = pad + 0.5 * (usable - (y_max - y_min) * scale)

    def xy_to_px(xy: np.ndarray | tuple[float, float]) -> tuple[float, float]:
        px = ox + (float(xy[0]) - x_min) * scale
        py = size - (oy + (float(xy[1]) - y_min) * scale)
        return px, py

    img = Image.new("RGB", (size, size), (15, 20, 30))
    draw = ImageDraw.Draw(img)

    for ri in range(H_m):
        for cj in range(W_m):
            cx, cy = float(cell_xy[ri, cj, 0]), float(cell_xy[ri, cj, 1])
            x0, y1 = xy_to_px((cx - half, cy - half))
            x1, y0 = xy_to_px((cx + half, cy + half))
            box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            if int(maze_map[ri, cj]) == 1:
                # Raised architectural wall block
                draw.rectangle(box, fill=(52, 65, 86), outline=(74, 91, 118), width=1)
            else:
                # Open navigable corridor tile
                draw.rectangle(box, fill=(22, 29, 43), outline=(30, 39, 56), width=1)

    return img, (xy_to_px, scale)


def _draw_star(draw: ImageDraw.ImageDraw, cx: float, cy: float, r_out: float, r_in: float, fill: tuple[int, int, int]) -> None:
    pts = []
    for k in range(10):
        ang = -math.pi / 2.0 + k * math.pi / 5.0
        r = r_out if k % 2 == 0 else r_in
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=fill, outline=(255, 255, 255))


def compose_4panel_antmaze_gif(
    *,
    task_idx: int,
    slot_idx: int,
    panel_records: list[dict[str, Any]],
    out_gif: Path,
    out_final_png: Path,
    stride: int = 3,
    fps: int = 14,
) -> dict[str, Any]:
    """Compose a crisp 4-panel dual-view animated GIF + final PNG for one AntMaze showcase task."""
    meta0 = panel_records[0]
    maze_size = 256
    cam_size = 124
    panel_w = 268
    header_h = 44
    panel_top_h = 44
    cam_label_h = 18
    panel_h = panel_top_h + maze_size + 8 + cam_label_h + cam_size + 10
    gap = 12
    W_tot = 4 * panel_w + 5 * gap
    H_tot = header_h + panel_h + gap

    maze_bg, (xy_to_px, px_scale) = _build_maze_base_canvas(
        meta0["maze_map"], meta0["cell_xy"], meta0["maze_unit"], size=maze_size
    )
    goal_tol_px = max(4.0, float(meta0["goal_tol"]) * px_scale)

    font_title = _load_font(17, bold=True)
    font_sub = _load_font(12, bold=False)
    font_panel = _load_font(14, bold=True)
    font_badge = _load_font(12, bold=True)
    font_tiny = _load_font(11, bold=True)

    palette = [
        ((239, 68, 68), "Flat LeWM (H=23)"),
        ((245, 158, 11), "ShortHops-Adapt (k=8, 500k)"),
        ((168, 85, 247), "H-JEPA-3 (3-Level)"),
        ((16, 185, 129), "Zoom-JEPA v3 (0-Graph)"),
    ]

    T_max = max(len(r["frames"][slot_idx]) for r in panel_records)
    step_list = list(range(0, T_max, stride))
    if step_list[-1] != T_max - 1:
        step_list.append(T_max - 1)

    # Pre-upscale static goal image per panel
    goal_imgs = [
        Image.fromarray(r["goal_rgbs"][slot_idx]).resize((cam_size, cam_size), Image.Resampling.NEAREST)
        for r in panel_records
    ]

    gif_frames: list[np.ndarray] = []
    for t in step_list:
        canvas = Image.new("RGB", (W_tot, H_tot), (10, 14, 22))
        draw = ImageDraw.Draw(canvas)

        # Global header banner
        draw.rectangle([0, 0, W_tot, header_h], fill=(17, 24, 39))
        draw.text(
            (gap, 8),
            f"Visual AntMaze-Medium  ·  Official Task #{task_idx:02d}  (350-Step Budget)",
            fill=(241, 245, 249),
            font=font_title,
        )
        draw.text(
            (W_tot - 175, 12),
            f"Step {min(t, T_max - 1):03d} / {T_max - 1}",
            fill=(148, 163, 184),
            font=font_panel,
        )

        for p_idx, (rec, (accent, label)) in enumerate(zip(panel_records, palette)):
            px0 = gap + p_idx * (panel_w + gap)
            py0 = header_h + 4
            # Panel card background
            solved_at = rec["solved_step"][slot_idx]
            is_solved_now = solved_at >= 0 and t >= solved_at
            is_failed_end = solved_at < 0 and t >= T_max - 1
            border_col = (16, 185, 129) if is_solved_now else ((220, 38, 38) if is_failed_end else (51, 65, 85))
            draw.rounded_rectangle(
                [px0, py0, px0 + panel_w, py0 + panel_h],
                radius=8,
                fill=(18, 25, 38),
                outline=border_col,
                width=2 if (is_solved_now or p_idx == 3) else 1,
            )

            # Panel title + live status line
            xys = rec["xys"][slot_idx]
            t_clamped = min(t, len(xys) - 1)
            cur_xy = xys[t_clamped]
            g_xy = rec["goal_xys"][slot_idx]
            dist_m = float(np.linalg.norm(cur_xy - g_xy))

            lbl_font = _fit_font(draw, label, panel_w - 20, start_size=14, min_size=10, bold=True)
            draw.text((px0 + 10, py0 + 6), label, fill=accent, font=lbl_font)
            if is_solved_now:
                status_txt = f"SOLVED @ step {solved_at}!"
                status_col = (52, 211, 153)
            elif is_failed_end:
                status_txt = f"TIMEOUT  (dist {dist_m:.1f} m)"
                status_col = (248, 113, 113)
            else:
                status_txt = f"dist to goal: {dist_m:.1f} m"
                status_col = (148, 163, 184)
            draw.text((px0 + 10, py0 + 25), status_txt, fill=status_col, font=font_badge)

            # Top-down Maze Map with live glowing trail
            map_img = maze_bg.copy()
            md = ImageDraw.Draw(map_img)
            sx, sy = xy_to_px(xys[0])
            gx, gy = xy_to_px(g_xy)

            # Goal tolerance circle + star
            ring_col = (52, 211, 153) if is_solved_now else (250, 204, 21)
            md.ellipse(
                [gx - goal_tol_px, gy - goal_tol_px, gx + goal_tol_px, gy + goal_tol_px],
                outline=ring_col,
                width=2,
            )
            _draw_star(md, gx, gy, r_out=7.5, r_in=3.4, fill=ring_col)

            # Trajectory breadcrumb path up to t_clamped
            if t_clamped >= 1:
                pts = [xy_to_px(xys[k]) for k in range(0, t_clamped + 1, 2)]
                pts.append(xy_to_px(cur_xy))
                if len(pts) >= 2:
                    md.line(pts, fill=accent, width=3)

            # Start marker ('S')
            md.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(226, 232, 240), outline=(15, 23, 42), width=1)

            # Live ant marker
            ax, ay = xy_to_px(cur_xy)
            md.ellipse([ax - 6, ay - 6, ax + 6, ay + 6], fill=accent, outline=(255, 255, 255), width=2)

            map_x = px0 + (panel_w - maze_size) // 2
            map_y = py0 + panel_top_h
            canvas.paste(map_img, (map_x, map_y))

            # Bottom dual camera strip: AGENT VIEW (left) + TARGET GOAL (right)
            cam_y_lbl = map_y + maze_size + 6
            cam_y = cam_y_lbl + cam_label_h
            cam_x_l = px0 + 6
            cam_x_r = px0 + panel_w - cam_size - 6
            draw.text((cam_x_l + 24, cam_y_lbl), "AGENT CAM", fill=(148, 163, 184), font=font_tiny)
            draw.text((cam_x_r + 18, cam_y_lbl), "TARGET GOAL", fill=(250, 204, 21), font=font_tiny)

            fr_t = rec["frames"][slot_idx][min(t, len(rec["frames"][slot_idx]) - 1)]
            cam_pil = Image.fromarray(fr_t).resize((cam_size, cam_size), Image.Resampling.NEAREST)
            canvas.paste(cam_pil, (cam_x_l, cam_y))
            canvas.paste(goal_imgs[p_idx], (cam_x_r, cam_y))
            draw.rectangle([cam_x_l, cam_y, cam_x_l + cam_size - 1, cam_y + cam_size - 1], outline=(71, 85, 105), width=1)
            draw.rectangle([cam_x_r, cam_y, cam_x_r + cam_size - 1, cam_y + cam_size - 1], outline=(202, 138, 4), width=1)

        gif_frames.append(np.asarray(canvas, dtype=np.uint8))

    # Verify GIF frames actually animate cleanly!
    gif_diff = float(np.mean(np.abs(gif_frames[len(gif_frames) // 2].astype(np.float32) - gif_frames[0].astype(np.float32))))
    assert gif_diff > 0.5, f"Composed GIF for task {task_idx} appears static (diff={gif_diff})!"

    # Add 14-frame end-state hold so viewers can read the final outcomes cleanly
    final_frame = gif_frames[-1]
    Image.fromarray(final_frame).save(out_final_png)
    out_frames = gif_frames + [final_frame] * 14
    imageio.mimsave(out_gif, out_frames, fps=fps, loop=0)

    return {
        "task_idx": int(task_idx),
        "gif_name": out_gif.name,
        "final_png_name": out_final_png.name,
        "n_frames": len(out_frames),
        "gif_mid_pixel_diff": round(gif_diff, 2),
        "outcomes": {
            palette[i][1]: {
                "solved": bool(panel_records[i]["solved_step"][slot_idx] >= 0),
                "solved_step": int(panel_records[i]["solved_step"][slot_idx])
                if panel_records[i]["solved_step"][slot_idx] >= 0
                else None,
            }
            for i in range(4)
        },
    }


def render_antmaze_comparison_gifs(
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    results_root: str | Path,
    task_indices: list[int],
    seed: int = 42,
    eval_budget: int = 350,
    gif_subdir: str = "gifs",
    device: str = "cuda",
) -> dict[str, Any]:
    """Record 4 arms on `task_indices` (reusing cached seed-42 weights!) and compose 4-panel animated GIFs."""
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from torchvision.transforms import v2 as transforms
    from data import IMAGENET_STATS  # type: ignore
    from eval_config_utils import _build_policy_plan_config  # type: ignore
    from hierarchical_solver import build_hierarchical_solver  # type: ignore

    t0 = time.perf_counter()
    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    res_root = Path(results_root)
    gif_dir = res_root / gif_subdir
    gif_dir.mkdir(parents=True, exist_ok=True)
    eval_trajs = ds_root / "eval_trajs/ant/expert_grid_d3_n50.pt"
    n_tasks = len(task_indices)

    img_tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**IMAGENET_STATS),
            transforms.Resize(size=64),
        ]
    )
    transform = {"pixels": img_tf, "goal": img_tf}

    # Load frozen flat `ant_lewm` ONCE for arms 1, 2, 4
    lewm_dir = ck_root / f"ant/ant_lewm/seed{seed}"
    lewm_model = torch.load(lewm_dir / "ant_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
    lewm_model.requires_grad_(False)
    lewm_l1 = lewm_model.get_level(1)
    lewm_l1.planning_context = 1
    lewm_proc = _load_hjepa_normalizer(lewm_dir)

    # 1) Official Flat LeWM (H=23)
    s_flat = swm.solver.GradientSolver(
        model=lewm_l1,
        n_steps=90,
        batch_size=n_tasks,
        var_scale=1.0,
        num_samples=100,
        action_noise=0.0,
        device=device,
        seed=seed,
        optimizer_cls=torch.optim.AdamW,
        optimizer_kwargs={"lr": 0.3},
    )
    pol_flat = swm.policy.WorldModelPolicy(
        solver=s_flat,
        config=swm.PlanConfig(horizon=23, receding_horizon=2, action_block=5, cost_last_n=2),
        process=lewm_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_flat = _record_policy_rollouts(
        policy=pol_flat, process=lewm_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=seed, arm_label="Flat_LeWM"
    )

    # 2) ShortHops PAT-006 (500k nodes on frozen flat `ant_lewm`)
    cache = torch.load(ds_root / f"ant_lewm_s{seed}_latents.pt", map_location="cpu", weights_only=False)
    z_train = cache["z_train"]
    ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
    st_train = np.asarray(cache["step_train"], dtype=np.int64)
    diag = cache["diag"]
    n_keep_eps = max(500, 500_000 // 81)
    keep_eps = np.sort(np.random.default_rng(seed).choice(int(cache["n_train_eps"]), size=n_keep_eps, replace=False))
    keep_mask = np.isin(ep_train, keep_eps)
    graph = FastOfflineGraph(z_train[keep_mask], ep_train[keep_mask], st_train[keep_mask], k_nn=8, phi_jump=2.0, cutoff_mult=2.0, chunk_size=1024, device=device)

    inner_sh = swm.solver.GradientSolver(
        model=lewm_l1, n_steps=90, batch_size=n_tasks, var_scale=1.0, num_samples=100, action_noise=0.0,
        device=device, seed=seed, optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.06},
    )
    wrap_sh = AntMazeSubgoalSolver(
        hjepa_model=lewm_model,
        inner_solver=inner_sh,
        planner_factory=lambda i: _FastShortHopsAntPlanner(
            graph, hop_h=4, margin_m=2, horizon=4, veto_mode="none", attach_k=8, charge_goal_dist=True, device=device
        ),
        goal_level=1,
        fixed_horizon=4,
        device=device,
    )
    pol_sh = swm.policy.WorldModelPolicy(
        solver=wrap_sh,
        config=swm.PlanConfig(horizon=4, receding_horizon=2, action_block=5, cost_last_n=2),
        process=lewm_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_sh = _record_policy_rollouts(
        policy=pol_sh, process=lewm_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=seed, arm_label="ShortHops"
    )
    del graph
    torch.cuda.empty_cache()

    # 3) Official H-JEPA-3 (3-Level)
    hj_dir = ck_root / f"ant/ant_hjepa_l3/seed{seed}"
    hj_model = torch.load(hj_dir / "ant_hjepa_l3_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
    hj_model.requires_grad_(False)
    for lv in range(1, hj_model.num_levels + 1):
        hj_model.get_level(lv).planning_context = 1
    hj_proc = _load_hjepa_normalizer(hj_dir)
    cfg_hj = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/ant_l3.yaml")
    cfg_hj.seed = seed
    for lv in (1, 2, 3):
        cfg_hj.solver.solvers[f"level{lv}"].batch_size = n_tasks
    pol_hj = swm.policy.WorldModelPolicy(
        solver=build_hierarchical_solver(cfg_hj, hj_model),
        config=_build_policy_plan_config(cfg_hj),
        process=hj_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_hj = _record_policy_rollouts(
        policy=pol_hj, process=hj_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=seed, arm_label="H_JEPA_L3"
    )
    del hj_model
    torch.cuda.empty_cache()

    # 4) Zoom-JEPA v3 (Ours, cached trained weights — zero graph, zero retraining!)
    w_path = res_root / f"antmaze_zoom_v3_on_lewm_s{seed}/zoom_v3_weights.pt"
    ck = torch.load(w_path, map_location="cpu", weights_only=False)
    d_lat = int(z_train.shape[-1])
    qm = QuasimetricStepDistance(
        latent_dim=d_lat, hidden_dim=int(ck.get("qm_hidden", 512)), n_blocks=int(ck.get("qm_n_blocks", 3)),
        rev_leak=float(ck.get("qm_rev_leak", 0.05)),
    ).to(device).eval()
    qm.load_state_dict(ck["qm_state"])
    flow = ConditionalMidpointFlow(
        latent_dim=d_lat, hidden_dim=int(ck.get("flow_hidden", 512)), n_blocks=int(ck.get("flow_n_blocks", 4)),
    ).to(device).eval()
    flow.load_state_dict(ck["flow_state"])
    qm_d_rand = float(ck["qm_logs"]["qm/d_rand_mean"])

    inner_z3 = swm.solver.GradientSolver(
        model=lewm_l1, n_steps=90, batch_size=n_tasks, var_scale=1.0, num_samples=100, action_noise=0.0,
        device=device, seed=seed, optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.06},
    )
    wrap_z3 = AntMazeSubgoalSolver(
        hjepa_model=lewm_model,
        inner_solver=inner_z3,
        planner_factory=lambda i: ZoomJEPAPlanner(
            qm, flow,
            d1_ref=float(diag["d1"]), d_rand_ref=float(diag["d_rand"]), qm_d_rand=qm_d_rand,
            h_max=4.8, h_min=2.0, pop_thresh=1.6, horizon_max=4, horizon_min=4,
            max_depth=6, num_flow_samples=8, ode_steps=8,
            use_persistent_stack=True, use_adaptive_horizon=False, use_difficulty_zoom=False,
            seed=seed + i, name=f"zoom_v3_gif_{i}",
        ),
        goal_level=1,
        fixed_horizon=4,
        device=device,
    )
    pol_z3 = swm.policy.WorldModelPolicy(
        solver=wrap_z3,
        config=swm.PlanConfig(horizon=4, receding_horizon=2, action_block=5, cost_last_n=2),
        process=lewm_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_z3 = _record_policy_rollouts(
        policy=pol_z3, process=lewm_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=seed, arm_label="Zoom_JEPA_v3"
    )

    panel_records = [rec_flat, rec_sh, rec_hj, rec_z3]
    rendered = []
    for slot_i, t_idx in enumerate(task_indices):
        out_gif = gif_dir / f"antmaze_task{t_idx:02d}_4panel.gif"
        out_png = gif_dir / f"antmaze_task{t_idx:02d}_4panel_final.png"
        info = compose_4panel_antmaze_gif(
            task_idx=t_idx,
            slot_idx=slot_i,
            panel_records=panel_records,
            out_gif=out_gif,
            out_final_png=out_png,
            stride=3,
            fps=14,
        )
        rendered.append(info)
        print(f"[gifs] rendered {out_gif.name} ({out_gif.stat().st_size / 1e6:.2f} MB): {info['outcomes']}", flush=True)

    manifest = {
        "seed": seed,
        "task_indices": [int(x) for x in task_indices],
        "wall_s": round(time.perf_counter() - t0, 2),
        "gifs": rendered,
    }
    (gif_dir / "gif_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
