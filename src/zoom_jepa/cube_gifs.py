"""4-Panel Live Animated 3D Robotic Manipulation GIF Renderer for `OGBench-Cube`.

Renders crisp side-by-side 224x224 3D tabletop manipulation GIFs comparing:
  1. Official `Flat_cube_lewm` (`H=4`, frozen flat `cube_lewm`)
  2. `ShortHops` (directed replay graph on frozen flat `cube_lewm`)
  3. Official `H-JEPA-4` (AMI Labs 4-level hierarchical world model & planner)
  4. `Zoom-JEPA v2` (Ours: pure neural, ZERO graph at train OR test time on frozen flat `cube_lewm`)

Each panel displays the unobstructed 224x224 live 3D robotic arm view above a clean
112x112 target goal thumbnail, with live step status and hard anti-static pixel checks.
"""

from __future__ import annotations

from collections import defaultdict
import copy
import json
from pathlib import Path
import time
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
import torch

from zoom_jepa.antmaze_gifs import _fit_font, _load_font, _to_rgb_uint8
from zoom_jepa.antmaze_runner import _FastShortHopsAntPlanner
from zoom_jepa.cube_runner import CubeSubgoalSolver, _load_cube_normalizer
from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance
from zoom_jepa.planners import ZoomJEPAPlanner
from zoom_jepa.stitching import FastOfflineGraph


def _record_cube_rollouts(
    *,
    policy: Any,
    process: dict[str, Any],
    eval_trajs_path: Path,
    task_indices: list[int],
    eval_budget: int = 30,
    seed: int = 42,
    arm_label: str = "arm",
) -> dict[str, Any]:
    """Run exact official `swm/OGBCube-v0` step loop on `task_indices` and record deep-copied 224x224 frames."""
    import stable_worldmodel as swm
    from stable_worldmodel.world import _find_env_method, _pad_loaded_eval_trajectories
    from torch.nn.attention import SDPBackend, sdpa_kernel

    t0 = time.perf_counter()
    payload = torch.load(eval_trajs_path, map_location="cpu", weights_only=False)
    all_data = payload["data"]
    columns = payload["columns"]
    sel_data = [copy.deepcopy(dict(all_data[idx])) for idx in task_indices]
    sel_data = _pad_loaded_eval_trajectories(sel_data, columns)
    n_envs = len(task_indices)

    solver = getattr(policy, "solver", None)
    for s in getattr(solver, "level_solvers", {1: solver}).values():
        if hasattr(s, "torch_gen"):
            s.torch_gen.manual_seed(seed)

    world = swm.World(
        env_name="swm/OGBCube-v0",
        num_envs=n_envs,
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
        vkey = "variation."
        var_dict = {k.removeprefix(vkey): v for k, v in init_step.items() if k.startswith(vkey)}
        if var_dict:
            for i in range(n_envs):
                options[i]["variation"] = list(var_dict.keys())
                options[i]["variation_values"] = {k: v[i] for k, v in var_dict.items()}

        world.reset(seed=seeds_arr, options=options)
        world._apply_xy_neutral_eval_state(init_step, goal_step, "dataset_full", "dataset_full")
        init_step.update(copy.deepcopy(goal_step))

        for i, env in enumerate(world.envs.unwrapped.envs):
            for spec in callables:
                method = _find_env_method(env, spec["method"])
                if method is None:
                    continue
                prepared = {}
                for aname, adata in spec.get("args", spec).items():
                    if adata.get("in_dataset", True):
                        if adata["value"] in init_step:
                            prepared[aname] = copy.deepcopy(init_step[adata["value"]][i])
                    else:
                        prepared[aname] = adata.get("value")
                method(**prepared)

        shape_prefix = world.infos["pixels"].shape[:2]
        init_b = {k: np.broadcast_to(v[:, None, ...], shape_prefix + v.shape[1:]) for k, v in init_step.items()}
        goal_b = {k: np.broadcast_to(v[:, None, ...], shape_prefix + v.shape[1:]) for k, v in goal_step.items()}
        world.infos.update(copy.deepcopy(init_b))
        world.infos.update(copy.deepcopy(goal_b))

        goal_rgbs = [_to_rgb_uint8(goal_b["goal"][i, -1]) for i in range(n_envs)]
        frames_per_env: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        solved_step = np.full(n_envs, -1, dtype=np.int32)

        for i in range(n_envs):
            frames_per_env[i].append(_to_rgb_uint8(world.infos["pixels"][i, -1]))

        with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
            for step in range(eval_budget):
                world.infos.update(copy.deepcopy(goal_b))
                world.step()
                px_all = world.infos["pixels"]
                newly = np.logical_and(world.terminateds, solved_step < 0)
                for i in range(n_envs):
                    if newly[i]:
                        frames_per_env[i].append(_to_rgb_uint8(px_all[i, -1]))
                        solved_step[i] = step + 1
                    elif solved_step[i] >= 0:
                        frames_per_env[i].append(frames_per_env[i][-1].copy())
                    else:
                        frames_per_env[i].append(_to_rgb_uint8(px_all[i, -1]))
                world.envs.unwrapped._autoreset_envs = np.zeros((n_envs,))
    finally:
        world.close()

    motion_stats = []
    for i in range(n_envs):
        fr = frames_per_env[i]
        px_diff = float(np.mean(np.abs(fr[len(fr) // 2].astype(np.float32) - fr[0].astype(np.float32))))
        assert px_diff > 0.5, f"[{arm_label}] task={task_indices[i]} STATIC frames detected (diff={px_diff})!"
        motion_stats.append(
            {
                "task_idx": int(task_indices[i]),
                "solved": bool(solved_step[i] >= 0),
                "solved_step": int(solved_step[i]) if solved_step[i] >= 0 else None,
                "px_diff_mid": round(px_diff, 2),
            }
        )
    print(f"[cube-gifs:{arm_label}] recorded {n_envs} tasks in {time.perf_counter() - t0:.1f}s -> {motion_stats}", flush=True)
    return {
        "arm_label": arm_label,
        "frames": frames_per_env,
        "goal_rgbs": goal_rgbs,
        "solved_step": solved_step.tolist(),
        "motion_stats": motion_stats,
    }


def compose_4panel_cube_gif(
    *,
    task_idx: int,
    slot_idx: int,
    panel_records: list[dict[str, Any]],
    out_gif: Path,
    out_final_png: Path,
    fps: int = 6,
) -> dict[str, Any]:
    """Compose crisp 4-panel HD 3D robotic manipulation GIF + final PNG for one `OGBench-Cube` task."""
    cam_size = 224
    goal_size = 112
    panel_w = 244
    header_h = 44
    panel_top_h = 44
    goal_lbl_h = 18
    panel_h = panel_top_h + cam_size + 8 + goal_lbl_h + goal_size + 10
    gap = 12
    W_tot = 4 * panel_w + 5 * gap
    H_tot = header_h + panel_h + gap

    font_title = _load_font(16, bold=True)
    font_panel = _load_font(13, bold=True)
    font_badge = _load_font(12, bold=True)
    font_tiny = _load_font(11, bold=True)

    palette = [
        ((239, 68, 68), "Flat LeWM (H=4)"),
        ((245, 158, 11), "ShortHops-Adapt (k=8, 402k)"),
        ((168, 85, 247), "H-JEPA-4 (4-Level)"),
        ((16, 185, 129), "Zoom-JEPA v2 (0-Graph)"),
    ]

    T_max = max(len(r["frames"][slot_idx]) for r in panel_records)
    goal_imgs = [
        Image.fromarray(r["goal_rgbs"][slot_idx]).resize((goal_size, goal_size), Image.Resampling.BILINEAR)
        for r in panel_records
    ]

    gif_frames: list[np.ndarray] = []
    for t in range(T_max):
        canvas = Image.new("RGB", (W_tot, H_tot), (10, 14, 22))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, W_tot, header_h], fill=(17, 24, 39))
        draw.text(
            (gap, 10),
            f"OGBench-Cube 3D Manipulation  ·  Official Task #{task_idx:02d}  (30-Step Budget)",
            fill=(241, 245, 249),
            font=font_title,
        )
        draw.text((W_tot - 135, 12), f"Step {t:02d} / {T_max - 1}", fill=(148, 163, 184), font=font_panel)

        for p_idx, (rec, (accent, label)) in enumerate(zip(panel_records, palette)):
            px0 = gap + p_idx * (panel_w + gap)
            py0 = header_h + 4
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

            lbl_font = _fit_font(draw, label, panel_w - 20, start_size=13, min_size=10, bold=True)
            draw.text((px0 + 10, py0 + 6), label, fill=accent, font=lbl_font)
            if is_solved_now:
                status_txt, status_col = f"SOLVED @ step {solved_at}!", (52, 211, 153)
            elif is_failed_end:
                status_txt, status_col = "TIMEOUT (30 steps)", (248, 113, 113)
            else:
                status_txt, status_col = f"manipulating... (t={t:02d})", (148, 163, 184)
            draw.text((px0 + 10, py0 + 25), status_txt, fill=status_col, font=font_badge)

            cam_x = px0 + (panel_w - cam_size) // 2
            cam_y = py0 + panel_top_h
            fr_t = rec["frames"][slot_idx][min(t, len(rec["frames"][slot_idx]) - 1)]
            cam_pil = Image.fromarray(fr_t).resize((cam_size, cam_size), Image.Resampling.BILINEAR)
            canvas.paste(cam_pil, (cam_x, cam_y))
            draw.rectangle([cam_x, cam_y, cam_x + cam_size - 1, cam_y + cam_size - 1], outline=border_col, width=1)

            g_lbl_y = cam_y + cam_size + 6
            g_y = g_lbl_y + goal_lbl_h
            g_x = px0 + (panel_w - goal_size) // 2
            draw.text((g_x + 14, g_lbl_y), "TARGET GOAL", fill=(250, 204, 21), font=font_tiny)
            canvas.paste(goal_imgs[p_idx], (g_x, g_y))
            draw.rectangle([g_x, g_y, g_x + goal_size - 1, g_y + goal_size - 1], outline=(202, 138, 4), width=1)

        gif_frames.append(np.asarray(canvas, dtype=np.uint8))

    gif_diff = float(np.mean(np.abs(gif_frames[len(gif_frames) // 2].astype(np.float32) - gif_frames[0].astype(np.float32))))
    assert gif_diff > 0.5, f"Composed Cube GIF for task {task_idx} appears static (diff={gif_diff})!"

    final_frame = gif_frames[-1]
    Image.fromarray(final_frame).save(out_final_png)
    out_frames = gif_frames + [final_frame] * 12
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


def render_cube_comparison_gifs(
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    results_root: str | Path,
    task_indices: list[int],
    seed: int = 42,
    eval_budget: int = 30,
    zoom_receding_horizon: int = 2,
    zoom_adaptive: bool = False,
    gif_subdir: str = "gifs",
    eval_seed: int | None = None,
    render_tasks: list[int] | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Record 4 arms side-by-side on `OGBench-Cube` showcase tasks and compose 4-panel animated GIFs."""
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

    lewm_dir = ck_root / f"cube/cube_lewm/seed{seed}"
    lewm_model = torch.load(lewm_dir / "cube_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
    lewm_model.requires_grad_(False)
    lewm_model.interpolate_pos_encoding = True
    lewm_l1 = lewm_model.get_level(1)
    lewm_l1.planning_context = 1
    lewm_proc = _load_cube_normalizer(lewm_dir)

    run_seed = int(seed if eval_seed is None else eval_seed)
    # 1) Official Flat LeWM (H=4)
    pol_flat = swm.policy.WorldModelPolicy(
        solver=swm.solver.GradientSolver(
            model=lewm_l1, n_steps=90, batch_size=1, var_scale=1.0, num_samples=800, action_noise=0.0,
            device=device, seed=run_seed, optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.05},
        ),
        config=swm.PlanConfig(horizon=4, receding_horizon=2, action_block=5, cost_last_n=2),
        process=lewm_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_flat = _record_cube_rollouts(
        policy=pol_flat, process=lewm_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=run_seed, arm_label="Flat_LeWM"
    )

    # 2) ShortHops (directed on frozen flat `cube_lewm`)
    cache = torch.load(ds_root / f"cube_lewm_s{seed}_latents.pt", map_location="cpu", weights_only=False)
    z_train = cache["z_train"]
    ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
    st_train = np.asarray(cache["step_train"], dtype=np.int64)
    diag = cache["diag"]
    graph = FastOfflineGraph(z_train, ep_train, st_train, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, chunk_size=1024, device=device)

    wrap_sh = CubeSubgoalSolver(
        hjepa_model=lewm_model,
        inner_solver=swm.solver.GradientSolver(
            model=lewm_l1, n_steps=90, batch_size=1, var_scale=1.0, num_samples=400, action_noise=0.0,
            device=device, seed=run_seed, optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.1},
        ),
        planner_factory=lambda i: _FastShortHopsAntPlanner(
            graph, hop_h=2, margin_m=1, horizon=2, veto_mode="none", attach_k=8, charge_goal_dist=True, device=device
        ),
        fixed_horizon=2,
        receding_horizon=2,
        device=device,
    )
    pol_sh = swm.policy.WorldModelPolicy(
        solver=wrap_sh,
        config=swm.PlanConfig(horizon=2, receding_horizon=2, action_block=5, cost_last_n=2),
        process=lewm_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_sh = _record_cube_rollouts(
        policy=pol_sh, process=lewm_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=run_seed, arm_label="ShortHops"
    )
    del graph
    torch.cuda.empty_cache()

    # 3) Official H-JEPA-4 (4-Level)
    hj_dir = ck_root / f"cube/cube_hjepa_l4/seed{seed}"
    hj_model = torch.load(hj_dir / "cube_hjepa_l4_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
    hj_model.requires_grad_(False)
    hj_model.interpolate_pos_encoding = True
    for lv in range(1, hj_model.num_levels + 1):
        hj_model.get_level(lv).planning_context = 1
    hj_proc = _load_cube_normalizer(hj_dir)
    cfg_hj = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/cube_l4.yaml")
    cfg_hj.seed = seed
    for lv in range(1, hj_model.num_levels + 1):
        cfg_hj.solver.solvers[f"level{lv}"].batch_size = 1
    pol_hj = swm.policy.WorldModelPolicy(
        solver=build_hierarchical_solver(cfg_hj, hj_model),
        config=_build_policy_plan_config(cfg_hj),
        process=hj_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_hj = _record_cube_rollouts(
        policy=pol_hj, process=hj_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=run_seed, arm_label="H_JEPA_L4"
    )
    del hj_model
    torch.cuda.empty_cache()

    # 4) Pure Neural Zero-Graph Zoom-JEPA v2 (cached weights!)
    ck = torch.load(res_root / f"cube_zoom_v2_weights_s{seed}.pt", map_location="cpu", weights_only=False)
    d_lat = int(z_train.shape[-1])
    qm = QuasimetricStepDistance(latent_dim=d_lat, hidden_dim=512, n_blocks=3, rev_leak=0.05).to(device).eval()
    qm.load_state_dict(ck["qm_state"])
    flow = ConditionalMidpointFlow(latent_dim=d_lat, hidden_dim=512, n_blocks=4).to(device).eval()
    flow.load_state_dict(ck["flow_state"])
    qm_d_rand = float(ck["qm_logs"]["qm/d_rand_mean"])
    d1_ref, d_rand_ref, sat_ratio = float(diag["d1"]), float(diag["d_rand"]), float(diag["sat_ratio"])
    h_min_cfg = 1 if (zoom_adaptive and sat_ratio < 0.5 and zoom_receding_horizon == 1) else 2

    wrap_z2 = CubeSubgoalSolver(
        hjepa_model=lewm_model,
        inner_solver=swm.solver.GradientSolver(
            model=lewm_l1, n_steps=90, batch_size=1, var_scale=1.0, num_samples=400, action_noise=0.0,
            device=device, seed=run_seed, optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.1},
        ),
        planner_factory=lambda i: ZoomJEPAPlanner(
            qm, flow,
            d1_ref=d1_ref, d_rand_ref=d_rand_ref, qm_d_rand=qm_d_rand,
            h_max=2.4, h_min=1.2, pop_thresh=1.1, horizon_max=2, horizon_min=h_min_cfg,
            max_depth=4, num_flow_samples=8, ode_steps=8,
            use_persistent_stack=True, use_adaptive_horizon=zoom_adaptive, use_difficulty_zoom=zoom_adaptive,
            seed=seed + i, name=f"cube_zoom_gif_{i}",
        ),
        fixed_horizon=2,
        receding_horizon=zoom_receding_horizon,
        enable_adaptive_horizon=zoom_adaptive,
        enable_choke_zoom=zoom_adaptive,
        device=device,
    )
    pol_z2 = swm.policy.WorldModelPolicy(
        solver=wrap_z2,
        config=swm.PlanConfig(horizon=2, receding_horizon=zoom_receding_horizon, action_block=5, cost_last_n=2),
        process=lewm_proc,
        transform=transform,
        eval_budget=eval_budget,
    )
    rec_z2 = _record_cube_rollouts(
        policy=pol_z2, process=lewm_proc, eval_trajs_path=eval_trajs, task_indices=task_indices, eval_budget=eval_budget, seed=run_seed, arm_label="Zoom_JEPA_v2"
    )

    panel_records = [rec_flat, rec_sh, rec_hj, rec_z2]
    render_set = set(int(x) for x in render_tasks) if render_tasks else None
    rendered = []
    for slot_i, t_idx in enumerate(task_indices):
        if render_set is not None and int(t_idx) not in render_set:
            continue
        out_gif = gif_dir / f"cube_task{t_idx:02d}_4panel.gif"
        out_png = gif_dir / f"cube_task{t_idx:02d}_4panel_final.png"
        info = compose_4panel_cube_gif(
            task_idx=t_idx, slot_idx=slot_i, panel_records=panel_records, out_gif=out_gif, out_final_png=out_png, fps=6
        )
        rendered.append(info)
        print(f"[cube-gifs] rendered {out_gif.name}: {info['outcomes']}", flush=True)

    manifest = {
        "seed": seed,
        "task_indices": [int(x) for x in task_indices],
        "wall_s": round(time.perf_counter() - t0, 2),
        "gifs": rendered,
    }
    (gif_dir / "gif_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
