"""Full Apples-to-Apples Track W (`H-W1`) Benchmark Runner on Official Frozen `LeWM` + `stable-worldmodel`.

Evaluates ALL 5 pre-registered arms + `25%` low-coverage stress test on EXACT PAIRED held-out test episodes
(`train_eps ∩ test_eps == ∅`) across `goal_offset ∈ {25, 50, 75}` (`eval_budget = 2 * goal_offset`):
  1. `Flat_LeWM_CEM`
  2. `ShortHops_PAT006` (exact arXiv:2612.11606 topological replay graph)
  3. `ZoomJEPA_Flow_Adaptive` (Option 2: ZERO replay graph at test time!)
  4. `ZoomJEPA_MSE_Ablation` (Ablation A: deterministic MSE midpoint)
  5. `ZoomJEPA_Fixed_NoZoom` (Ablation B: Flow midpoint, fixed H=5, no persistent stack, no difficulty zoom)
  6. `LowCov25_ShortHops_PAT006` vs `LowCov25_ZoomJEPA_Flow_Adaptive` (25% offline training episodes, 75-step!)
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch

from zoom_jepa.lewm_bridge import (
    ENV_CONFIGS,
    build_lewm_img_transform,
    fit_dataset_scalers,
    load_official_lewm,
    make_hierarchical_policy,
)
from zoom_jepa.models import (
    train_midpoint_model,
    train_quasimetric_distance,
)
from zoom_jepa.planners import (
    FlatDirectPlanner,
    ShortHopsPAT006Planner,
    ZoomJEPAPlanner,
)


def select_fresh_heldout_episodes(
    all_episode_ids: np.ndarray,
    exclude_train_eps: set[int],
    exclude_orig_test_eps: set[int],
    *,
    num_eval: int = 100,
    seed: int = 1337,
) -> np.ndarray:
    """Deterministically draw `num_eval` episode IDs strictly disjoint from BOTH train and original test episodes."""
    excluded = set(exclude_train_eps) | set(exclude_orig_test_eps)
    eligible = np.array(sorted(int(e) for e in np.unique(all_episode_ids) if int(e) not in excluded), dtype=np.int64)
    if len(eligible) < num_eval:
        raise ValueError(f"Only {len(eligible)} fresh eligible episodes available; need {num_eval}")
    rng = np.random.default_rng(int(seed))
    picked = np.sort(rng.choice(eligible, size=int(num_eval), replace=False)).astype(np.int64)
    assert set(picked.tolist()).isdisjoint(exclude_train_eps), "LEAKAGE: fresh_test overlaps train_eps!"
    assert set(picked.tolist()).isdisjoint(exclude_orig_test_eps), "LEAKAGE: fresh_test overlaps orig_test_eps!"
    return picked


def _sample_paired_eval_episodes(
    dataset: Any,
    test_eps: np.ndarray,
    *,
    max_goal_offset: int = 75,
    num_eval: int = 100,
    seed: int = 42,
) -> tuple[list[int], list[int]]:
    """Select `num_eval` strictly held-out `(episode_idx, start_step)` pairs valid for ALL horizons up to `max_goal_offset`."""
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_col = dataset.get_col_data(col_name)
    st_col = dataset.get_col_data("step_idx")

    rng = np.random.default_rng(seed)
    chosen_eps: list[int] = []
    chosen_starts: list[int] = []
    for ep_id in test_eps.tolist():
        mask = ep_col == ep_id
        steps = st_col[mask]
        if len(steps) == 0:
            continue
        ep_len = int(steps.max()) + 1
        max_start = ep_len - max_goal_offset - 1
        if max_start < 0:
            continue
        start_step = int(rng.integers(0, max_start + 1))
        chosen_eps.append(int(ep_id))
        chosen_starts.append(start_step)
        if len(chosen_eps) >= num_eval:
            break
    if len(chosen_eps) < num_eval:
        raise ValueError(f"Only found {len(chosen_eps)} valid test episodes for offset={max_goal_offset}; need {num_eval}")
    return chosen_eps, chosen_starts


def _subset_latent_episodes(
    z_all: torch.Tensor,
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    keep_eps: np.ndarray,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    keep_set = set(keep_eps.tolist())
    mask = np.array([e in keep_set for e in ep_ids.tolist()], dtype=bool)
    return z_all[mask], ep_ids[mask], step_ids[mask]


def _evaluate_arm_chunked(
    *,
    env_key: str,
    dataset: Any,
    process: dict[str, Any],
    transform: dict[str, Any],
    lewm_model: torch.nn.Module,
    planner_factory: Callable[[int], Any],
    eval_episodes: list[int],
    eval_starts: list[int],
    goal_offset: int,
    eval_budget: int,
    chunk_envs: int = 50,
    cem_batch_size: int = 25,
    cem_num_samples: int = 300,
    cem_n_steps: int = 30,
    cem_topk: int = 30,
    cem_var_scale: float = 1.0,
    receding_horizon: int = 5,
    seed: int = 42,
    video_dir: Path | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run exact `swm.World.evaluate` over paired episodes (in `chunk_envs` batches to keep RAM bounded)."""
    import stable_worldmodel as swm

    spec = ENV_CONFIGS[env_key]
    t0 = time.perf_counter()
    all_successes: list[int] = []
    agg_cem_solves = 0
    agg_extra_zoom = 0
    agg_veto = 0
    agg_depths: list[int] = []
    agg_h_eff: list[int] = []
    agg_plan_s = 0.0

    n_total = len(eval_episodes)
    for c_start in range(0, n_total, chunk_envs):
        c_end = min(n_total, c_start + chunk_envs)
        eps_chunk = eval_episodes[c_start:c_end]
        st_chunk = eval_starts[c_start:c_end]
        n_c = len(eps_chunk)

        plan_cfg = swm.PlanConfig(horizon=5, receding_horizon=int(receding_horizon), action_block=5)
        policy = make_hierarchical_policy(
            lewm_model=lewm_model,
            planner_factory=planner_factory,
            plan_config=plan_cfg,
            process=process,
            transform=transform,
            cem_num_samples=cem_num_samples,
            cem_n_steps=cem_n_steps,
            cem_topk=cem_topk,
            cem_var_scale=cem_var_scale,
            cem_batch_size=min(cem_batch_size, n_c),
            seed=seed + c_start,
            device=device,
        )

        world = swm.World(
            env_name=spec["swm_env"],
            num_envs=n_c,
            max_episode_steps=2 * eval_budget,
            image_shape=(224, 224),
        )
        world.set_policy(policy)
        vid_arg = None
        if video_dir is not None and c_start == 0:
            video_dir.mkdir(parents=True, exist_ok=True)
            vid_arg = video_dir

        metrics = world.evaluate(
            dataset=dataset,
            episodes_idx=eps_chunk,
            start_steps=st_chunk,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            callables=copy.deepcopy(spec["callables"]),
            video=vid_arg,
        )
        if hasattr(world, "close"):
            world.close()

        ep_succ = np.asarray(metrics["episode_successes"], dtype=np.int64).tolist()
        all_successes.extend(ep_succ)
        agg_cem_solves += int(policy.telemetry["cem_solves"])
        agg_extra_zoom += int(policy.telemetry["extra_zoom_solves"])
        agg_veto += int(policy.telemetry["direct_veto_count"])
        agg_depths.extend(policy.telemetry["zoom_depths"])
        agg_h_eff.extend(policy.telemetry["horizons_eff"])
        agg_plan_s += float(policy.telemetry["plan_wall_s"])

    sr = 100.0 * float(np.mean(all_successes))
    total_plan_steps = int(len(agg_depths))
    wp_triggered_steps = int(sum(1 for d in agg_depths if int(d) > 0))
    wp_used_steps = max(0, wp_triggered_steps - agg_veto)
    return {
        "success_rate_pct": round(sr, 2),
        "n_success": int(sum(all_successes)),
        "n_episodes": int(len(all_successes)),
        "episode_successes": all_successes,
        "cem_solves_per_ep": round(agg_cem_solves / max(len(all_successes), 1), 2),
        "total_plan_steps": total_plan_steps,
        "wp_triggered_steps": wp_triggered_steps,
        "wp_used_steps": wp_used_steps,
        "waypoint_trigger_rate": round(wp_triggered_steps / max(total_plan_steps, 1), 4),
        "wp_used_rate": round(wp_used_steps / max(total_plan_steps, 1), 4),
        "extra_zoom_rate": round(agg_extra_zoom / max(agg_cem_solves, 1), 4),
        "direct_veto_count": int(agg_veto),
        "direct_veto_rate": round(agg_veto / max(agg_cem_solves, 1), 4),
        "veto_rate_of_plans": round(agg_veto / max(total_plan_steps, 1), 4),
        "mean_zoom_depth": round(float(np.mean(agg_depths)), 3) if agg_depths else 0.0,
        "mean_horizon_eff": round(float(np.mean(agg_h_eff)), 3) if agg_h_eff else 5.0,
        "plan_wall_s_per_ep": round(agg_plan_s / max(len(all_successes), 1), 3),
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }


def execute_zoom_jepa_benchmark(
    job_spec: dict[str, Any],
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
) -> dict[str, Any]:
    """Run complete Track W (`H-W1`) training + paired simulator evaluation for one environment (`pusht` or `tworoom`)."""
    import stable_worldmodel as swm

    t_job = time.perf_counter()
    env_key = str(job_spec["env_key"])
    run_id = str(job_spec.get("run_id") or f"zoom_jepa_{env_key}")
    seed = int(job_spec.get("seed", 42))
    num_eval = int(job_spec.get("num_eval", 100))
    chunk_envs = int(job_spec.get("chunk_envs", 50))
    horizons = [int(h) for h in job_spec.get("goal_offsets", [25, 50, 75])]
    qm_steps = int(job_spec.get("qm_steps", 6000))
    mid_steps = int(job_spec.get("mid_steps", 8000))
    run_low_cov = bool(job_spec.get("run_low_cov_25", True))
    cem_batch_size = int(job_spec.get("cem_batch_size", 25))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    spec = ENV_CONFIGS[env_key]
    ds_root = Path(datasets_root)
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached official LeWM latents & enforce STRICT zero train/test episode leakage!
    cache_path = ds_root / f"{env_key}_lewm_latents.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    train_eps = np.asarray(cache["train_eps"], dtype=np.int64)
    test_eps = np.asarray(cache["test_eps"], dtype=np.int64)
    assert set(train_eps.tolist()).isdisjoint(set(test_eps.tolist())), "LEAKAGE: train_eps and test_eps overlap!"

    z_train = cache["z_train"].float()
    ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
    st_train = np.asarray(cache["step_train"], dtype=np.int64)
    z_test = cache["z_test"].float()
    ep_test = np.asarray(cache["ep_test"], dtype=np.int64)
    d1_ref = float(cache["d1"])
    sat_ratio = float(cache["sat_ratio"])

    val_eps_list = [z_test[ep_test == e] for e in test_eps[:64].tolist()]

    # 2. Load official HDF5Dataset + scalers + frozen official LeWM model
    # `swm.data.HDF5Dataset(name, cache_dir=...)` looks for `<cache_dir>/datasets/<name>.h5`;
    # symlink `/tmp/swm_cache/datasets/<h5_name>` -> `<ds_root>/<h5_name>` cleanly without moving `/vol` files!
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

    eval_episodes, eval_starts = _sample_paired_eval_episodes(
        dataset,
        test_eps,
        max_goal_offset=max(horizons),
        num_eval=num_eval,
        seed=seed,
    )
    # Double-check every evaluated episode is strictly NOT in train_eps!
    assert set(eval_episodes).isdisjoint(set(train_eps.tolist())), "LEAKAGE: eval_episodes intersects train_eps!"

    # 3. Train Option 2 modules strictly on `train_eps` latents (100% coverage)
    t_tr = time.perf_counter()
    print(f"[{run_id}] Training QuasimetricStepDistance ({qm_steps} steps) on {len(z_train)} train blocks...", flush=True)
    qm_100, qm_100_logs = train_quasimetric_distance(
        z_train, ep_train, st_train, z_val_eps=val_eps_list, steps=qm_steps, seed=seed, device=device
    )
    print(f"[{run_id}] Quasimetric 100% done: {qm_100_logs}", flush=True)

    print(f"[{run_id}] Training ConditionalMidpointFlow ({mid_steps} steps)...", flush=True)
    flow_100, flow_100_logs = train_midpoint_model(
        z_train, ep_train, st_train, mode="flow", steps=mid_steps, seed=seed, device=device
    )
    print(f"[{run_id}] Flow 100% done: {flow_100_logs}", flush=True)

    print(f"[{run_id}] Training DeterministicMSEMidpoint ({mid_steps} steps)...", flush=True)
    mse_100, mse_100_logs = train_midpoint_model(
        z_train, ep_train, st_train, mode="mse", steps=mid_steps, seed=seed, device=device
    )
    print(f"[{run_id}] MSE 100% done: {mse_100_logs}", flush=True)

    # Save trained Zoom-JEPA modules to Modal Volume for full reproducibility
    torch.save(
        {
            "qm_state": qm_100.state_dict(),
            "flow_state": flow_100.state_dict(),
            "mse_state": mse_100.state_dict(),
            "d1_ref": d1_ref,
            "sat_ratio": sat_ratio,
        },
        out_dir / "zoom_jepa_100pct.pt",
    )

    # Build exact PAT-006 Short Hops replay graph strictly on `train_eps` (shared across parallel env planners!)
    t_g = time.perf_counter()
    sh_attach_k = int(job_spec.get("attach_k", 8))
    sh_charge_gd = bool(job_spec.get("charge_goal_dist", True))
    pat006_proto = ShortHopsPAT006Planner(
        z_train.numpy(),
        ep_train,
        st_train,
        hop_h=5,
        margin_m=2,
        horizon=5,
        attach_k=sh_attach_k,
        charge_goal_dist=sh_charge_gd,
        device=device,
    )
    graph_build_s = round(time.perf_counter() - t_g, 2)
    train_wall_s = round(time.perf_counter() - t_tr, 2)
    print(
        f"[{run_id}] PAT-006 graph built in {graph_build_s}s "
        f"(nodes={pat006_proto.graph.n_nodes}, sat={pat006_proto.sat_ratio:.3f}, veto={pat006_proto.veto_allowed})",
        flush=True,
    )

    def _clone_pat006(proto: ShortHopsPAT006Planner) -> ShortHopsPAT006Planner:
        return proto.clone()

    arm_factories_100: dict[str, Callable[[int], Any]] = {
        "Flat_LeWM_CEM": lambda i: FlatDirectPlanner(horizon=5),
        "ShortHops_PAT006": lambda i: _clone_pat006(pat006_proto),
        "ZoomJEPA_Flow_Adaptive": lambda i: ZoomJEPAPlanner(
            qm_100,
            flow_100,
            d1_ref=d1_ref,
            use_persistent_stack=True,
            use_adaptive_horizon=True,
            use_difficulty_zoom=True,
            seed=seed + i,
            name="ZoomJEPA_Flow_Adaptive",
        ),
        "ZoomJEPA_MSE_Ablation": lambda i: ZoomJEPAPlanner(
            qm_100,
            mse_100,
            d1_ref=d1_ref,
            use_persistent_stack=True,
            use_adaptive_horizon=True,
            use_difficulty_zoom=True,
            seed=seed + i,
            name="ZoomJEPA_MSE_Ablation",
        ),
        "ZoomJEPA_Fixed_NoZoom": lambda i: ZoomJEPAPlanner(
            qm_100,
            flow_100,
            d1_ref=d1_ref,
            use_persistent_stack=False,
            use_adaptive_horizon=False,
            use_difficulty_zoom=False,
            seed=seed + i,
            name="ZoomJEPA_Fixed_NoZoom",
        ),
    }

    # 4. Run ALL 5 arms on exact paired held-out episodes across goal_offsets = [25, 50, 75]
    results_100: dict[str, dict[str, Any]] = {}
    for arm_name, factory in arm_factories_100.items():
        results_100[arm_name] = {}
        for go in horizons:
            eb = 2 * go  # 25->50, 50->100, 75->150 (exact LeWM / Short Hops protocol!)
            print(f"[{run_id}] Eval {arm_name} | goal_offset={go}, budget={eb}, n={num_eval}...", flush=True)
            res = _evaluate_arm_chunked(
                env_key=env_key,
                dataset=dataset,
                process=process,
                transform=transform,
                lewm_model=lewm_model,
                planner_factory=factory,
                eval_episodes=eval_episodes,
                eval_starts=eval_starts,
                goal_offset=go,
                eval_budget=eb,
                chunk_envs=chunk_envs,
                cem_batch_size=cem_batch_size,
                seed=seed + go,
                device=device,
            )
            results_100[arm_name][f"h{go}"] = res
            print(
                f"  -> {arm_name} h={go}: SR={res['success_rate_pct']:.2f}% ({res['n_success']}/{res['n_episodes']}) "
                f"solves/ep={res['cem_solves_per_ep']} depth={res['mean_zoom_depth']} H_eff={res['mean_horizon_eff']} "
                f"extra_zoom={res['extra_zoom_rate']:.2%} wall={res['total_wall_s']}s",
                flush=True,
            )

    # 5. Low-Coverage Generalization Stress Test (25% of train_eps) on 75-step horizon!
    results_low_cov: dict[str, Any] = {}
    if run_low_cov and 75 in horizons:
        rng_sub = np.random.default_rng(seed + 999)
        n_sub = max(50, len(train_eps) // 4)
        sub_eps = np.sort(rng_sub.choice(train_eps, size=n_sub, replace=False))
        z_sub, ep_sub, st_sub = _subset_latent_episodes(z_train, ep_train, st_train, sub_eps)
        print(
            f"[{run_id}] Low-Coverage 25% Stress Test ({len(sub_eps)} eps, {len(z_sub)} blocks)...",
            flush=True,
        )
        qm_25, qm_25_logs = train_quasimetric_distance(
            z_sub, ep_sub, st_sub, z_val_eps=val_eps_list, steps=qm_steps, seed=seed + 25, device=device
        )
        flow_25, flow_25_logs = train_midpoint_model(
            z_sub, ep_sub, st_sub, mode="flow", steps=mid_steps, seed=seed + 25, device=device
        )
        pat006_25 = ShortHopsPAT006Planner(
            z_sub.numpy(),
            ep_sub,
            st_sub,
            hop_h=5,
            margin_m=2,
            horizon=5,
            attach_k=sh_attach_k,
            charge_goal_dist=sh_charge_gd,
            device=device,
        )
        results_low_cov["meta"] = {
            "n_train_eps_25": int(len(sub_eps)),
            "n_train_blocks_25": int(len(z_sub)),
            "qm_25_logs": qm_25_logs,
            "flow_25_logs": flow_25_logs,
        }
        for arm_name, factory in (
            ("ShortHops_PAT006_25pct", lambda i: _clone_pat006(pat006_25)),
            (
                "ZoomJEPA_Flow_Adaptive_25pct",
                lambda i: ZoomJEPAPlanner(
                    qm_25,
                    flow_25,
                    d1_ref=d1_ref,
                    use_persistent_stack=True,
                    use_adaptive_horizon=True,
                    use_difficulty_zoom=True,
                    seed=seed + 25 + i,
                    name="ZoomJEPA_Flow_Adaptive_25pct",
                ),
            ),
        ):
            res25 = _evaluate_arm_chunked(
                env_key=env_key,
                dataset=dataset,
                process=process,
                transform=transform,
                lewm_model=lewm_model,
                planner_factory=factory,
                eval_episodes=eval_episodes,
                eval_starts=eval_starts,
                goal_offset=75,
                eval_budget=150,
                chunk_envs=chunk_envs,
                cem_batch_size=cem_batch_size,
                seed=seed + 75,
                device=device,
            )
            results_low_cov[arm_name] = res25
            print(
                f"  -> {arm_name} h=75: SR={res25['success_rate_pct']:.2f}% ({res25['n_success']}/{res25['n_episodes']}) "
                f"wall={res25['total_wall_s']}s",
                flush=True,
            )

    summary = {
        "run_id": run_id,
        "env_key": env_key,
        "swm_env": spec["swm_env"],
        "seed": seed,
        "num_eval": num_eval,
        "horizons": horizons,
        "n_train_eps": int(len(train_eps)),
        "n_train_blocks": int(len(z_train)),
        "n_test_eps_pool": int(len(test_eps)),
        "d1_ref": round(d1_ref, 4),
        "sat_ratio": round(sat_ratio, 4),
        "pat006_veto_allowed": bool(pat006_proto.veto_allowed),
        "train_logs_100": {
            "qm": qm_100_logs,
            "flow": flow_100_logs,
            "mse": mse_100_logs,
            "train_wall_s": train_wall_s,
            "pat006_graph_build_s": graph_build_s,
        },
        "results_100pct": results_100,
        "results_low_cov_25pct": results_low_cov,
        "eval_episodes": eval_episodes,
        "eval_starts": eval_starts,
        "wall_s": round(time.perf_counter() - t_job, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{run_id}] COMPLETE in {summary['wall_s']}s!", flush=True)
    return summary


def execute_zoom_jepa_v2_audit(
    env_key: str,
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
    seed: int = 42,
    num_eval: int = 100,
    chunk_envs: int = 50,
    cem_batch_size: int = 25,
) -> dict[str, Any]:
    """Track W-v2 (`H-W2`): Scale-invariant `Zoom-JEPA v2` calibration on saved 100% weights + `PRO-001` ShortHops audit."""
    import stable_worldmodel as swm
    from scipy.sparse import csr_matrix
    from zoom_jepa.models import (
        ConditionalMidpointFlow,
        DeterministicMSEMidpoint,
        QuasimetricStepDistance,
    )

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = ENV_CONFIGS[env_key]
    ds_root = Path(datasets_root)
    v1_dir = Path(out_root) / f"zoom_jepa_{env_key}_v1"
    v2_dir = Path(out_root) / f"zoom_jepa_{env_key}_v2_audit"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached official LeWM latents & EXACT saved v1 trained weights (ZERO retraining!)
    cache = torch.load(ds_root / f"{env_key}_lewm_latents.pt", map_location="cpu", weights_only=False)
    train_eps = np.asarray(cache["train_eps"], dtype=np.int64)
    test_eps = np.asarray(cache["test_eps"], dtype=np.int64)
    z_train = cache["z_train"].float()
    ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
    st_train = np.asarray(cache["step_train"], dtype=np.int64)
    d1_ref = float(cache["d1"])
    d_rand_ref = float(cache["d_rand"])
    sat_ratio = float(cache["sat_ratio"])

    v1_ckpt = torch.load(v1_dir / "zoom_jepa_100pct.pt", map_location="cpu", weights_only=False)
    v1_sum = json.loads((v1_dir / "summary.json").read_text(encoding="utf-8"))
    qm_d_rand = float(v1_sum["train_logs_100"]["qm"]["qm/d_rand_mean"])

    D = int(z_train.shape[-1])
    qm_100 = QuasimetricStepDistance(latent_dim=D).to(device)
    qm_100.load_state_dict(v1_ckpt["qm_state"])
    qm_100.eval()
    flow_100 = ConditionalMidpointFlow(latent_dim=D).to(device)
    flow_100.load_state_dict(v1_ckpt["flow_state"])
    flow_100.eval()
    mse_100 = DeterministicMSEMidpoint(latent_dim=D).to(device)
    mse_100.load_state_dict(v1_ckpt["mse_state"])
    mse_100.eval()

    # 2. Load official HDF5Dataset + exact same paired test episodes from v1!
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
    eval_episodes = list(v1_sum["eval_episodes"])[:num_eval]
    eval_starts = list(v1_sum["eval_starts"])[:num_eval]
    assert set(eval_episodes).isdisjoint(set(train_eps.tolist())), "LEAKAGE!"

    results: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {
        "d1_ref": round(d1_ref, 4),
        "d_rand_ref": round(d_rand_ref, 4),
        "sat_ratio": round(sat_ratio, 4),
        "qm_d_rand": round(qm_d_rand, 4),
    }

    if env_key == "tworoom":
        # Verify H-W2 scale-invariant calibration on TwoRoom using exact already-saved v1 weights!
        arms = {
            "ZoomJEPA_v2_Stack": (
                [25, 50, 75],
                lambda i: ZoomJEPAPlanner(
                    qm_100,
                    flow_100,
                    d1_ref=d1_ref,
                    d_rand_ref=d_rand_ref,
                    qm_d_rand=qm_d_rand,
                    use_persistent_stack=True,
                    use_adaptive_horizon=True,
                    use_difficulty_zoom=True,
                    seed=seed + i,
                    name="ZoomJEPA_v2_Stack",
                ),
            ),
            "ZoomJEPA_v2_Fresh": (
                [25, 50, 75],
                lambda i: ZoomJEPAPlanner(
                    qm_100,
                    flow_100,
                    d1_ref=d1_ref,
                    d_rand_ref=d_rand_ref,
                    qm_d_rand=qm_d_rand,
                    use_persistent_stack=False,
                    use_adaptive_horizon=True,
                    use_difficulty_zoom=True,
                    seed=seed + i,
                    name="ZoomJEPA_v2_Fresh",
                ),
            ),
            "ZoomJEPA_v2_MSE": (
                [75],
                lambda i: ZoomJEPAPlanner(
                    qm_100,
                    mse_100,
                    d1_ref=d1_ref,
                    d_rand_ref=d_rand_ref,
                    qm_d_rand=qm_d_rand,
                    use_persistent_stack=False,
                    use_adaptive_horizon=True,
                    use_difficulty_zoom=True,
                    seed=seed + i,
                    name="ZoomJEPA_v2_MSE",
                ),
            ),
        }
        for arm_name, (hs, fac) in arms.items():
            results[arm_name] = {}
            for go in hs:
                res = _evaluate_arm_chunked(
                    env_key=env_key,
                    dataset=dataset,
                    process=process,
                    transform=transform,
                    lewm_model=lewm_model,
                    planner_factory=fac,
                    eval_episodes=eval_episodes,
                    eval_starts=eval_starts,
                    goal_offset=go,
                    eval_budget=2 * go,
                    chunk_envs=chunk_envs,
                    cem_batch_size=cem_batch_size,
                    seed=seed + go,
                    device=device,
                )
                results[arm_name][f"h{go}"] = res
                print(
                    f"[v2:{env_key}] {arm_name} h={go}: SR={res['success_rate_pct']:.1f}% "
                    f"solves={res['cem_solves_per_ep']} d={res['mean_zoom_depth']} H={res['mean_horizon_eff']} "
                    f"ez={res['extra_zoom_rate']*100:.1f}% wall={res['total_wall_s']}s",
                    flush=True,
                )
    else:
        # PRO-001 Fairness Audit on Push-T: check standard ShortHops graph connectivity & test beefed-up ShortHops!
        sh_std = ShortHopsPAT006Planner(
            z_train.numpy(), ep_train, st_train, k_nn=8, cutoff_mult=2.0, phi_jump=2.0, hop_h=5, margin_m=2, device=device
        )
        sh_dense = ShortHopsPAT006Planner(
            z_train.numpy(), ep_train, st_train, k_nn=16, cutoff_mult=2.5, phi_jump=2.0, hop_h=5, margin_m=2, device=device
        )
        # Symmetrize missing reverse edges while preserving EVERY original forward edge weight (1.0 stays 1.0!)
        g_t = sh_dense.graph.graph_topo.tocsr()
        rev_only = g_t.T - g_t.T.multiply(g_t > 0)
        sh_dense.graph.graph_topo = (g_t + rev_only).tocsr()

        # Measure graph reachability on held-out test episode pairs (start -> start+15 blocks)
        z_test = cache["z_test"].float().numpy()
        ep_test = np.asarray(cache["ep_test"], dtype=np.int64)
        for label, proto in (("std_k8_cut2", sh_std), ("dense_sym_k16_cut25", sh_dense)):
            reach = 0
            tot = 0
            d_rems = []
            for e_id in test_eps[:50].tolist():
                ze = z_test[ep_test == e_id]
                if len(ze) < 16:
                    continue
                u_i, _ = proto.graph.nearest_nodes(ze[0:1])
                g_i, _ = proto.graph.nearest_nodes(ze[15:16])
                dist, _ = proto.graph.reverse_dijkstra_to_goal(int(g_i[0]), topological=True)
                dv = float(dist[int(u_i[0])])
                tot += 1
                if np.isfinite(dv):
                    reach += 1
                    d_rems.append(dv)
            diagnostics[f"reachability_{label}"] = {
                "reachable_pct": round(100.0 * reach / max(tot, 1), 1),
                "median_d_rem": round(float(np.median(d_rems)), 2) if d_rems else None,
                "nn_edges": int(proto.graph.num_nn_edges),
            }

        def _clone_sh(proto: ShortHopsPAT006Planner, veto_override: bool | None = None) -> ShortHopsPAT006Planner:
            return proto.clone(veto_override=veto_override)

        arms = {
            "ShortHops_NoVeto": ([25, 50, 75], lambda i: _clone_sh(sh_std, veto_override=False)),
            "ShortHops_DenseSym_Veto": ([25, 50, 75], lambda i: _clone_sh(sh_dense, veto_override=True)),
            "ShortHops_DenseSym_NoVeto": ([75], lambda i: _clone_sh(sh_dense, veto_override=False)),
            "ZoomJEPA_v2_Verify": (
                [75],
                lambda i: ZoomJEPAPlanner(
                    qm_100,
                    flow_100,
                    d1_ref=d1_ref,
                    d_rand_ref=d_rand_ref,
                    qm_d_rand=qm_d_rand,
                    use_persistent_stack=True,
                    use_adaptive_horizon=True,
                    use_difficulty_zoom=True,
                    seed=seed + i,
                    name="ZoomJEPA_v2_Verify",
                ),
            ),
        }
        for arm_name, (hs, fac) in arms.items():
            results[arm_name] = {}
            for go in hs:
                res = _evaluate_arm_chunked(
                    env_key=env_key,
                    dataset=dataset,
                    process=process,
                    transform=transform,
                    lewm_model=lewm_model,
                    planner_factory=fac,
                    eval_episodes=eval_episodes,
                    eval_starts=eval_starts,
                    goal_offset=go,
                    eval_budget=2 * go,
                    chunk_envs=chunk_envs,
                    cem_batch_size=cem_batch_size,
                    seed=seed + go,
                    device=device,
                )
                results[arm_name][f"h{go}"] = res
                print(
                    f"[v2:{env_key}] {arm_name} h={go}: SR={res['success_rate_pct']:.1f}% "
                    f"solves={res['cem_solves_per_ep']} d={res['mean_zoom_depth']} H={res['mean_horizon_eff']} "
                    f"ez={res['extra_zoom_rate']*100:.1f}% veto={res['direct_veto_rate']*100:.1f}% wall={res['total_wall_s']}s",
                    flush=True,
                )

    out = {
        "run_id": f"zoom_jepa_{env_key}_v2_audit",
        "env_key": env_key,
        "diagnostics": diagnostics,
        "results": results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (v2_dir / "summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def execute_zoom_jepa_hardening(
    job_spec: dict[str, Any],
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
) -> dict[str, Any]:
    """Track W6 (`H-W6`): Paper Hardening on official `Push-T` & `TwoRoom` (`LeWM` + `CEMSolver`).

    Supports:
      - `ShortHops_ExactVeto`: Exact Oved & Wolf (arXiv:2612.11606) post-CEM cost veto (`cost <= d_1^2`), at RH=5 or RH=3.
      - `Flat_LeWM_CEM`: Replan-frequency parity baseline at RH=3 (matching Zoom-JEPA's adaptive replan rate!).
      - `ZoomJEPA_v2_Unified`: Unified `rev_leak=0.05` across 3 seeds (`42, 43, 44`), tested at BOTH strict `RH=5` AND adaptive `RH`!
    """
    import stable_worldmodel as swm

    t0 = time.perf_counter()
    env_key = str(job_spec["env_key"])
    arm = str(job_spec["arm"])
    run_id = str(job_spec.get("run_id") or f"harden_{env_key}_{arm}")
    seed = int(job_spec.get("seed", 42))
    horizons = [int(h) for h in job_spec.get("goal_offsets", [25, 50, 75])]
    receding_h = int(job_spec.get("receding_horizon", 5))
    num_eval = int(job_spec.get("num_eval", 100))
    chunk_envs = int(job_spec.get("chunk_envs", 50))
    cem_batch_size = int(job_spec.get("cem_batch_size", 25))
    rev_leak = float(job_spec.get("rev_leak", 0.05))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    spec = ENV_CONFIGS[env_key]
    ds_root = Path(datasets_root)
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    v1_sum = json.loads((Path(out_root) / f"zoom_jepa_{env_key}_v1" / "summary.json").read_text(encoding="utf-8"))

    latents_filename = str(job_spec.get("latents_filename") or f"{env_key}_lewm_latents.pt")
    cache = torch.load(ds_root / latents_filename, map_location="cpu", weights_only=False)
    train_eps = np.asarray(cache["train_eps"], dtype=np.int64)
    test_eps = np.asarray(cache["test_eps"], dtype=np.int64)
    z_train = cache["z_train"].float()
    ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
    st_train = np.asarray(cache["step_train"], dtype=np.int64)
    z_test = cache["z_test"].float()
    ep_test = np.asarray(cache["ep_test"], dtype=np.int64)
    d1_ref = float(cache["d1"])
    d_rand_ref = float(cache["d_rand"])
    sat_ratio = float(cache["sat_ratio"])

    orig_test_set = set(test_eps.tolist()) | set(int(e) for e in v1_sum["eval_episodes"])
    eval_from_run = job_spec.get("eval_episodes_from_run")
    if eval_from_run:
        ref_sum = json.loads((Path(out_root) / str(eval_from_run) / "summary.json").read_text(encoding="utf-8"))
        eval_episodes = list(ref_sum["fresh_eval_episodes"])[:num_eval]
        eval_starts = list(ref_sum["fresh_eval_starts"])[:num_eval]
        assert set(eval_episodes).isdisjoint(orig_test_set), "LEAKAGE: fresh eval_episodes overlaps orig_test_set!"
    else:
        eval_episodes = list(v1_sum["eval_episodes"])[:num_eval]
        eval_starts = list(v1_sum["eval_starts"])[:num_eval]
    assert set(eval_episodes).isdisjoint(set(train_eps.tolist())), "LEAKAGE: eval_episodes overlaps train_eps!"
    assert set(train_eps.tolist()).isdisjoint(orig_test_set), "LEAKAGE: train_eps overlaps orig_test_set!"

    swm_cache = Path("/tmp/swm_cache")
    swm_ds_dir = swm_cache / "datasets"
    swm_ds_dir.mkdir(parents=True, exist_ok=True)
    h5_link = swm_ds_dir / spec["h5_name"]
    if not h5_link.exists():
        h5_link.symlink_to(ds_root / spec["h5_name"])

    dataset = swm.data.HDF5Dataset(
        spec["dataset_name"], keys_to_cache=spec["keys_to_cache"], cache_dir=swm_cache
    )
    process = fit_dataset_scalers(dataset, spec["keys_to_cache"])
    transform = {"pixels": build_lewm_img_transform(224), "goal": build_lewm_img_transform(224)}
    lewm_model = load_official_lewm(env_key, ckpts_root, device=device)

    extra: dict[str, Any] = {
        "latents_filename": latents_filename,
        "n_train_eps": int(len(train_eps)),
        "n_train_blocks": int(len(z_train)),
        "n_eval_eps": int(len(eval_episodes)),
        "eval_episodes_source": str(eval_from_run) if eval_from_run else f"zoom_jepa_{env_key}_v1",
        "disjoint_from_train_verified": True,
        "disjoint_from_orig_test_verified": True,
        "d1_ref": round(d1_ref, 4),
        "d_rand_ref": round(d_rand_ref, 4),
        "sat_ratio": round(sat_ratio, 4),
        "receding_horizon": receding_h,
    }

    if arm == "FreshHeldOut_Confirm":
        # Track W7: Brand-new unseen held-out episodes strictly disjoint from BOTH train_eps AND orig test_eps!
        from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance

        fresh_seed = int(job_spec.get("fresh_split_seed", 1337))
        col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
        ep_col = np.asarray(dataset.get_col_data(col_name), dtype=np.int64)
        st_col = np.asarray(dataset.get_col_data("step_idx"), dtype=np.int64)
        max_go = max(horizons)
        # Filter to episodes long enough for max_go (`ep_len > max_go`, matching min_test_len >= 85)
        uniq_eps, inv = np.unique(ep_col, return_inverse=True)
        max_step_per_ep = np.zeros(len(uniq_eps), dtype=np.int64)
        np.maximum.at(max_step_per_ep, inv, st_col)
        long_eps = uniq_eps[(max_step_per_ep + 1) >= max(85, max_go + 1)]

        train_set = set(train_eps.tolist())
        orig_test_set = set(test_eps.tolist()) | set(int(e) for e in v1_sum["eval_episodes"])
        fresh_pool = select_fresh_heldout_episodes(
            long_eps,
            exclude_train_eps=train_set,
            exclude_orig_test_eps=orig_test_set,
            num_eval=max(num_eval + 20, num_eval),
            seed=fresh_seed,
        )
        fresh_episodes, fresh_starts = _sample_paired_eval_episodes(
            dataset,
            fresh_pool,
            max_goal_offset=max_go,
            num_eval=num_eval,
            seed=fresh_seed + 1,
        )
        assert len(fresh_episodes) == num_eval and len(set(fresh_episodes)) == num_eval
        assert set(fresh_episodes).isdisjoint(train_set), "LEAKAGE: fresh_test_eps overlaps train_eps!"
        assert set(fresh_episodes).isdisjoint(orig_test_set), "LEAKAGE: fresh_test_eps overlaps orig_test_eps!"

        arms_to_run = list(job_spec.get("fresh_arms", ["Flat_LeWM_CEM", "ShortHops_k8_Official", "ZoomJEPA_v2_Saved"]))
        zoom_seeds = [int(s) for s in job_spec.get("zoom_seeds", [42])]
        attach_k = int(job_spec.get("attach_k", 8))
        charge_goal_dist = bool(job_spec.get("charge_goal_dist", True))
        vmode = str(job_spec.get("veto_mode", "exact_cost"))

        arm_factories: dict[str, Callable[[int], Any]] = {}
        if "Flat_LeWM_CEM" in arms_to_run:
            arm_factories["Flat_LeWM_CEM"] = lambda i: FlatDirectPlanner(horizon=5)
        if "ShortHops_k8_Official" in arms_to_run:
            proto = ShortHopsPAT006Planner(
                z_train.numpy(),
                ep_train,
                st_train,
                k_nn=8,
                cutoff_mult=2.0,
                phi_jump=2.0,
                hop_h=5,
                margin_m=2,
                horizon=5,
                veto_mode=vmode,
                attach_k=attach_k,
                charge_goal_dist=charge_goal_dist,
                device=device,
            )
            extra["shorthops_veto_allowed"] = bool(proto.veto_allowed)
            extra["shorthops_attach_k"] = attach_k
            extra["shorthops_charge_goal_dist"] = charge_goal_dist
            arm_factories["ShortHops_k8_Official"] = lambda i, p=proto: p.clone()
        if "ZoomJEPA_v2_Saved" in arms_to_run:
            zoom_meta: dict[str, Any] = {}
            D = int(z_train.shape[-1])
            for zs in zoom_seeds:
                ckpt_p = (
                    Path(out_root)
                    / f"harden_{env_key}_zoom_v2_unified_s{zs}"
                    / f"zoom_v2_unified_{env_key}_rl{int(round(rev_leak * 100))}_s{zs}.pt"
                )
                assert ckpt_p.exists(), f"Missing saved unified checkpoint: {ckpt_p}"
                ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                qm_z = QuasimetricStepDistance(latent_dim=D, rev_leak=rev_leak).to(device).eval()
                qm_z.load_state_dict(ck["qm_state"])
                qm_z.requires_grad_(False)
                flow_z = ConditionalMidpointFlow(latent_dim=D).to(device).eval()
                flow_z.load_state_dict(ck["flow_state"])
                flow_z.requires_grad_(False)
                qm_d_rand_z = float(ck["qm_logs"]["qm/d_rand_mean"])
                h_max_cal = float(min(5.5, 0.55 * qm_d_rand_z))
                zoom_meta[f"s{zs}"] = {
                    "ckpt_path": str(ckpt_p),
                    "qm_d_rand_train": round(qm_d_rand_z, 4),
                    "h_max_self_cal": round(h_max_cal, 4),
                }
                arm_key = f"ZoomJEPA_v2_Unified_s{zs}"
                arm_factories[arm_key] = (
                    lambda i, q=qm_z, f=flow_z, qdr=qm_d_rand_z, zs_i=zs, ak=arm_key: ZoomJEPAPlanner(
                        q,
                        f,
                        d1_ref=d1_ref,
                        d_rand_ref=d_rand_ref,
                        qm_d_rand=qdr,
                        h_max=5.5,
                        h_min=2.2,
                        pop_thresh=1.6,
                        horizon_max=5,
                        horizon_min=2,
                        use_persistent_stack=True,
                        use_adaptive_horizon=True,
                        use_difficulty_zoom=True,
                        seed=zs_i + i,
                        name=ak,
                    )
                )
            extra["zoom_saved_checkpoints"] = zoom_meta

        fresh_results: dict[str, dict[str, Any]] = {}
        for arm_name, fac in arm_factories.items():
            fresh_results[arm_name] = {}
            for go in horizons:
                res = _evaluate_arm_chunked(
                    env_key=env_key,
                    dataset=dataset,
                    process=process,
                    transform=transform,
                    lewm_model=lewm_model,
                    planner_factory=fac,
                    eval_episodes=fresh_episodes,
                    eval_starts=fresh_starts,
                    goal_offset=go,
                    eval_budget=2 * go,
                    chunk_envs=chunk_envs,
                    cem_batch_size=cem_batch_size,
                    receding_horizon=receding_h,
                    seed=seed + go,
                    device=device,
                )
                fresh_results[arm_name][f"h{go}"] = res
                print(
                    f"[fresh:{run_id}] {arm_name} h={go}: SR={res['success_rate_pct']:.1f}% ({res['n_success']}/{res['n_episodes']}) "
                    f"wp_trig={res['waypoint_trigger_rate']*100:.1f}% wp_used={res['wp_used_rate']*100:.1f}% "
                    f"veto={res['direct_veto_rate']*100:.1f}% wall={res['total_wall_s']}s",
                    flush=True,
                )

        summary = {
            "run_id": run_id,
            "env_key": env_key,
            "arm": arm,
            "seed": seed,
            "fresh_split_seed": fresh_seed,
            "disjoint_from_train_verified": True,
            "disjoint_from_orig_test_verified": True,
            "n_train_eps": int(len(train_set)),
            "n_orig_test_eps": int(len(orig_test_set)),
            "n_fresh_eval_eps": int(len(fresh_episodes)),
            "fresh_eval_episodes": fresh_episodes,
            "fresh_eval_starts": fresh_starts,
            **extra,
            "results": fresh_results,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    if arm == "Flat_LeWM_CEM":
        factory: Callable[[int], Any] = lambda i: FlatDirectPlanner(horizon=5)
    elif arm == "ShortHops_ExactVeto":
        vmode = str(job_spec.get("veto_mode", "exact_cost"))
        attach_k = int(job_spec.get("attach_k", 8))
        charge_goal_dist = bool(job_spec.get("charge_goal_dist", True))
        hop_h = int(job_spec.get("hop_h", 5))
        margin_m = int(job_spec.get("margin_m", 2))
        proto = ShortHopsPAT006Planner(
            z_train.numpy(), ep_train, st_train, k_nn=8, cutoff_mult=2.0, phi_jump=2.0,
            hop_h=hop_h, margin_m=margin_m, horizon=5, veto_mode=vmode,
            attach_k=attach_k, charge_goal_dist=charge_goal_dist, device=device,
        )
        extra["veto_mode"] = vmode
        extra["veto_allowed"] = bool(proto.veto_allowed)
        extra["attach_k"] = attach_k
        extra["charge_goal_dist"] = charge_goal_dist
        extra["hop_h"] = hop_h
        extra["margin_m"] = margin_m
        factory = lambda i: proto.clone()
    else:
        # Unified Zoom-JEPA v2 (`rev_leak = 0.05`, single self-calibrated rule!)
        from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance

        load_ckpt_from_run = job_spec.get("load_ckpt_from_run")
        if load_ckpt_from_run:
            w_cache = Path(out_root) / str(load_ckpt_from_run) / f"zoom_v2_unified_{env_key}_rl{int(round(rev_leak*100))}_s{seed}.pt"
            assert w_cache.exists(), f"Missing requested saved checkpoint: {w_cache}"
        else:
            w_cache = out_dir / f"zoom_v2_unified_{env_key}_rl{int(round(rev_leak*100))}_s{seed}.pt"
        if w_cache.exists():
            ck = torch.load(w_cache, map_location="cpu", weights_only=False)
            D = int(z_train.shape[-1])
            qm = QuasimetricStepDistance(latent_dim=D, rev_leak=rev_leak).to(device).eval()
            qm.load_state_dict(ck["qm_state"])
            flow = ConditionalMidpointFlow(latent_dim=D).to(device).eval()
            flow.load_state_dict(ck["flow_state"])
            qm_logs, flow_logs = dict(ck["qm_logs"]), dict(ck["flow_logs"])
            extra["train"] = {
                "qm": qm_logs,
                "flow": flow_logs,
                "loaded_from_cache": True,
                "ckpt_path": str(w_cache),
            }
        else:
            t_tr = time.perf_counter()
            val_eps_list = [z_test[ep_test == e] for e in test_eps[:64].tolist()]
            qm, qm_logs = train_quasimetric_distance(
                z_train, ep_train, st_train, z_val_eps=val_eps_list,
                steps=int(job_spec.get("qm_steps", 6000)), rev_leak=rev_leak, seed=seed, device=device,
            )
            flow, flow_logs = train_midpoint_model(
                z_train, ep_train, st_train, mode="flow",
                steps=int(job_spec.get("mid_steps", 8000)), seed=seed, device=device,
            )
            torch.save({"qm_state": qm.state_dict(), "flow_state": flow.state_dict(), "qm_logs": qm_logs, "flow_logs": flow_logs}, w_cache)
            extra["train"] = {"qm": qm_logs, "flow": flow_logs, "train_wall_s": round(time.perf_counter() - t_tr, 2)}

        qm_d_rand = float(qm_logs["qm/d_rand_mean"])
        strict_rh5 = bool(job_spec.get("strict_rh5", False))
        use_adapt = not strict_rh5
        use_diff = not strict_rh5
        h_min_val = 5 if strict_rh5 else 2
        extra["rev_leak"] = rev_leak
        extra["strict_rh5"] = strict_rh5
        extra["qm_d_rand_train"] = round(qm_d_rand, 4)
        extra["h_max_self_cal"] = round(float(min(5.5, 0.55 * qm_d_rand)), 4)
        factory = lambda i: ZoomJEPAPlanner(
            qm, flow,
            d1_ref=d1_ref, d_rand_ref=d_rand_ref, qm_d_rand=qm_d_rand,
            h_max=5.5, h_min=2.2, pop_thresh=1.6,
            horizon_max=5, horizon_min=h_min_val,
            use_persistent_stack=True,
            use_adaptive_horizon=use_adapt,
            use_difficulty_zoom=use_diff,
            seed=seed + i,
            name=run_id,
        )

    results: dict[str, Any] = {}
    for go in horizons:
        res = _evaluate_arm_chunked(
            env_key=env_key, dataset=dataset, process=process, transform=transform,
            lewm_model=lewm_model, planner_factory=factory,
            eval_episodes=eval_episodes, eval_starts=eval_starts,
            goal_offset=go, eval_budget=2 * go,
            chunk_envs=chunk_envs, cem_batch_size=cem_batch_size,
            receding_horizon=receding_h,
            seed=seed + go, device=device,
        )
        results[f"h{go}"] = res
        print(
            f"[harden:{run_id}] h={go}: SR={res['success_rate_pct']:.1f}% ({res['n_success']}/{res['n_episodes']}) "
            f"solves/ep={res['cem_solves_per_ep']} H_eff={res['mean_horizon_eff']} "
            f"veto={res['direct_veto_rate']*100:.1f}% ez={res['extra_zoom_rate']*100:.1f}% wall={res['total_wall_s']}s",
            flush=True,
        )

    summary = {
        "run_id": run_id,
        "env_key": env_key,
        "arm": arm,
        "seed": seed,
        "eval_episodes": eval_episodes,
        "eval_starts": eval_starts,
        **extra,
        "results": results,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

