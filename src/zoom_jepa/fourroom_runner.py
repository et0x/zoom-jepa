"""Track W5 (`H-W5`): Official `FourRoom Distractors` Boss Fight (`Zoom-JEPA v2` vs `H-JEPA-3` & `HWM-3`).

Runs 100% inside `kevinghst/H-JEPA`'s exact `swm/FourRoomDistractors-v0` stack (`fourroom_flat.yaml`,
`fourroom_l3.yaml`, `fourroom_tp35_cross2_goal75_n50_d1.pt`, `eval_budget=210`, `goal_offset_steps=60`)
with strict 100.0% same-data parity on `fourroom_tp35_d1.h5` across all 3 seeds (`42, 43, 44`).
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
import torch.nn.functional as F

from zoom_jepa.antmaze_runner import (
    AntMazeSubgoalSolver,
    _FastShortHopsAntPlanner,
)
from zoom_jepa.models import ConditionalMidpointFlow, QuasimetricStepDistance
from zoom_jepa.planners import ZoomJEPAPlanner
from zoom_jepa.stitching import (
    FastOfflineGraph,
    train_midpoint_stitched,
    train_quasimetric_stitched,
)


def _load_fourroom_normalizer(ckpt_dir: Path) -> dict[str, Any]:
    """Load exact training normalizer columns matching `fourroom_*.yaml`."""
    from planning_eval import _normalizer_artifact_to_process  # type: ignore
    from data import load_normalizer_artifact  # type: ignore

    art = load_normalizer_artifact(ckpt_dir / "normalizer.pt")
    want = ["action", "xy", "distractor0_xy", "min_distractor_dist"]
    req_cols = [c for c in want if c in art["stats"]]
    if not req_cols:
        req_cols = ["action"]
    return _normalizer_artifact_to_process(art, req_cols)


def _fourroom_latent_diagnostics(
    z: torch.Tensor,
    ep_ids: np.ndarray,
    step_ids: np.ndarray,
    xy: np.ndarray | None = None,
    dist_xy: np.ndarray | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Compute PAT-006 saturation (`d_1 / d_rand`) + agent `xy` vs distractor `xy` k-NN purity (diagnostic only!)."""
    zf = z.float().numpy()
    same_next = (ep_ids[:-1] == ep_ids[1:]) & (step_ids[1:] == step_ids[:-1] + 1)
    c_src = np.nonzero(same_next)[0]
    rng = np.random.default_rng(42)
    c_pick = rng.choice(c_src, size=min(32768, len(c_src)), replace=False)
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
    if xy is not None and len(zf) >= 500:
        n_sub = min(15000, len(zf))
        idx_sub = rng.choice(len(zf), size=n_sub, replace=False)
        zt = torch.from_numpy(zf[idx_sub]).to(device)
        xy_sub = xy[idx_sub]
        q_idx = np.arange(min(1000, n_sub))
        with torch.no_grad():
            dmat = torch.cdist(zt[q_idx], zt)
            nn_i = torch.topk(dmat, k=9, dim=-1, largest=False).indices[:, 1:].cpu().numpy()
        err = np.linalg.norm(xy_sub[nn_i] - xy_sub[q_idx, None, :], axis=-1)
        rand_err = np.linalg.norm(
            xy_sub[rng.integers(0, n_sub, size=4096)] - xy_sub[rng.integers(0, n_sub, size=4096)], axis=-1
        )
        out["knn_agent_xy_median"] = round(float(np.median(err)), 2)
        out["knn_agent_xy_p90"] = round(float(np.percentile(err, 90)), 2)
        out["rand_agent_xy_median"] = round(float(np.median(rand_err)), 2)
        if dist_xy is not None:
            dxy_sub = dist_xy[idx_sub]
            valid = np.isfinite(dxy_sub[q_idx]).all(axis=-1)
            if valid.any():
                qi_v = q_idx[valid]
                d_err = np.linalg.norm(dxy_sub[nn_i[valid]] - dxy_sub[qi_v, None, :], axis=-1)
                d_err = d_err[np.isfinite(d_err)]
                if d_err.size > 0:
                    out["knn_distractor0_xy_median"] = round(float(np.median(d_err)), 2)
    return out


@torch.no_grad()
def encode_fourroom_multi_seed(
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    seeds: list[int] = (42, 43, 44),
    action_block: int = 5,
    slab_eps: int = 128,
    gpu_batch: int = 512,
    device: str = "cuda",
) -> dict[str, Any]:
    """Copy `fourroom_tp35_d1.h5` (4.06 GB) + val to local NVMe ONCE and encode ALL 3 `fourroom_lewm` seeds in 1 pass!"""
    t0 = time.perf_counter()
    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    seeds = [int(s) for s in seeds]
    missing = [s for s in seeds if not (ds_root / f"fourroom_lewm_s{s}_latents.pt").exists()]
    if not missing:
        return {"seeds": seeds, "skipped": True}

    tmp_dir = Path("/tmp/fourroom_nvme")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tr_src = ds_root / "fourroom_tp35_d1.h5"
    va_src = ds_root / "fourroom_tp35_d1_val.h5"
    tr_loc = tmp_dir / tr_src.name
    va_loc = tmp_dir / va_src.name
    t_cp = time.perf_counter()
    if not tr_loc.exists():
        shutil.copyfile(tr_src, tr_loc)
    if not va_loc.exists():
        shutil.copyfile(va_src, va_loc)
    copy_s = round(time.perf_counter() - t_cp, 2)

    models: dict[int, torch.nn.Module] = {}
    for s in missing:
        ck_dir = ck_root / f"fourroom/fourroom_lewm/seed{s}"
        m = torch.load(ck_dir / "fourroom_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        m.requires_grad_(False)
        models[s] = m.get_level(1)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).reshape(1, 3, 1, 1)

    def _pass_h5(h5_path: Path, name: str) -> dict[str, Any]:
        z_by_seed: dict[int, list[torch.Tensor]] = {s: [] for s in missing}
        ep_chunks: list[np.ndarray] = []
        st_chunks: list[np.ndarray] = []
        xy_chunks: list[np.ndarray] = []
        dxy_chunks: list[np.ndarray] = []

        with h5py.File(h5_path, "r") as f:
            ep_lens = f["ep_len"][:].astype(np.int64)
            ep_offs = f["ep_offset"][:].astype(np.int64)
            n_eps = int(len(ep_lens))
            pix_ds = f["pixels"]
            img_h, img_w = int(pix_ds.shape[1]), int(pix_ds.shape[2])
            xy_ds = f["xy"] if "xy" in f else None
            dxy_ds = f["distractor0_xy"] if "distractor0_xy" in f else None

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
                    pix_slab = pix_ds[row_start:row_end].reshape(n_sub, L, img_h, img_w, 3)[:, ::action_block]
                    n_blk = int(pix_slab.shape[1])
                    pix_flat = pix_slab.reshape(-1, img_h, img_w, 3)
                    if xy_ds is not None:
                        xy_chunks.append(
                            xy_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block].reshape(-1, 2).astype(np.float32)
                        )
                    if dxy_ds is not None:
                        dxy_chunks.append(
                            dxy_ds[row_start:row_end].reshape(n_sub, L, -1)[:, ::action_block].reshape(-1, 2).astype(np.float32)
                        )
                    ep_chunks.append(np.repeat(np.arange(s_ep, e_ep, dtype=np.int64), n_blk))
                    st_chunks.append(np.tile(np.arange(n_blk, dtype=np.int64), n_sub))
                else:
                    p_l = []
                    for ep in range(s_ep, e_ep):
                        off, L = int(ep_offs[ep]), int(ep_lens[ep])
                        p_ep = pix_ds[off : off + L : action_block]
                        nb = int(p_ep.shape[0])
                        p_l.append(p_ep)
                        if xy_ds is not None:
                            xy_chunks.append(xy_ds[off : off + L : action_block].astype(np.float32))
                        if dxy_ds is not None:
                            dxy_chunks.append(dxy_ds[off : off + L : action_block].astype(np.float32))
                        ep_chunks.append(np.full(nb, ep, dtype=np.int64))
                        st_chunks.append(np.arange(nb, dtype=np.int64))
                    pix_flat = np.concatenate(p_l, axis=0)

                n_rows = int(pix_flat.shape[0])
                for bs in range(0, n_rows, gpu_batch):
                    be = min(n_rows, bs + gpu_batch)
                    px = torch.from_numpy(pix_flat[bs:be]).to(device=device, non_blocking=True)
                    px = px.permute(0, 3, 1, 2).float().div_(255.0)
                    if px.shape[-2:] != (224, 224):
                        px = F.interpolate(px, size=(224, 224), mode="bilinear", align_corners=False)
                    px = ((px - mean) / std).unsqueeze(1)
                    for s in missing:
                        emb = models[s].encode({"pixels": px}, key="pixels")["embed_0"][:, 0]
                        z_by_seed[s].append(emb.cpu().half())

                if (s_ep // slab_eps) % 10 == 0:
                    print(f"  [fourroom-encode:{name}] {e_ep}/{n_eps} eps...", flush=True)

        return {
            "z_by_seed": {s: torch.cat(v, dim=0) for s, v in z_by_seed.items()},
            "ep_ids": np.concatenate(ep_chunks, axis=0),
            "step_ids": np.concatenate(st_chunks, axis=0),
            "xy": np.concatenate(xy_chunks, axis=0) if xy_chunks else None,
            "dxy": np.concatenate(dxy_chunks, axis=0) if dxy_chunks else None,
            "n_eps": n_eps,
        }

    tr = _pass_h5(tr_loc, "train")
    va = _pass_h5(va_loc, "val")
    per_seed: dict[str, Any] = {}
    for s in missing:
        diag = _fourroom_latent_diagnostics(
            va["z_by_seed"][s], va["ep_ids"], va["step_ids"], xy=va["xy"], dist_xy=va["dxy"], device=device
        )
        out_p = ds_root / f"fourroom_lewm_s{s}_latents.pt"
        torch.save(
            {
                "space": "fourroom_lewm_l1",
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
        per_seed[str(s)] = {"cache_mb": round(out_p.stat().st_size / 1e6, 2), "diag": diag}

    shutil.rmtree(tmp_dir, ignore_errors=True)
    rep = {
        "seeds": missing,
        "n_train_eps": int(tr["n_eps"]),
        "n_train_blocks": int(len(tr["ep_ids"])),
        "n_val_eps": int(va["n_eps"]),
        "copy_nvme_s": copy_s,
        "wall_s": round(time.perf_counter() - t0, 2),
        "per_seed": per_seed,
    }
    print(f"[fourroom-encode] COMPLETE: {json.dumps(rep, indent=2)}", flush=True)
    return rep


# ---------------------------------------------------------------------------
# Differentiable Distractor-Invariant Quasimetric Local Cost Wrapper (`H-W5b`)
# ---------------------------------------------------------------------------


class QuasimetricLocalCostModel(torch.nn.Module):
    """Drop-in `Costable` wrapper for `GradientSolver`: rolls out frozen `l1` and scores terminal states
    using the learned distractor-invariant `QuasimetricStepDistance` `d_theta(z_pred, z_subgoal)^2`!
    """

    def __init__(self, l1_model: torch.nn.Module, qm_model: QuasimetricStepDistance) -> None:
        super().__init__()
        self.model = l1_model
        self.qm = qm_model
        self.level = getattr(l1_model, "level", 1)

    def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
        return self.model.rollout(info_dict, action_candidates)

    def get_latent_action_queue(self) -> torch.Tensor | None:
        return getattr(self.model, "get_latent_action_queue", lambda: None)()

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        device = next(self.model.parameters()).device
        for k in list(info_dict.keys()):
            if torch.is_tensor(info_dict[k]):
                info_dict[k] = info_dict[k].to(device)
        if "goal_embed_0" not in info_dict:
            assert "goal" in info_dict, "goal not in info_dict"
            _goal = {k: v[:, 0] for k, v in info_dict.items() if torch.is_tensor(v)}
            _goal["pixels"] = _goal["goal"]
            for k in list(info_dict.keys()):
                if k.startswith("goal_") and k in _goal:
                    _goal[k[len("goal_") :]] = _goal.pop(k)
            _goal.pop("action", None)
            with torch.no_grad():
                _goal = self.model.encode(_goal)
            info_dict["goal_embed_0"] = _goal["embed_0"].unsqueeze(1)
        info_dict = self.rollout(info_dict, action_candidates)
        pred_emb = info_dict["predicted_embed_0"][:, :, 1:, :]  # [B, S, H, D]
        cost_last_n = max(1, int(info_dict.get("cost_last_n", 2)))
        w = min(cost_last_n, pred_emb.shape[-2])
        pred_w = pred_emb[:, :, -w:, :]  # [B, S, W, D]
        g = info_dict["goal_embed_0"].detach()
        if g.ndim == 2:
            g = g[:, None, None, :]
        elif g.ndim == 3:
            g = g.unsqueeze(1)
        goal_w = g[:, :, -1:, :].expand_as(pred_w)
        b, s, ww, d = pred_w.shape
        d_qm = self.qm(pred_w.reshape(-1, d), goal_w.reshape(-1, d)).reshape(b, s, ww)
        return d_qm.pow(2).sum(dim=-1)


def _load_fourroom_world_cfg(eval_budget: int = 210) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load exact `swm/FourRoomDistractors-v0` kwargs and callables verbatim from `fourroom_flat.yaml`."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/fourroom_flat.yaml")
    world_cfg = OmegaConf.to_container(cfg.world, resolve=False)
    assert isinstance(world_cfg, dict)
    world_cfg.pop("num_envs", None)
    world_cfg["max_episode_steps"] = 2 * int(eval_budget)
    callables = OmegaConf.to_container(cfg.eval.callables, resolve=True)
    return world_cfg, list(callables)


def _run_official_fourroom_eval(
    *,
    policy: Any,
    process: dict[str, Any],
    eval_trajs_path: Path,
    eval_budget: int = 210,
    goal_offset_steps: int = 60,
    chunk_size: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run exact official `H-JEPA` `swm/FourRoomDistractors-v0` evaluation on all 50 fixed tasks."""
    import stable_worldmodel as swm
    from torch.nn.attention import SDPBackend, sdpa_kernel

    t0 = time.perf_counter()
    world_cfg, callables = _load_fourroom_world_cfg(eval_budget=eval_budget)
    payload = torch.load(eval_trajs_path, map_location="cpu", weights_only=False)
    n = len(payload["data"])
    ep_idx = payload.get("episodes_idx")
    ep_idx = list(ep_idx) if ep_idx is not None and len(ep_idx) else list(range(n))

    all_succ: list[int] = []
    all_steps: list[float] = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = {
            **payload,
            "data": [dict(ep) for ep in payload["data"][start:end]],
            "episodes_idx": ep_idx[start:end],
        }
        solver = getattr(policy, "solver", None)
        for s in getattr(solver, "level_solvers", {1: solver}).values():
            if hasattr(s, "torch_gen"):
                s.torch_gen.manual_seed(seed + start)

        world = swm.World(
            **{**world_cfg, "num_envs": end - start},
            image_shape=(224, 224),
        )
        try:
            world.set_policy(policy)
            with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
                metrics = world.evaluate_from_dataset(
                    None,
                    episodes_idx=None,
                    start_steps=None,
                    goal_offset_steps=goal_offset_steps,
                    eval_budget=eval_budget,
                    callables=copy.deepcopy(callables),
                    load_eval_trajs_path=chunk,
                    process=process,
                    start_state_mode="dataset_full",
                    goal_state_mode="dataset_full",
                )
        finally:
            world.close()

        succ_c = np.asarray(metrics["episode_successes"], dtype=int).tolist()
        steps_c = np.asarray(metrics.get("steps_to_success", [np.nan] * (end - start)), dtype=float).tolist()
        all_succ.extend(succ_c)
        all_steps.extend(steps_c)
        print(f"  [fourroom] chunk {start:02d}-{end:02d}: SR={100.0 * np.mean(succ_c):.1f}% ({sum(succ_c)}/{len(succ_c)})", flush=True)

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


def execute_fourroom_arm(
    arm_spec: dict[str, Any],
    *,
    datasets_root: str | Path,
    ckpts_root: str | Path,
    out_root: str | Path,
    on_checkpoint: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute a Track W5 `FourRoom Distractors` arm with 100% same-data parity."""
    import stable_worldmodel as swm
    from omegaconf import OmegaConf
    from torchvision.transforms import v2 as transforms
    from data import IMAGENET_STATS  # type: ignore
    from eval_config_utils import _build_policy_plan_config  # type: ignore
    from hierarchical_solver import build_hierarchical_solver  # type: ignore

    t_job = time.perf_counter()
    arm = str(arm_spec["arm"])
    run_id = str(arm_spec.get("run_id") or arm)
    seed = int(arm_spec.get("seed", 42))
    chunk_size = int(arm_spec.get("chunk_size", 10))
    gd_batch_size = int(arm_spec.get("gd_batch_size", 5))
    eval_budget = int(arm_spec.get("eval_budget", 210))
    goal_offset_steps = int(arm_spec.get("goal_offset_steps", 60))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ds_root = Path(datasets_root)
    ck_root = Path(ckpts_root)
    out_dir = Path(out_root) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_trajs = ds_root / "eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt"

    img_tf = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**IMAGENET_STATS),
            transforms.Resize(size=224),
        ]
    )
    transform = {"pixels": img_tf, "goal": img_tf}
    extra_logs: dict[str, Any] = {}

    if arm in ("Flat_fourroom_lewm", "Flat_fourroom_lewm_QMCost"):
        ck_dir = ck_root / f"fourroom/fourroom_lewm/seed{seed}"
        model = torch.load(ck_dir / "fourroom_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        l1 = model.get_level(1)
        l1.planning_context = 1
        process = _load_fourroom_normalizer(ck_dir)
        flat_cost_model: torch.nn.Module = l1
        if arm == "Flat_fourroom_lewm_QMCost":
            shared_weights = Path(out_root) / f"fourroom_zoom_v2_weights_s{seed}.pt"
            ck = torch.load(shared_weights, map_location="cpu", weights_only=False)
            d_lat = int(ck["qm_state"]["z_mean"].shape[-1])
            qm = QuasimetricStepDistance(latent_dim=d_lat, hidden_dim=512, n_blocks=3, rev_leak=0.05).to(device).eval()
            qm.load_state_dict(ck["qm_state"])
            qm.requires_grad_(False)
            flat_cost_model = QuasimetricLocalCostModel(l1, qm)
            extra_logs["use_qm_local_cost"] = True
        solver = swm.solver.GradientSolver(
            model=flat_cost_model,
            n_steps=90,
            batch_size=gd_batch_size,
            var_scale=1.0,
            num_samples=200,
            action_noise=0.0,
            device=device,
            seed=seed,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.1},
        )
        plan_cfg = swm.PlanConfig(horizon=23, receding_horizon=2, action_block=5, cost_last_n=2)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_fourroom_eval(
            policy=policy,
            process=process,
            eval_trajs_path=eval_trajs,
            eval_budget=eval_budget,
            goal_offset_steps=goal_offset_steps,
            chunk_size=chunk_size,
            seed=seed,
        )

    elif arm in ("H_JEPA_L3", "HWM_L3"):
        mname = "fourroom_hjepa_l3" if arm == "H_JEPA_L3" else "fourroom_hwm_l3"
        ck_dir = ck_root / f"fourroom/{mname}/seed{seed}"
        model = torch.load(ck_dir / f"{mname}_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        for lv in range(1, model.num_levels + 1):
            model.get_level(lv).planning_context = 1
        process = _load_fourroom_normalizer(ck_dir)
        cfg = OmegaConf.load("/root/H-JEPA/h_jepa/config/eval/fourroom_l3.yaml")
        cfg.seed = seed
        for lv in (1, 2, 3):
            cfg.solver.solvers[f"level{lv}"].batch_size = gd_batch_size
        plan_cfg = _build_policy_plan_config(cfg)
        solver = build_hierarchical_solver(cfg, model)
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_fourroom_eval(
            policy=policy,
            process=process,
            eval_trajs_path=eval_trajs,
            eval_budget=eval_budget,
            goal_offset_steps=goal_offset_steps,
            chunk_size=chunk_size,
            seed=seed,
        )

    else:
        ck_dir = ck_root / f"fourroom/fourroom_lewm/seed{seed}"
        model = torch.load(ck_dir / "fourroom_lewm_object.ckpt", map_location="cpu", weights_only=False).to(device).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        l1 = model.get_level(1)
        l1.planning_context = 1
        process = _load_fourroom_normalizer(ck_dir)

        cache = torch.load(ds_root / f"fourroom_lewm_s{seed}_latents.pt", map_location="cpu", weights_only=False)
        z_train = cache["z_train"]
        ep_train = np.asarray(cache["ep_train"], dtype=np.int64)
        st_train = np.asarray(cache["step_train"], dtype=np.int64)
        z_val = cache["z_val"]
        ep_val = np.asarray(cache["ep_val"], dtype=np.int64)
        diag = cache["diag"]
        d1_ref, d_rand_ref, sat_ratio = float(diag["d1"]), float(diag["d_rand"]), float(diag["sat_ratio"])

        val_eps_list = [z_val[ep_val == e].float() for e in range(min(64, int(cache["n_val_eps"])))]
        extra_logs["data_parity"] = {
            "space": "fourroom_lewm_l1",
            "n_train_eps": int(cache["n_train_eps"]),
            "n_train_blocks": int(len(z_train)),
            "diag": diag,
        }

        h_local = int(arm_spec.get("horizon_local", 4))
        receding_h = int(arm_spec.get("receding_horizon", 2))
        lr_gd = float(arm_spec.get("gd_lr", 0.1))
        num_samples = int(arm_spec.get("num_samples", 100))
        use_qm_cost = bool(arm_spec.get("use_qm_local_cost", False))

        if arm.startswith("ShortHops_PAT006"):
            hop_h = int(arm_spec.get("hop_h", h_local))
            margin_m = int(arm_spec.get("margin_m", 2))
            veto_mode = str(arm_spec.get("veto_mode", "l2_proxy"))
            attach_k = int(arm_spec.get("attach_k", 8))
            charge_goal_dist = bool(arm_spec.get("charge_goal_dist", True))
            graph_max = int(arm_spec.get("graph_max_nodes", 400_000))
            if len(z_train) > graph_max:
                max_st = int(st_train.max()) + 1
                n_keep = max(500, graph_max // max(max_st, 1))
                keep_eps = np.sort(np.random.default_rng(seed).choice(int(cache["n_train_eps"]), size=n_keep, replace=False))
                km = np.isin(ep_train, keep_eps)
                zg, eg, sg = z_train[km], ep_train[km], st_train[km]
            else:
                zg, eg, sg = z_train, ep_train, st_train
            graph = FastOfflineGraph(zg, eg, sg, k_nn=8, phi_jump=2.0, cutoff_mult=2.0, chunk_size=1024, device=device)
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
            cost_model: torch.nn.Module = l1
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
            from zoom_jepa.models import DeterministicMSEMidpoint

            shared_weights = Path(out_root) / f"fourroom_zoom_v2_weights_s{seed}.pt"
            mse_weights = Path(out_root) / f"fourroom_zoom_v2_mse_s{seed}.pt"
            qm_steps = int(arm_spec.get("qm_steps", 8000))
            mid_steps = int(arm_spec.get("mid_steps", 10000))
            mid_mode = str(arm_spec.get("mid_mode", "flow"))  # "flow" | "mse"
            force_retrain = bool(arm_spec.get("force_retrain", False))
            d_lat = int(z_train.shape[-1])
            max_ep_len = int(st_train.max()) + 1
            max_span = min(24, max(6, max_ep_len - 1))

            if shared_weights.exists() and not force_retrain:
                print(f"[{run_id}] Loading cached Zoom-JEPA v2 weights {shared_weights.name} (zero QM retraining!)...", flush=True)
                ck = torch.load(shared_weights, map_location="cpu", weights_only=False)
                qm = QuasimetricStepDistance(latent_dim=d_lat, hidden_dim=512, n_blocks=3, rev_leak=0.05).to(device).eval()
                qm.load_state_dict(ck["qm_state"])
                qm.requires_grad_(False)
                qm_logs = dict(ck["qm_logs"])
                if mid_mode == "mse":
                    if mse_weights.exists():
                        mck = torch.load(mse_weights, map_location="cpu", weights_only=False)
                        mid_model: torch.nn.Module = DeterministicMSEMidpoint(latent_dim=d_lat, hidden_dim=512, n_blocks=4).to(device).eval()
                        mid_model.load_state_dict(mck["mse_state"])
                        mid_logs = dict(mck.get("mse_logs", {}))
                        extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": "mse", "train_wall_s": 0.0, "loaded_from_cache": True}
                    else:
                        t_tr = time.perf_counter()
                        print(f"[{run_id}] Training DeterministicMSEMidpoint ({mid_steps} steps) reusing cached QM...", flush=True)
                        mid_model, mid_logs = train_midpoint_stitched(
                            z_train, ep_train, st_train, stitched=None, stitched_frac=0.0, mode="mse",
                            steps=mid_steps, batch_size=1024, min_span=2, max_span=max_span, seed=seed, device=device,
                        )
                        torch.save({"mse_state": mid_model.state_dict(), "mse_logs": mid_logs}, mse_weights)
                        if on_checkpoint is not None:
                            on_checkpoint()
                        extra_logs["train"] = {"qm": qm_logs, "mid": mid_logs, "mid_mode": "mse", "train_wall_s": round(time.perf_counter() - t_tr, 2)}
                else:
                    mid_model = ConditionalMidpointFlow(latent_dim=d_lat, hidden_dim=512, n_blocks=4).to(device).eval()
                    mid_model.load_state_dict(ck["flow_state"])
                    flow_logs = dict(ck.get("flow_logs", {}))
                    extra_logs["train"] = {"qm": qm_logs, "flow": flow_logs, "mid_mode": "flow", "train_wall_s": 0.0, "loaded_from_cache": True}
            else:
                t_tr = time.perf_counter()
                d_cap = float(max(36.0, min(55.0, max_ep_len + 6)))
                print(
                    f"[{run_id}] Training pure-neural ZERO-GRAPH Quasimetric ({qm_steps} steps, max_span={max_span}, d_cap={d_cap}) on ALL {len(z_train)} blocks...",
                    flush=True,
                )
                qm, qm_logs = train_quasimetric_stitched(
                    z_train, ep_train, st_train, stitched=None, z_val_eps=val_eps_list,
                    steps=qm_steps, batch_size=1024, max_span=max_span, d_cap=d_cap, seed=seed, device=device,
                )
                print(f"[{run_id}] Quasimetric done: {qm_logs}", flush=True)
                mid_model, mid_logs = train_midpoint_stitched(
                    z_train, ep_train, st_train, stitched=None, stitched_frac=0.0, mode=mid_mode,
                    steps=mid_steps, batch_size=1024, min_span=2, max_span=max_span, seed=seed, device=device,
                )
                print(f"[{run_id}] Midpoint ({mid_mode}) done: {mid_logs}", flush=True)
                qm.requires_grad_(False)
                extra_logs["train"] = {
                    "qm": qm_logs, "mid": mid_logs, "mid_mode": mid_mode, "train_wall_s": round(time.perf_counter() - t_tr, 2),
                }
                if mid_mode == "flow":
                    torch.save(
                        {"qm_state": qm.state_dict(), "flow_state": mid_model.state_dict(), "qm_logs": qm_logs, "flow_logs": mid_logs, "diag": diag},
                        shared_weights,
                    )
                else:
                    torch.save({"mse_state": mid_model.state_dict(), "mse_logs": mid_logs}, mse_weights)
                if on_checkpoint is not None:
                    on_checkpoint()

            qm_d_rand = float(qm_logs["qm/d_rand_mean"])
            cost_model = QuasimetricLocalCostModel(l1, qm) if use_qm_cost else l1
            planner_factory = lambda i: ZoomJEPAPlanner(
                qm, mid_model,
                d1_ref=d1_ref, d_rand_ref=d_rand_ref, qm_d_rand=qm_d_rand,
                h_max=float(arm_spec.get("h_max", float(h_local) + 0.8)),
                h_min=float(arm_spec.get("h_min", 2.0)),
                pop_thresh=float(arm_spec.get("pop_thresh", 1.6)),
                horizon_max=h_local,
                horizon_min=h_local,
                max_depth=5,
                num_flow_samples=8,
                ode_steps=8,
                use_persistent_stack=True,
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
            num_samples=num_samples,
            action_noise=0.0,
            device=device,
            seed=seed,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": lr_gd},
        )
        plan_cfg = swm.PlanConfig(horizon=h_local, receding_horizon=receding_h, action_block=5, cost_last_n=2)
        wrapper_solver = AntMazeSubgoalSolver(
            hjepa_model=model,
            inner_solver=inner_solver,
            planner_factory=planner_factory,
            goal_level=1,
            fixed_horizon=h_local,
            device=device,
        )
        policy = swm.policy.WorldModelPolicy(
            solver=wrapper_solver, config=plan_cfg, process=process, transform=transform, eval_budget=eval_budget
        )
        res = _run_official_fourroom_eval(
            policy=policy,
            process=process,
            eval_trajs_path=eval_trajs,
            eval_budget=eval_budget,
            goal_offset_steps=goal_offset_steps,
            chunk_size=chunk_size,
            seed=seed,
        )
        tel_summary = wrapper_solver.build_telemetry_summary()
        tel_summary["use_qm_local_cost"] = use_qm_cost
        extra_logs["telemetry"] = tel_summary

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
