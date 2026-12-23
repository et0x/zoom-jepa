"""Programmatic extractor for paper/verified_facts.json (schema 2.5-exact-wilcoxon).

Reads all raw experiment summaries in results/ and architecture modules in src/zoom_jepa/models.py
to produce a single authoritative JSON of verified metrics, including:
  - 3-seed means, standard errors, pooled counts, pure eval wall times, and step counts across all 5 benchmarks;
  - Matched 3-seed vs. 3-seed 4,000-episode Push-T and TwoRoom (Held-Out split_seed=1337 & Dev split_seed=42) parity;
  - Exact tie-aware big-integer DP Wilcoxon signed-rank p-values over the full 2^m sign-flip null (zero normal approx);
  - Deterministic 10,000-resample episode/task-level bootstrap 95% CIs (np.random.default_rng(2026));
  - Exact unrounded 3-seed Welch t-tests against published baselines and programmatic logged-outcome parity for rollout GIFs.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from zoom_jepa.models import (
    ConditionalMidpointFlow,
    DeterministicMSEMidpoint,
    QuasimetricStepDistance,
)

SEEDS_3 = (42, 43, 44)


def load_json(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def mean_se(vals: list[float]) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(np.mean(arr))
    if len(arr) <= 1:
        return m, 0.0, 0.0
    sd = float(np.std(arr, ddof=1))
    se = float(sd / math.sqrt(len(arr)))
    return m, se, sd


def welch_from_summary(m1: float, se1: float, n1: int, m2: float, se2: float, n2: int) -> dict[str, Any]:
    """Exact two-sided Welch's t-test computed from unrounded mean & SE."""
    v1 = se1 ** 2
    v2 = se2 ** 2
    se_diff = math.sqrt(v1 + v2)
    diff = m1 - m2
    if se_diff == 0.0:
        return {
            "diff_pp": round(diff, 2),
            "t": 0.0 if diff == 0.0 else (9999.0 if diff > 0 else -9999.0),
            "df": float(n1 + n2 - 2),
            "p": 1.0 if diff == 0.0 else 0.0,
            "p_formatted": "1" if diff == 0.0 else "0",
        }
    t_stat = diff / se_diff
    df = ((v1 + v2) ** 2) / ((v1 ** 2) / (n1 - 1) + (v2 ** 2) / (n2 - 1))
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return {
        "diff_pp": round(diff, 2),
        "t": round(float(t_stat), 4),
        "df": round(float(df), 3),
        "p": p_val,
        "p_formatted": f"{p_val:.4g}",
    }


def exact_wilcoxon_signed_rank(diff_int: np.ndarray | list[int]) -> tuple[float, float]:
    """Exact two-sided Wilcoxon signed-rank test via big-integer dynamic programming.

    Computes the exact tie-aware sign-flip null distribution over all 2^m sign assignments
    on nonzero integer-scaled paired differences (r2 = rint(2 * rankdata(|nz|, 'average'))),
    with ZERO asymptotic normal approximation even when nonzero differences have ties.
    """
    nz = np.asarray(diff_int, dtype=np.int64)
    nz = nz[nz != 0]
    m = len(nz)
    if m == 0:
        return 0.0, 1.0
    ranks = stats.rankdata(np.abs(nz), method="average")
    r2 = [int(round(2.0 * float(r))) for r in ranks]
    for r, ri in zip(ranks, r2):
        assert abs(2.0 * float(r) - ri) < 1e-12
    w_plus_2 = sum(w for w, v in zip(r2, nz) if v > 0)
    w_minus_2 = sum(w for w, v in zip(r2, nz) if v < 0)
    max_s = sum(r2)
    assert max_s == m * (m + 1) and w_plus_2 + w_minus_2 == max_s
    obs_r2 = min(w_plus_2, w_minus_2)
    w_stat = obs_r2 / 2.0
    if 2 * obs_r2 >= max_s:
        return w_stat, 1.0
    # Exact Python big-int DP counting sign assignments with W+_2 <= obs_r2.
    # By exact complement symmetry (S <-> S^c maps sum s -> max_s - s), P(W+_2 >= max_s - obs_r2) == P(W+_2 <= obs_r2).
    dp = [0] * (obs_r2 + 1)
    dp[0] = 1
    cur_max = 0
    for w in r2:
        if w > obs_r2:
            continue
        hi = min(cur_max, obs_r2 - w)
        for s in range(hi, -1, -1):
            dp[s + w] += dp[s]
        cur_max = min(obs_r2, cur_max + w)
    tail_lo = sum(dp)
    p_exact = min(1.0, (2 * tail_lo) / (1 << m))
    return w_stat, float(p_exact)


def episode_bootstrap_ci95(vals_pct: np.ndarray | list[float], *, n_boot: int = 10000, seed: int = 2026) -> list[float]:
    """Deterministic paired episode/task-level nonparametric bootstrap 95% CI (percentile method)."""
    arr = np.asarray(vals_pct, dtype=np.float64)
    n = len(arr)
    assert n > 0
    if np.allclose(arr, arr[0]):
        v = round(float(arr[0]), 2)
        return [v, v]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def _to_episode_pct_and_seed_se(ep_data: dict[int, list[int]] | list[int]) -> tuple[np.ndarray, np.ndarray, float, int]:
    if isinstance(ep_data, dict):
        seeds = sorted(ep_data.keys())
        arr_int = np.array([ep_data[s] for s in seeds], dtype=np.int64)
        arr_pct = arr_int.astype(np.float64) * 100.0
        seed_means = arr_pct.mean(axis=1)
        _, se_seed, _ = mean_se(seed_means.tolist())
        return arr_pct.mean(axis=0), arr_int.sum(axis=0), se_seed, len(seeds)
    arr_int = np.asarray(ep_data, dtype=np.int64)
    return arr_int.astype(np.float64) * 100.0, arr_int, 0.0, 1


def bootstrap_arm_summary(
    ep_data: dict[int, list[int]] | list[int],
    label: str,
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    task_vals, _, seed_se, n_seeds = _to_episode_pct_and_seed_se(ep_data)
    n = len(task_vals)
    mean_pct = float(np.mean(task_vals))
    ep_se = float(np.std(task_vals, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    ci = episode_bootstrap_ci95(task_vals, n_boot=n_boot, seed=seed)
    return {
        "label": label,
        "n_episodes": n,
        "n_seeds": n_seeds,
        "mean_pct": round(mean_pct, 2),
        "seed_se_pct": round(seed_se, 2),
        "episode_se_pct": round(ep_se, 2),
        "ci95_episode_bootstrap_10k_pct": ci,
    }


def bootstrap_diff_summary(
    ep_A: dict[int, list[int]] | list[int],
    ep_B: dict[int, list[int]] | list[int],
    label: str,
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    taskA, sumA, _, nA = _to_episode_pct_and_seed_se(ep_A)
    taskB, sumB, _, nB = _to_episode_pct_and_seed_se(ep_B)
    assert len(taskA) == len(taskB)
    n = len(taskA)
    # Exact integer scaled difference (eliminates IEEE-754 1/3 ULP tie-breaking artifacts in Wilcoxon!)
    diff_int = nB * sumA - nA * sumB
    diff = diff_int.astype(np.float64) * (100.0 / (nA * nB))
    mean_diff = float(np.mean(diff))
    ci = episode_bootstrap_ci95(diff, n_boot=n_boot, seed=seed)
    n_pos = int(np.sum(diff_int > 0))
    n_neg = int(np.sum(diff_int < 0))
    sign_p = float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else 1.0
    if np.all(diff_int == 0):
        t_p, w_p = 1.0, 1.0
    else:
        t_p = float(stats.ttest_1samp(diff, 0.0).pvalue)
        _, w_p = exact_wilcoxon_signed_rank(diff_int)
    s3_p: float | None = None
    if isinstance(ep_A, dict) and isinstance(ep_B, dict):
        common = sorted(set(ep_A.keys()) & set(ep_B.keys()))
        if len(common) == 3:
            sA = np.array([np.mean(ep_A[s]) * 100.0 for s in common], dtype=np.float64)
            sB = np.array([np.mean(ep_B[s]) * 100.0 for s in common], dtype=np.float64)
            ds = sA - sB
            if np.allclose(ds, 0.0) or float(np.std(ds, ddof=1)) == 0.0:
                s3_p = 1.0 if mean_diff == 0.0 else 0.0
            else:
                s3_p = float(stats.ttest_rel(sA, sB).pvalue)
    return {
        "label": label,
        "n_episodes": n,
        "n_seeds_A": nA,
        "n_seeds_B": nB,
        "diff_pp": round(mean_diff, 2),
        "ci95_episode_bootstrap_10k_pp": ci,
        "excludes_zero": bool(ci[0] > 0.0 or ci[1] < 0.0),
        "pos_episodes": n_pos,
        "neg_episodes": n_neg,
        "paired_t_p": t_p,
        "paired_t_p_formatted": f"{t_p:.4g}",
        "wilcoxon_p": w_p,
        "wilcoxon_p_formatted": f"{w_p:.4g}",
        "exact_sign_p": sign_p,
        "exact_sign_p_formatted": f"{sign_p:.4g}",
        "seed3_paired_t_p": s3_p,
        "seed3_paired_t_p_formatted": (f"{s3_p:.4g}" if s3_p is not None else None),
    }


def paired_3seed_comparison(ep_A: dict[int, list[int]], ep_B: dict[int, list[int]]) -> dict[str, Any]:
    seeds = sorted(set(ep_A.keys()) & set(ep_B.keys()))
    assert len(seeds) == 3, f"Expected 3 seeds, got {seeds}"
    arrA_int = np.array([ep_A[s] for s in seeds], dtype=np.int64)
    arrB_int = np.array([ep_B[s] for s in seeds], dtype=np.int64)
    arrA = arrA_int.astype(np.float64)
    arrB = arrB_int.astype(np.float64)
    assert arrA.shape == arrB.shape
    N = int(arrA.shape[1])

    # Exact integer numerator diff prevents IEEE-754 1/3 ULP tie-breaking distortion in Wilcoxon
    diff_int = arrA_int.sum(axis=0) - arrB_int.sum(axis=0)
    diff_task = diff_int.astype(np.float64) * (100.0 / len(seeds))
    mean_diff = float(np.mean(diff_task))
    se_diff = float(np.std(diff_task, ddof=1) / math.sqrt(N))
    t_crit = float(stats.t.ppf(0.975, df=N - 1))

    n_pos_tasks = int(np.sum(diff_int > 0))
    n_neg_tasks = int(np.sum(diff_int < 0))
    n_tie_tasks = int(N - n_pos_tasks - n_neg_tasks)
    exact_sign_p = (
        float(stats.binomtest(n_pos_tasks, n_pos_tasks + n_neg_tasks, 0.5).pvalue)
        if (n_pos_tasks + n_neg_tasks) > 0
        else 1.0
    )

    if np.all(diff_int == 0):
        t50_t, t50_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        tr = stats.ttest_1samp(diff_task, 0.0)
        t50_t, t50_p = float(tr.statistic), float(tr.pvalue)
        w_stat, w_p = exact_wilcoxon_signed_rank(diff_int)

    sA = arrA.mean(axis=1) * 100.0
    sB = arrB.mean(axis=1) * 100.0
    diff_s = sA - sB
    if np.allclose(diff_s, 0.0) or float(np.std(diff_s, ddof=1)) == 0.0:
        s3_t = 0.0 if mean_diff == 0.0 else (9999.0 if mean_diff > 0 else -9999.0)
        s3_p = 1.0 if mean_diff == 0.0 else 0.0
    else:
        sr = stats.ttest_rel(sA, sB)
        s3_t, s3_p = float(sr.statistic), float(sr.pvalue)

    wins = int(np.sum((arrA == 1) & (arrB == 0)))
    losses = int(np.sum((arrA == 0) & (arrB == 1)))
    both_pass = int(np.sum((arrA == 1) & (arrB == 1)))
    both_fail = int(np.sum((arrA == 0) & (arrB == 0)))
    mcnemar_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0

    return {
        "n_tasks": N,
        "n_seeds": len(seeds),
        "diff_pp": round(mean_diff, 2),
        "ci95_task_clustered_pp": [round(mean_diff - t_crit * se_diff, 2), round(mean_diff + t_crit * se_diff, 2)],
        "ci95_episode_bootstrap_10k_pp": episode_bootstrap_ci95(diff_task),
        "task_clustered_paired_t": {"t": round(t50_t, 4), "df": N - 1, "p": t50_p, "p_formatted": f"{t50_p:.4g}"},
        "task_clustered_wilcoxon": {"stat": round(w_stat, 2), "p": w_p, "p_formatted": f"{w_p:.4g}"},
        "task_clustered_exact_sign": {
            "pos_tasks": n_pos_tasks,
            "neg_tasks": n_neg_tasks,
            "tie_tasks": n_tie_tasks,
            "p": exact_sign_p,
            "p_formatted": f"{exact_sign_p:.4g}",
        },
        "seed3_paired_t": {"t": round(s3_t, 4), "df": 2, "p": s3_p, "p_formatted": f"{s3_p:.4g}"},
        f"paired_trial_counts_n{N * len(seeds)}": {
            "wins": wins,
            "losses": losses,
            "both_pass": both_pass,
            "both_fail": both_fail,
            "mcnemar_exact_p": mcnemar_p,
            "mcnemar_exact_p_formatted": f"{mcnemar_p:.4g}",
        },
    }


def paired_1seed_comparison(ep_A: list[int], ep_B: list[int]) -> dict[str, Any]:
    a = np.asarray(ep_A, dtype=np.float64)
    b = np.asarray(ep_B, dtype=np.float64)
    assert len(a) == len(b)
    N = len(a)
    wins = int(np.sum((a == 1) & (b == 0)))
    losses = int(np.sum((a == 0) & (b == 1)))
    mcnemar_p = float(stats.binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    diff = (a - b) * 100.0
    mean_diff = float(np.mean(diff))
    if np.allclose(diff, 0.0):
        t_val, p_val = 0.0, 1.0
    else:
        tr = stats.ttest_rel(a * 100.0, b * 100.0)
        t_val, p_val = float(tr.statistic), float(tr.pvalue)
    return {
        "n_episodes": N,
        "diff_pp": round(mean_diff, 2),
        "ci95_episode_bootstrap_10k_pp": episode_bootstrap_ci95(diff),
        "wins": wins,
        "losses": losses,
        "mcnemar_exact_p": mcnemar_p,
        "mcnemar_exact_p_formatted": f"{mcnemar_p:.4g}",
        "paired_t": {"t": round(t_val, 4), "df": N - 1, "p": p_val, "p_formatted": f"{p_val:.4g}"},
    }


def clustered_3seed_vs_1seed_comparison(ep_A: dict[int, list[int]], ep_B: list[int]) -> dict[str, Any]:
    seeds = sorted(ep_A.keys())
    arrA_int = np.array([ep_A[s] for s in seeds], dtype=np.int64)
    arrB_int = np.asarray(ep_B, dtype=np.int64)
    assert arrA_int.shape[1] == len(arrB_int)
    N = len(arrB_int)
    nA = len(seeds)
    diff_int = arrA_int.sum(axis=0) - nA * arrB_int
    diff = diff_int.astype(np.float64) * (100.0 / nA)
    mean_diff = float(np.mean(diff))
    se_diff = float(np.std(diff, ddof=1) / math.sqrt(N))
    t_crit = float(stats.t.ppf(0.975, df=N - 1))
    if np.all(diff_int == 0):
        t_val, p_val, w_stat, w_p = 0.0, 1.0, 0.0, 1.0
    else:
        tr = stats.ttest_1samp(diff, 0.0)
        t_val, p_val = float(tr.statistic), float(tr.pvalue)
        w_stat, w_p = exact_wilcoxon_signed_rank(diff_int)
    n_pos = int(np.sum(diff_int > 0))
    n_neg = int(np.sum(diff_int < 0))
    sign_p = float(stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue) if (n_pos + n_neg) > 0 else 1.0
    return {
        "n_episodes": N,
        "n_seeds_A": len(seeds),
        "diff_pp": round(mean_diff, 2),
        "ci95_pp": [round(mean_diff - t_crit * se_diff, 2), round(mean_diff + t_crit * se_diff, 2)],
        "ci95_episode_bootstrap_10k_pp": episode_bootstrap_ci95(diff),
        "episode_clustered_paired_t": {"t": round(t_val, 4), "df": N - 1, "p": p_val, "p_formatted": f"{p_val:.4g}"},
        "episode_clustered_wilcoxon": {"stat": round(w_stat, 2), "p": w_p, "p_formatted": f"{w_p:.4g}"},
        "episode_clustered_exact_sign": {
            "pos_episodes": n_pos,
            "neg_episodes": n_neg,
            "p": sign_p,
            "p_formatted": f"{sign_p:.4g}",
        },
    }


def summarize_h_jepa_arm(
    base_dir: str,
    prefix: str,
    *,
    seeds: tuple[int, ...] = SEEDS_3,
    role: str = "main",
    receding_horizon: int = 2,
    local_horizon: int | None = None,
    gd_batch_size: int | str | None = None,
    solves_per_ep_fallback: float | None = None,
    notes: str = "",
) -> tuple[dict[str, Any], dict[int, list[int]], tuple[float, float]]:
    per_seed_data: dict[int, dict[str, Any]] = {}
    ep_succ: dict[int, list[int]] = {}
    for s in seeds:
        path = os.path.join(base_dir, f"{prefix}_s{s}", "summary.json")
        d = load_json(path)
        per_seed_data[s] = d
        ep_succ[s] = [int(x) for x in d["episode_successes"]]
        assert sum(ep_succ[s]) == int(d["n_success"]), f"Mismatch in {path}"
        assert len(ep_succ[s]) == int(d["n_episodes"]), f"Len mismatch in {path}"
        assert abs(100.0 * d["n_success"] / d["n_episodes"] - float(d["success_rate_pct"])) < 0.02

    srs = [float(per_seed_data[s]["success_rate_pct"]) for s in seeds]
    m_sr, se_sr, sd_sr = mean_se(srs)
    pooled_n = sum(int(per_seed_data[s]["n_success"]) for s in seeds)
    pooled_tot = sum(int(per_seed_data[s]["n_episodes"]) for s in seeds)

    # Handle seeds with 0 successes (mean_steps_to_success == None) cleanly
    steps_valid = [
        (float(per_seed_data[s]["mean_steps_to_success"]), int(per_seed_data[s]["n_success"]))
        for s in seeds
        if per_seed_data[s]["mean_steps_to_success"] is not None and int(per_seed_data[s]["n_success"]) > 0
    ]
    mean_steps_seed_avg_raw = float(np.mean([x[0] for x in steps_valid])) if steps_valid else None
    mean_steps_seed_avg = round(mean_steps_seed_avg_raw, 2) if mean_steps_seed_avg_raw is not None else None
    mean_steps_seed_avg_exact = round(mean_steps_seed_avg_raw, 4) if mean_steps_seed_avg_raw is not None else None
    mean_steps_seed_avg_1dp = round(mean_steps_seed_avg_raw, 1) if mean_steps_seed_avg_raw is not None else None
    mean_steps_pooled_weighted = (
        round(sum(x[0] * x[1] for x in steps_valid) / sum(x[1] for x in steps_valid), 2) if steps_valid else None
    )

    eval_walls = [float(per_seed_data[s]["eval_wall_s"]) for s in seeds]
    total_walls = [float(per_seed_data[s]["wall_s"]) for s in seeds if "wall_s" in per_seed_data[s]]
    mean_eval_wall = float(np.mean(eval_walls))

    solves_list = []
    depth_list = []
    max_depth_list = []
    horizon_list = []
    veto_list = []
    veto_opp_rate_list = []
    veto_opp_total = 0
    veto_cnt_total = 0
    dc_min_list = []
    dc_med_list = []
    dc_p10_list = []
    dc_max_list = []
    dc_thresh_list = []
    dc_sources: set[str] = set()
    total_plan_steps_total = 0
    wp_trig_total = 0
    wp_used_total = 0
    wp_trig_rates = []
    wp_used_rates = []
    plan_walls = []
    train_walls = []
    qm_spearmans = []
    l2_spearmans = []
    qm_d1s = []
    qm_drands = []
    graph_info = None

    for s in seeds:
        d = per_seed_data[s]
        n_ep = int(d["n_episodes"])
        tel = d.get("telemetry", {})
        if "solves" in tel:
            solves_list.append(float(tel["solves"]) / n_ep)
        elif solves_per_ep_fallback is not None:
            solves_list.append(float(solves_per_ep_fallback))
        if "mean_zoom_depth" in tel:
            depth_list.append(float(tel["mean_zoom_depth"]))
        if "max_zoom_depth" in tel:
            max_depth_list.append(int(tel["max_zoom_depth"]))
        if "mean_horizon" in tel:
            horizon_list.append(float(tel["mean_horizon"]))
        if "veto_rate" in tel:
            veto_list.append(float(tel["veto_rate"]))
        if "veto_rate_of_opportunities" in tel:
            veto_opp_rate_list.append(float(tel["veto_rate_of_opportunities"]))
        if "veto_opportunities" in tel:
            veto_opp_total += int(tel["veto_opportunities"])
        if "veto_count" in tel:
            veto_cnt_total += int(tel["veto_count"])
        if tel.get("direct_cost_min") is not None:
            dc_min_list.append(float(tel["direct_cost_min"]))
        if tel.get("direct_cost_median") is not None:
            dc_med_list.append(float(tel["direct_cost_median"]))
        if tel.get("direct_cost_p10") is not None:
            dc_p10_list.append(float(tel["direct_cost_p10"]))
        if tel.get("direct_cost_max") is not None:
            dc_max_list.append(float(tel["direct_cost_max"]))
        if tel.get("direct_cost_thresh") is not None:
            dc_thresh_list.append(float(tel["direct_cost_thresh"]))
        if tel.get("direct_cost_source") is not None and str(tel["direct_cost_source"]) != "none":
            dc_sources.add(str(tel["direct_cost_source"]))
        if tel.get("total_plan_steps") is not None:
            total_plan_steps_total += int(tel["total_plan_steps"])
        if tel.get("wp_triggered_steps") is not None:
            wp_trig_total += int(tel["wp_triggered_steps"])
        if tel.get("wp_used_steps") is not None:
            wp_used_total += int(tel["wp_used_steps"])
        if tel.get("waypoint_trigger_rate") is not None:
            wp_trig_rates.append(float(tel["waypoint_trigger_rate"]))
        if tel.get("wp_used_rate") is not None:
            wp_used_rates.append(float(tel["wp_used_rate"]))
        if "plan_wall_s" in tel:
            plan_walls.append(float(tel["plan_wall_s"]))
        tr = d.get("train", {})
        if isinstance(tr, dict):
            if tr.get("train_wall_s", 0.0) and float(tr["train_wall_s"]) > 0.0:
                train_walls.append(float(tr["train_wall_s"]))
            qm = tr.get("qm", {})
            if "qm/val_spearman" in qm:
                qm_spearmans.append(float(qm["qm/val_spearman"]))
            if "qm/val_l2_spearman" in qm:
                l2_spearmans.append(float(qm["qm/val_l2_spearman"]))
            if "qm/d1_mean" in qm:
                qm_d1s.append(float(qm["qm/d1_mean"]))
            if "qm/d_rand_mean" in qm:
                qm_drands.append(float(qm["qm/d_rand_mean"]))
        if "graph" in d and graph_info is None:
            graph_info = dict(d["graph"])
            if "nn_edges" in graph_info:
                graph_info["nn_edges_note"] = "k-NN edges only (excludes within-episode consecutive successor edges)"

    arm_obj: dict[str, Any] = {
        "arm_name": per_seed_data[seeds[0]]["arm"],
        "role": role,
        "seeds": list(seeds),
        "n_episodes_per_seed": int(per_seed_data[seeds[0]]["n_episodes"]),
        "receding_horizon": receding_horizon,
        "local_horizon": local_horizon,
        "gd_batch_size": gd_batch_size,
        "per_seed_success_pct": {str(s): float(per_seed_data[s]["success_rate_pct"]) for s in seeds},
        "per_seed_n_success": {str(s): int(per_seed_data[s]["n_success"]) for s in seeds},
        "mean_success_pct": round(m_sr, 2),
        "se_success_pct": round(se_sr, 2),
        "sd_success_pct": round(sd_sr, 2),
        "pooled_n_success": pooled_n,
        "pooled_n_total": pooled_tot,
        "pooled_str": f"{pooled_n}/{pooled_tot}",
        "mean_steps_to_success_seed_avg": mean_steps_seed_avg,
        "mean_steps_to_success_seed_avg_exact": mean_steps_seed_avg_exact,
        "mean_steps_to_success_seed_avg_1dp": mean_steps_seed_avg_1dp,
        "mean_steps_to_success_pooled_weighted": mean_steps_pooled_weighted,
        "per_seed_mean_steps": {
            str(s): (float(per_seed_data[s]["mean_steps_to_success"]) if per_seed_data[s]["mean_steps_to_success"] is not None else None)
            for s in seeds
        },
        "mean_eval_wall_s": round(mean_eval_wall, 2),
        "mean_eval_wall_s_1dp": round(mean_eval_wall, 1),
        "per_seed_eval_wall_s": {str(s): float(per_seed_data[s]["eval_wall_s"]) for s in seeds},
        "sum_total_wall_s": round(float(sum(total_walls)), 2) if total_walls else None,
        "solves_per_ep": round(float(np.mean(solves_list)), 2) if solves_list else None,
        "mean_zoom_depth": round(float(np.mean(depth_list)), 3) if depth_list else None,
        "max_zoom_depth": int(max(max_depth_list)) if max_depth_list else None,
        "mean_horizon_eff": round(float(np.mean(horizon_list)), 3) if horizon_list else (float(local_horizon) if local_horizon else None),
        "mean_veto_rate": round(float(np.mean(veto_list)), 4) if veto_list else None,
        "per_seed_veto_rate": ({str(s): float(per_seed_data[s]["telemetry"]["veto_rate"]) for s in seeds} if veto_list else None),
        "mean_veto_rate_of_opportunities": round(float(np.mean(veto_opp_rate_list)), 4) if veto_opp_rate_list else None,
        "per_seed_veto_rate_of_opportunities": (
            {str(s): float(per_seed_data[s]["telemetry"]["veto_rate_of_opportunities"]) for s in seeds} if veto_opp_rate_list else None
        ),
        "veto_count_total": veto_cnt_total if veto_opp_total > 0 else None,
        "veto_opportunities_total": veto_opp_total if veto_opp_total > 0 else None,
        "total_plan_steps_total": total_plan_steps_total if total_plan_steps_total > 0 else None,
        "wp_triggered_steps_total": wp_trig_total if total_plan_steps_total > 0 else None,
        "wp_used_steps_total": wp_used_total if total_plan_steps_total > 0 else None,
        "waypoint_trigger_rate_mean": round(float(np.mean(wp_trig_rates)), 4) if wp_trig_rates else None,
        "wp_used_rate_mean": round(float(np.mean(wp_used_rates)), 4) if wp_used_rates else None,
        "direct_cost_diagnostics": (
            {
                "source": sorted(dc_sources)[0] if len(dc_sources) == 1 else sorted(dc_sources),
                "min_mean": round(float(np.mean(dc_min_list)), 4),
                "p10_mean": round(float(np.mean(dc_p10_list)), 4),
                "median_mean": round(float(np.mean(dc_med_list)), 4),
                "max_mean": round(float(np.mean(dc_max_list)), 4),
                "thresh_mean": round(float(np.mean(dc_thresh_list)), 4),
                "per_seed_median": {str(s): float(per_seed_data[s]["telemetry"]["direct_cost_median"]) for s in seeds},
                "per_seed_thresh": {str(s): float(per_seed_data[s]["telemetry"]["direct_cost_thresh"]) for s in seeds},
            }
            if dc_med_list
            else None
        ),
        "mean_plan_wall_s": round(float(np.mean(plan_walls)), 2) if plan_walls else None,
        "mean_train_wall_s": round(float(np.mean(train_walls)), 2) if train_walls else None,
        "n_seeds_trained_not_cached": len(train_walls) if train_walls else 0,
        "qm_val_spearman_mean": round(float(np.mean(qm_spearmans)), 4) if qm_spearmans else None,
        "l2_val_spearman_mean": round(float(np.mean(l2_spearmans)), 4) if l2_spearmans else None,
        "qm_d1_mean": round(float(np.mean(qm_d1s)), 4) if qm_d1s else None,
        "qm_d_rand_mean": round(float(np.mean(qm_drands)), 4) if qm_drands else None,
        "graph": graph_info,
        "notes": notes,
    }
    return arm_obj, ep_succ, (m_sr, se_sr)


def summarize_swm_horizon_entry(entry: dict[str, Any]) -> dict[str, Any]:
    ep = [int(x) for x in entry["episode_successes"]]
    assert sum(ep) == int(entry["n_success"]) and len(ep) == int(entry["n_episodes"])
    out: dict[str, Any] = {
        "success_rate_pct": float(entry["success_rate_pct"]),
        "n_success": int(entry["n_success"]),
        "n_episodes": int(entry["n_episodes"]),
        "cem_solves_per_ep": float(entry["cem_solves_per_ep"]),
        "extra_zoom_rate": float(entry["extra_zoom_rate"]),
        "direct_veto_rate": float(entry["direct_veto_rate"]),
        "mean_zoom_depth": float(entry["mean_zoom_depth"]),
        "mean_horizon_eff": float(entry["mean_horizon_eff"]),
        "plan_wall_s_per_ep": float(entry["plan_wall_s_per_ep"]),
        "total_wall_s": float(entry["total_wall_s"]),
    }
    for opt_k in ("total_plan_steps", "wp_triggered_steps", "wp_used_steps", "waypoint_trigger_rate", "wp_used_rate", "direct_veto_count", "veto_rate_of_plans"):
        if opt_k in entry and entry[opt_k] is not None:
            out[opt_k] = int(entry[opt_k]) if opt_k.endswith(("steps", "count")) else float(entry[opt_k])
    return out


def summarize_swm_3seed_unified(base_dir: str, prefix: str) -> tuple[dict[str, Any], dict[str, dict[int, list[int]]]]:
    per_seed = {s: load_json(os.path.join(base_dir, f"{prefix}_s{s}", "summary.json")) for s in SEEDS_3}
    horizons_out: dict[str, Any] = {}
    ep_by_h: dict[str, dict[int, list[int]]] = {}
    for h in ("h25", "h50", "h75"):
        srs = [float(per_seed[s]["results"][h]["success_rate_pct"]) for s in SEEDS_3]
        m_sr, se_sr, sd_sr = mean_se(srs)
        pooled_n = sum(int(per_seed[s]["results"][h]["n_success"]) for s in SEEDS_3)
        pooled_tot = sum(int(per_seed[s]["results"][h]["n_episodes"]) for s in SEEDS_3)
        ep_by_h[h] = {s: [int(x) for x in per_seed[s]["results"][h]["episode_successes"]] for s in SEEDS_3}
        horizons_out[h] = {
            "per_seed_success_pct": {str(s): float(per_seed[s]["results"][h]["success_rate_pct"]) for s in SEEDS_3},
            "per_seed_n_success": {str(s): int(per_seed[s]["results"][h]["n_success"]) for s in SEEDS_3},
            "mean_success_pct": round(m_sr, 2),
            "se_success_pct": round(se_sr, 2),
            "sd_success_pct": round(sd_sr, 2),
            "pooled_n_success": pooled_n,
            "pooled_n_total": pooled_tot,
            "pooled_str": f"{pooled_n}/{pooled_tot}",
            "mean_cem_solves_per_ep": round(float(np.mean([per_seed[s]["results"][h]["cem_solves_per_ep"] for s in SEEDS_3])), 2),
            "mean_extra_zoom_rate": round(float(np.mean([per_seed[s]["results"][h]["extra_zoom_rate"] for s in SEEDS_3])), 4),
            "mean_zoom_depth": round(float(np.mean([per_seed[s]["results"][h]["mean_zoom_depth"] for s in SEEDS_3])), 3),
            "mean_horizon_eff": round(float(np.mean([per_seed[s]["results"][h]["mean_horizon_eff"] for s in SEEDS_3])), 3),
            "mean_plan_wall_s_per_ep": round(float(np.mean([per_seed[s]["results"][h]["plan_wall_s_per_ep"] for s in SEEDS_3])), 3),
            "mean_total_wall_s": round(float(np.mean([per_seed[s]["results"][h]["total_wall_s"] for s in SEEDS_3])), 2),
        }
    train_walls = [float(per_seed[s]["train"]["train_wall_s"]) for s in SEEDS_3]
    qm_spears = [float(per_seed[s]["train"]["qm"]["qm/val_spearman"]) for s in SEEDS_3]
    qm_d1s = [float(per_seed[s]["train"]["qm"]["qm/d1_mean"]) for s in SEEDS_3]
    qm_drands = [float(per_seed[s]["train"]["qm"]["qm/d_rand_mean"]) for s in SEEDS_3]
    out = {
        "arm_name": "ZoomJEPA_v2_Unified",
        "role": "main",
        "seeds": list(SEEDS_3),
        "n_episodes_per_seed": 100,
        "rev_leak": float(per_seed[42]["rev_leak"]),
        "strict_rh5": bool(per_seed[42]["strict_rh5"]),
        "mean_train_wall_s": round(float(np.mean(train_walls)), 2),
        "qm_val_spearman_mean": round(float(np.mean(qm_spears)), 4),
        "qm_val_spearman_per_seed": {str(s): float(per_seed[s]["train"]["qm"]["qm/val_spearman"]) for s in SEEDS_3},
        "l2_val_spearman": float(per_seed[42]["train"]["qm"]["qm/val_l2_spearman"]),
        "qm_d1_mean": round(float(np.mean(qm_d1s)), 4),
        "qm_d_rand_mean": round(float(np.mean(qm_drands)), 4),
        "horizons": horizons_out,
    }
    return out, ep_by_h


def summarize_swm_3seed_4k_h75(
    base_dir: str,
    prefix: str,
    *,
    arm_name: str,
    display_label: str,
    role: str = "4k_parity_main",
    expected_eval_episodes: list[int] | None = None,
    expected_eval_starts: list[int] | None = None,
    notes: str = "",
) -> tuple[dict[str, Any], dict[int, list[int]], float]:
    per_seed = {s: load_json(os.path.join(base_dir, f"{prefix}_s{s}", "summary.json")) for s in SEEDS_3}
    for s in SEEDS_3:
        d = per_seed[s]
        assert d["disjoint_from_train_verified"] is True, f"Train overlap in {prefix}_s{s}"
        assert d["disjoint_from_orig_test_verified"] is True, f"Orig test overlap in {prefix}_s{s}"
        assert int(d["n_train_eps"]) == 4000, f"Expected 4000 train eps in {prefix}_s{s}"
        assert int(d["n_eval_eps"]) == 100, f"Expected 100 eval eps in {prefix}_s{s}"
    assert per_seed[42]["eval_episodes"] == per_seed[43]["eval_episodes"] == per_seed[44]["eval_episodes"]
    assert per_seed[42]["eval_starts"] == per_seed[43]["eval_starts"] == per_seed[44]["eval_starts"]
    if expected_eval_episodes is not None:
        assert per_seed[42]["eval_episodes"] == expected_eval_episodes, f"eval_episodes mismatch for {prefix}"
    if expected_eval_starts is not None:
        assert per_seed[42]["eval_starts"] == expected_eval_starts, f"eval_starts mismatch for {prefix}"

    ep_succ: dict[int, list[int]] = {}
    per_seed_metrics: dict[str, Any] = {}
    for s in SEEDS_3:
        h75 = per_seed[s]["results"]["h75"]
        per_seed_metrics[str(s)] = summarize_swm_horizon_entry(h75)
        ep_succ[s] = [int(x) for x in h75["episode_successes"]]

    srs = [float(per_seed[s]["results"]["h75"]["success_rate_pct"]) for s in SEEDS_3]
    m_sr, se_sr, sd_sr = mean_se(srs)
    pooled_n = sum(int(per_seed[s]["results"]["h75"]["n_success"]) for s in SEEDS_3)
    pooled_tot = sum(int(per_seed[s]["results"]["h75"]["n_episodes"]) for s in SEEDS_3)
    eval_walls = [float(per_seed[s]["results"]["h75"]["total_wall_s"]) for s in SEEDS_3]
    job_walls = [float(per_seed[s]["wall_s"]) for s in SEEDS_3]
    sum_job_wall = round(float(sum(job_walls)), 2)
    h_maxs = [float(per_seed[s]["h_max_self_cal"]) for s in SEEDS_3]
    d_rand_trains = [float(per_seed[s]["qm_d_rand_train"]) for s in SEEDS_3]
    loaded_from_cache = all(bool(per_seed[s]["train"].get("loaded_from_cache", False)) for s in SEEDS_3)
    train_walls = [float(per_seed[s]["train"]["train_wall_s"]) for s in SEEDS_3 if "train_wall_s" in per_seed[s]["train"]]
    qm_spears = [float(per_seed[s]["train"]["qm"]["qm/val_spearman"]) for s in SEEDS_3]
    qm_d1s = [float(per_seed[s]["train"]["qm"]["qm/d1_mean"]) for s in SEEDS_3]
    qm_drands = [float(per_seed[s]["train"]["qm"]["qm/d_rand_mean"]) for s in SEEDS_3]

    h75_out = {
        "per_seed_success_pct": {str(s): float(per_seed[s]["results"]["h75"]["success_rate_pct"]) for s in SEEDS_3},
        "per_seed_n_success": {str(s): int(per_seed[s]["results"]["h75"]["n_success"]) for s in SEEDS_3},
        "mean_success_pct": round(m_sr, 2),
        "se_success_pct": round(se_sr, 2),
        "sd_success_pct": round(sd_sr, 2),
        "pooled_n_success": pooled_n,
        "pooled_n_total": pooled_tot,
        "pooled_str": f"{pooled_n}/{pooled_tot}",
        "mean_cem_solves_per_ep": round(float(np.mean([per_seed[s]["results"]["h75"]["cem_solves_per_ep"] for s in SEEDS_3])), 2),
        "mean_waypoint_trigger_rate": round(float(np.mean([per_seed[s]["results"]["h75"]["waypoint_trigger_rate"] for s in SEEDS_3])), 4),
        "mean_wp_used_rate": round(float(np.mean([per_seed[s]["results"]["h75"]["wp_used_rate"] for s in SEEDS_3])), 4),
        "mean_extra_zoom_rate": round(float(np.mean([per_seed[s]["results"]["h75"]["extra_zoom_rate"] for s in SEEDS_3])), 4),
        "mean_zoom_depth": round(float(np.mean([per_seed[s]["results"]["h75"]["mean_zoom_depth"] for s in SEEDS_3])), 3),
        "mean_horizon_eff": round(float(np.mean([per_seed[s]["results"]["h75"]["mean_horizon_eff"] for s in SEEDS_3])), 3),
        "mean_plan_wall_s_per_ep": round(float(np.mean([per_seed[s]["results"]["h75"]["plan_wall_s_per_ep"] for s in SEEDS_3])), 3),
        "per_seed_eval_wall_s": {str(s): float(per_seed[s]["results"]["h75"]["total_wall_s"]) for s in SEEDS_3},
        "mean_eval_wall_s": round(float(np.mean(eval_walls)), 2),
        "per_seed_job_wall_s": {str(s): float(per_seed[s]["wall_s"]) for s in SEEDS_3},
        "mean_job_wall_s": round(float(np.mean(job_walls)), 2),
        "sum_job_wall_s": sum_job_wall,
        "per_seed_h_max_self_cal": {str(s): float(per_seed[s]["h_max_self_cal"]) for s in SEEDS_3},
        "mean_h_max_self_cal": round(float(np.mean(h_maxs)), 4),
        "per_seed_qm_d_rand_train": {str(s): float(per_seed[s]["qm_d_rand_train"]) for s in SEEDS_3},
        "per_seed_metrics": per_seed_metrics,
    }
    out = {
        "arm_name": arm_name,
        "display_label": display_label,
        "role": role,
        "seeds": list(SEEDS_3),
        "n_train_eps": 4000,
        "n_train_blocks": int(per_seed[42]["n_train_blocks"]),
        "n_episodes_per_seed": 100,
        "latents_filename": str(per_seed[42]["latents_filename"]),
        "eval_episodes_source": str(per_seed[42]["eval_episodes_source"]),
        "disjoint_from_train_verified": True,
        "disjoint_from_orig_test_verified": True,
        "receding_horizon": int(per_seed[42]["receding_horizon"]),
        "rev_leak": float(per_seed[42]["rev_leak"]),
        "strict_rh5": bool(per_seed[42]["strict_rh5"]),
        "loaded_from_cache": loaded_from_cache,
        "zero_retraining_zero_retuning": loaded_from_cache,
        "mean_train_wall_s": round(float(np.mean(train_walls)), 2) if train_walls else 0.0,
        "per_seed_train_wall_s": ({str(s): float(per_seed[s]["train"]["train_wall_s"]) for s in SEEDS_3} if train_walls else None),
        "per_seed_ckpt_paths": ({str(s): str(per_seed[s]["train"]["ckpt_path"]) for s in SEEDS_3} if loaded_from_cache else None),
        "qm_val_spearman_mean": round(float(np.mean(qm_spears)), 4),
        "qm_val_spearman_per_seed": {str(s): float(per_seed[s]["train"]["qm"]["qm/val_spearman"]) for s in SEEDS_3},
        "l2_val_spearman": float(per_seed[42]["train"]["qm"]["qm/val_l2_spearman"]),
        "qm_d1_mean": round(float(np.mean(qm_d1s)), 4),
        "qm_d_rand_mean": round(float(np.mean(qm_drands)), 4),
        "mean_h_max_self_cal": round(float(np.mean(h_maxs)), 4),
        "per_seed_h_max_self_cal": {str(s): float(per_seed[s]["h_max_self_cal"]) for s in SEEDS_3},
        "mean_success_pct": h75_out["mean_success_pct"],
        "se_success_pct": h75_out["se_success_pct"],
        "pooled_str": h75_out["pooled_str"],
        "mean_eval_wall_s": h75_out["mean_eval_wall_s"],
        "sum_job_wall_s": sum_job_wall,
        "horizons": {"h75": h75_out},
        "notes": notes,
    }
    return out, ep_succ, sum_job_wall


def summarize_swm_shorthops_k8_4k_h75(
    raw: dict[str, Any],
    *,
    display_label: str,
    role: str = "4k_parity_main",
    expected_eval_episodes: list[int] | None = None,
    expected_eval_starts: list[int] | None = None,
    direct_cost_source: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    assert raw["disjoint_from_train_verified"] is True
    assert raw["disjoint_from_orig_test_verified"] is True
    assert int(raw["n_train_eps"]) == 4000
    assert int(raw["n_eval_eps"]) == 100
    if expected_eval_episodes is not None:
        assert raw["eval_episodes"] == expected_eval_episodes
    if expected_eval_starts is not None:
        assert raw["eval_starts"] == expected_eval_starts
    h75 = summarize_swm_horizon_entry(raw["results"]["h75"])
    out: dict[str, Any] = {
        "display_label": display_label,
        "role": role,
        "n_train_eps": int(raw["n_train_eps"]),
        "n_train_blocks": int(raw["n_train_blocks"]),
        "latents_filename": str(raw["latents_filename"]),
        "eval_episodes_source": str(raw["eval_episodes_source"]),
        "disjoint_from_train_verified": True,
        "disjoint_from_orig_test_verified": True,
        "veto_mode": str(raw["veto_mode"]),
        "veto_allowed": bool(raw["veto_allowed"]),
        "attach_k": int(raw["attach_k"]),
        "charge_goal_dist": bool(raw["charge_goal_dist"]),
        "hop_h": int(raw["hop_h"]),
        "margin_m": int(raw["margin_m"]),
        "receding_horizon": int(raw["receding_horizon"]),
        "seeds": [42],
        "eval_wall_s": float(h75["total_wall_s"]),
        "job_wall_s": float(raw["wall_s"]),
        "wall_s": float(raw["wall_s"]),
        "horizons": {"h75": h75},
        "notes": notes,
    }
    if direct_cost_source is not None:
        out["direct_cost_source"] = direct_cost_source
    return out


def summarize_swm_shorthops_k8_4k_3seed_h75(
    seed_paths: dict[int, str],
    *,
    arm_name: str,
    display_label: str,
    role: str = "4k_parity_main_3seed",
    expected_eval_episodes: list[int] | None = None,
    expected_eval_starts: list[int] | None = None,
    direct_cost_source: str | None = None,
    notes: str = "",
) -> tuple[dict[str, Any], dict[int, list[int]], float, float]:
    per_seed = {s: load_json(seed_paths[s]) for s in SEEDS_3}
    for s in SEEDS_3:
        d = per_seed[s]
        assert int(d["seed"]) == s, f"Seed mismatch in {seed_paths[s]}: {d['seed']} != {s}"
        assert d["disjoint_from_train_verified"] is True, f"Train overlap in {seed_paths[s]}"
        assert d["disjoint_from_orig_test_verified"] is True, f"Orig test overlap in {seed_paths[s]}"
        assert int(d["n_train_eps"]) == 4000
        assert int(d["n_eval_eps"]) == 100
        assert int(d["attach_k"]) == 8 and bool(d["charge_goal_dist"]) is True
        assert int(d["hop_h"]) == 5 and int(d["margin_m"]) == 2 and int(d["receding_horizon"]) == 5
    assert per_seed[42]["eval_episodes"] == per_seed[43]["eval_episodes"] == per_seed[44]["eval_episodes"]
    assert per_seed[42]["eval_starts"] == per_seed[43]["eval_starts"] == per_seed[44]["eval_starts"]
    if expected_eval_episodes is not None:
        assert per_seed[42]["eval_episodes"] == expected_eval_episodes
    if expected_eval_starts is not None:
        assert per_seed[42]["eval_starts"] == expected_eval_starts

    ep_succ: dict[int, list[int]] = {}
    per_seed_metrics: dict[str, Any] = {}
    for s in SEEDS_3:
        h75 = per_seed[s]["results"]["h75"]
        per_seed_metrics[str(s)] = summarize_swm_horizon_entry(h75)
        ep_succ[s] = [int(x) for x in h75["episode_successes"]]

    srs = [float(per_seed[s]["results"]["h75"]["success_rate_pct"]) for s in SEEDS_3]
    m_sr, se_sr, sd_sr = mean_se(srs)
    pooled_n = sum(int(per_seed[s]["results"]["h75"]["n_success"]) for s in SEEDS_3)
    pooled_tot = sum(int(per_seed[s]["results"]["h75"]["n_episodes"]) for s in SEEDS_3)
    eval_walls = [float(per_seed[s]["results"]["h75"]["total_wall_s"]) for s in SEEDS_3]
    job_walls = [float(per_seed[s]["wall_s"]) for s in SEEDS_3]
    sum_job_wall = round(float(sum(job_walls)), 2)
    sum_s43_s44_job_wall = round(float(per_seed[43]["wall_s"]) + float(per_seed[44]["wall_s"]), 2)
    task_pct = np.mean([ep_succ[s] for s in SEEDS_3], axis=0) * 100.0

    h75_out = {
        "per_seed_success_pct": {str(s): float(per_seed[s]["results"]["h75"]["success_rate_pct"]) for s in SEEDS_3},
        "per_seed_n_success": {str(s): int(per_seed[s]["results"]["h75"]["n_success"]) for s in SEEDS_3},
        "mean_success_pct": round(m_sr, 2),
        "se_success_pct": round(se_sr, 2),
        "sd_success_pct": round(sd_sr, 2),
        "ci95_episode_bootstrap_10k_pct": episode_bootstrap_ci95(task_pct),
        "pooled_n_success": pooled_n,
        "pooled_n_total": pooled_tot,
        "pooled_str": f"{pooled_n}/{pooled_tot}",
        "mean_cem_solves_per_ep": round(float(np.mean([per_seed[s]["results"]["h75"]["cem_solves_per_ep"] for s in SEEDS_3])), 2),
        "mean_waypoint_trigger_rate": round(float(np.mean([per_seed[s]["results"]["h75"]["waypoint_trigger_rate"] for s in SEEDS_3])), 4),
        "mean_wp_used_rate": round(float(np.mean([per_seed[s]["results"]["h75"]["wp_used_rate"] for s in SEEDS_3])), 4),
        "mean_direct_veto_rate": round(float(np.mean([per_seed[s]["results"]["h75"]["direct_veto_rate"] for s in SEEDS_3])), 4),
        "mean_veto_rate_of_plans": round(float(np.mean([per_seed[s]["results"]["h75"]["veto_rate_of_plans"] for s in SEEDS_3])), 4),
        "mean_zoom_depth": round(float(np.mean([per_seed[s]["results"]["h75"]["mean_zoom_depth"] for s in SEEDS_3])), 3),
        "mean_horizon_eff": round(float(np.mean([per_seed[s]["results"]["h75"]["mean_horizon_eff"] for s in SEEDS_3])), 3),
        "mean_plan_wall_s_per_ep": round(float(np.mean([per_seed[s]["results"]["h75"]["plan_wall_s_per_ep"] for s in SEEDS_3])), 3),
        "per_seed_eval_wall_s": {str(s): float(per_seed[s]["results"]["h75"]["total_wall_s"]) for s in SEEDS_3},
        "mean_eval_wall_s": round(float(np.mean(eval_walls)), 2),
        "per_seed_job_wall_s": {str(s): float(per_seed[s]["wall_s"]) for s in SEEDS_3},
        "mean_job_wall_s": round(float(np.mean(job_walls)), 2),
        "sum_job_wall_s": sum_job_wall,
        "sum_s43_s44_job_wall_s": sum_s43_s44_job_wall,
        "per_seed_metrics": per_seed_metrics,
    }
    out: dict[str, Any] = {
        "arm_name": arm_name,
        "display_label": display_label,
        "role": role,
        "seeds": list(SEEDS_3),
        "n_train_eps": 4000,
        "n_train_blocks": int(per_seed[42]["n_train_blocks"]),
        "n_episodes_per_seed": 100,
        "latents_filename": str(per_seed[42]["latents_filename"]),
        "eval_episodes_source": str(per_seed[42]["eval_episodes_source"]),
        "disjoint_from_train_verified": True,
        "disjoint_from_orig_test_verified": True,
        "veto_mode": str(per_seed[42]["veto_mode"]),
        "veto_allowed": bool(per_seed[42]["veto_allowed"]),
        "attach_k": 8,
        "charge_goal_dist": True,
        "hop_h": 5,
        "margin_m": 2,
        "receding_horizon": 5,
        "mean_success_pct": h75_out["mean_success_pct"],
        "se_success_pct": h75_out["se_success_pct"],
        "ci95_episode_bootstrap_10k_pct": h75_out["ci95_episode_bootstrap_10k_pct"],
        "pooled_str": h75_out["pooled_str"],
        "mean_cem_solves_per_ep": h75_out["mean_cem_solves_per_ep"],
        "mean_wp_used_rate": h75_out["mean_wp_used_rate"],
        "mean_eval_wall_s": h75_out["mean_eval_wall_s"],
        "sum_job_wall_s": sum_job_wall,
        "sum_s43_s44_job_wall_s": sum_s43_s44_job_wall,
        "horizons": {"h75": h75_out},
        "notes": notes,
    }
    if direct_cost_source is not None:
        out["direct_cost_source"] = direct_cost_source
    return out, ep_succ, sum_job_wall, sum_s43_s44_job_wall


def build_param_counts() -> dict[str, Any]:
    out: dict[str, Any] = {
        "source_file": "src/zoom_jepa/models.py",
        "hyperparameters": {
            "qm_hidden_dim": 512,
            "qm_n_blocks": 3,
            "qm_num_groups": 64,
            "qm_group_size": 8,
            "qm_rev_leak_unified": 0.05,
            "flow_hidden_dim": 512,
            "flow_n_blocks": 4,
            "flow_adaln_gate_bias_init": 0.5,
            "flow_num_samples_K": 8,
            "flow_ode_steps": 8,
            "flow_ode_integrator": "7 second-order Heun steps + 1 final Euler step (15 sequential velocity evaluations)",
            "flow_tau_sampling": "logit_normal (sigmoid(N(0,1)))",
            "flow_training_jitter": "3% z_b Gaussian jitter on 25% of samples per batch; +-15% uniform d_hat jitter on 100% of samples (first 90% of steps)",
            "midpoint_selection_lambda_bal": 0.35,
            "midpoint_selection_lambda_shrink": 1.0,
            "mse_hidden_dim": 512,
            "mse_n_blocks": 4,
            "max_depth_by_benchmark": {"pusht": 5, "tworoom": 5, "antmaze": 6, "cube": 4, "fourroom": 5},
        },
        "empirical_midpoint_latency_rtx5090_eager_pytorch": {
            "hardware": "Local NVIDIA GeForce RTX 5090 (eager PyTorch, no torch.compile; faster than Modal A100-40GB)",
            "D=192": {
                "sample_candidates_K8_ode8_gpu_median_ms": 14.16,
                "sample_candidates_K8_ode8_gpu_min_ms": 13.77,
                "best_midpoint_total_gpu_median_ms": 15.64,
                "best_midpoint_total_gpu_min_ms": 15.02,
                "sample_candidates_cpu_median_ms": 14.40,
                "best_midpoint_total_cpu_median_ms": 15.36,
            },
            "D=384": {
                "sample_candidates_K8_ode8_gpu_median_ms": 14.03,
                "sample_candidates_K8_ode8_gpu_min_ms": 12.93,
                "best_midpoint_total_gpu_median_ms": 15.48,
                "best_midpoint_total_gpu_min_ms": 14.59,
                "sample_candidates_cpu_median_ms": 17.37,
                "best_midpoint_total_cpu_median_ms": 18.95,
            },
            "note": "~15 ms per eager midpoint bisection (15 sequential forward passes + quasimetric scoring), negligible relative to multi-second local GD/CEM solves; do NOT claim '< 1 ms'.",
        },
        "by_latent_dim": {},
        "reference_check_unused_in_paper": {},
    }
    for D, used_on, target_bucket in [
        (192, ["Push-T", "TwoRoom", "OGBench-Cube", "FourRoom Distractors"], "by_latent_dim"),
        (384, ["Visual AntMaze"], "by_latent_dim"),
        (256, ["Unused in evaluated benchmarks; internal reference only"], "reference_check_unused_in_paper"),
    ]:
        qm = QuasimetricStepDistance(latent_dim=D, hidden_dim=512, n_blocks=3, num_groups=64, group_size=8, rev_leak=0.05)
        fl = ConditionalMidpointFlow(latent_dim=D, hidden_dim=512, n_blocks=4)
        ms = DeterministicMSEMidpoint(latent_dim=D, hidden_dim=512, n_blocks=4)
        q_p = sum(p.numel() for p in qm.parameters())
        f_p = sum(p.numel() for p in fl.parameters())
        m_p = sum(p.numel() for p in ms.parameters())
        tot_p = q_p + f_p
        tot_mse_p = q_p + m_p
        out[target_bucket][f"D={D}"] = {
            "latent_dim": D,
            "used_on_benchmarks": used_on,
            "quasimetric_params": q_p,
            "quasimetric_params_M": round(q_p / 1e6, 2),
            "flow_params": f_p,
            "flow_params_M": round(f_p / 1e6, 2),
            "total_zoom_jepa_params": tot_p,
            "total_zoom_jepa_params_M": round(tot_p / 1e6, 2),
            "total_zoom_jepa_fp32_mb": round(tot_p * 4 / 1e6, 2),
            "mse_ablation_midpoint_params": m_p,
            "mse_ablation_midpoint_params_M": round(m_p / 1e6, 2),
            "total_zoom_jepa_mse_params": tot_mse_p,
            "total_zoom_jepa_mse_params_M": round(tot_mse_p / 1e6, 2),
            "note_mse_vs_flow_params": (
                "DeterministicMSEMidpoint shares hidden_dim=512 and n_blocks=4 ResMLP blocks without "
                "AdaLN modulation or sinusoidal time embeddings, so Flow has extra conditioning weights."
            ),
        }
    return out


def main() -> None:
    m_swm_stage = load_json("results/zoom_jepa/stage_manifest.json")
    m_swm_enc = load_json("results/zoom_jepa/encode_manifest.json")
    m_swm_enc_4k = load_json("results/zoom_jepa/encode_4k_manifest.json")
    m_gifs_v2 = load_json("results/gifs_v2/gif_manifest_v2.json")
    m_am_stage42 = load_json("results/zoom_antmaze/stage_manifest.json")
    m_am_enc42 = load_json("results/zoom_antmaze/encode_manifest.json")
    m_am_enc4344 = load_json("results/zoom_antmaze/encode_manifest_s43_s44.json")
    m_cb_stage = load_json("results/zoom_cube/stage_manifest.json")
    m_cb_enc = load_json("results/zoom_cube/encode_manifest.json")
    m_fr_stage = load_json("results/zoom_fourroom/stage_manifest.json")
    m_fr_enc = load_json("results/zoom_fourroom/encode_manifest.json")

    published = {
        "source_hjepa": "Zhang et al. (2026a), H-JEPA (arXiv:2610.06805), Figure 6 (3 seeds: 42, 43, 44)",
        "source_hwm": "Zhang et al. (2026b), Hierarchical Planning with Latent World Models (CoRL 2026, arXiv:2604.03208)",
        "source_shorthops": "Oved & Wolf (2026), Short Hops, Long Plans (arXiv:2612.11606)",
        "antmaze": {
            "Flat_LeWM": {"mean_pct": 18.0, "se_pct": 3.5, "n_seeds": 3},
            "H_JEPA_3": {"mean_pct": 73.3, "se_pct": 3.5, "n_seeds": 3},
        },
        "cube": {
            "Flat_LeWM": {"mean_pct": 32.0, "se_pct": 6.1, "n_seeds": 3},
            "H_JEPA_3": {"mean_pct": 60.0, "se_pct": 5.0, "n_seeds": 3},
            "H_JEPA_4": {"mean_pct": 62.7, "se_pct": 2.4, "n_seeds": 3},
        },
        "fourroom": {
            "Flat_LeWM": {"mean_pct": 40.7, "se_pct": 6.8, "n_seeds": 3},
            "H_JEPA_2": {"mean_pct": 81.3, "se_pct": 6.7, "n_seeds": 3},
            "H_JEPA_3": {"mean_pct": 96.0, "se_pct": 1.1, "n_seeds": 3},
            "HWM_3": {"mean_pct": 99.3, "se_pct": 0.7, "n_seeds": 3},
        },
        "pusht_shorthops_ref_note": (
            "Oved & Wolf (2026, arXiv:2612.11606, Sec. 6 Table 4 & App. G Table 11) evaluated ShortHops on ~4k Push-T & TwoRoom "
            "episodes across 3 world-model seeds (released checkpoint + 2 retrained 10-epoch seeds): LeWM Push-T h75 73.7% "
            "(released ckpt alone 68%, retrained 75%/78%; direct 18.3%); LeWM TwoRoom h75 85.0% (released ckpt alone 83%, "
            "retrained 85%/87%; direct 41.0%). Our matched 4,000-episode parity sweep evaluates both 3-seed ShortHops (re-impl., k=8) "
            "and 3-seed Zoom-JEPA v2 on identical released frozen LeWM checkpoints and identical disjoint n=100 held-out splits."
        ),
        "shorthops_published_arxiv_2612_11606": {
            "source_verified": "Live primary-source audit of arXiv:2612.11606v1 (19 pp.)",
            "table4_and_table11_lewm_h75_3seed": {
                "pusht": {
                    "direct_pct": 18.3,
                    "dist_pct": 66.3,
                    "ours_pct": 73.7,
                    "per_seed_rel_7_11_pct": [68.0, 75.0, 78.0],
                    "released_ckpt_only_pct": 68.0,
                    "ci95_gain_pp": [47, 63],
                },
                "tworoom": {
                    "direct_pct": 41.0,
                    "dist_pct": 40.3,
                    "ours_pct": 85.0,
                    "per_seed_rel_7_11_pct": [83.0, 85.0, 87.0],
                    "released_ckpt_only_pct": 83.0,
                    "ci95_gain_pp": [36, 52],
                },
            },
            "table17_hamjepa_pusht_seed3072_n200": {
                "model": "HamJEPA PushT (seed 3072, n=200 paired episodes; NOT LeWM)",
                "ours_h5_m2_veto_k8": {"h50_pct": 74.5, "h75_pct": 60.0},
                "half_data_ablation": {"h50_pct": 64.0, "h75_pct": 54.0},
                "hop_length_h3": {
                    "h50_pct": 57.0,
                    "h75_pct": 50.0,
                    "note": "App. N p. 19 explicitly notes changing h jointly changes graph hop length, CEM prediction horizon, and executed plan length (h=H=RH=3); does NOT isolate execution truncation with fixed H=5.",
                },
                "hop_length_h7": {"h50_pct": 54.0, "h75_pct": 39.5},
            },
        },
    }

    # ==================== 1. PUSH-T ====================
    pt_v1 = load_json("results/zoom_jepa/zoom_jepa_pusht_v1/summary.json")
    pt_v2_aud = load_json("results/zoom_jepa/zoom_jepa_pusht_v2_audit/summary.json")
    pt_flat_rh3 = load_json("results/zoom_jepa/harden_pusht_flat_rh3/summary.json")
    pt_sh_ev_rh5 = load_json("results/zoom_jepa/harden_pusht_shorthops_exactveto_rh5/summary.json")
    pt_sh_ev_rh3 = load_json("results/zoom_jepa/harden_pusht_shorthops_exactveto_rh3/summary.json")
    pt_sh_k8 = load_json("results/zoom_jepa/pusht_shorthops_k8_h75/summary.json")
    pt_sh_k8_4k_raw = load_json("results/zoom_jepa/pusht_shorthops_k8_4k_h75/summary.json")
    pt_zoom_rh5 = load_json("results/zoom_jepa/harden_pusht_zoom_v2_rh5_strict_s42/summary.json")
    pt_uni, pt_uni_eps = summarize_swm_3seed_unified("results/zoom_jepa", "harden_pusht_zoom_v2_unified")
    pt_sh_k8_4k = summarize_swm_shorthops_k8_4k_h75(
        pt_sh_k8_4k_raw,
        display_label="ShortHops (re-impl., k=8, 4k, s42)",
        role="4k_parity_s42",
        direct_cost_source="solver_costs (CEMSolver mean elite squared L2 cost)",
        notes="Seed-42 ShortHops re-implementation (k=8 start/goal attachment + dg/d1 charging + exact CEM veto) on 4,000 train episodes (101,375 blocks), paired on identical n=100 Push-T h=75 split.",
    )
    pt_sh_k8_4k_3s, pt_sh_k8_4k_3s_eps, pt_sh_k8_4k_3s_job_wall, pt_sh_k8_4k_s4344_wall = summarize_swm_shorthops_k8_4k_3seed_h75(
        {
            42: "results/zoom_jepa/pusht_shorthops_k8_4k_h75/summary.json",
            43: "results/zoom_jepa/pusht_shorthops_k8_4k_h75_s43/summary.json",
            44: "results/zoom_jepa/pusht_shorthops_k8_4k_h75_s44/summary.json",
        },
        arm_name="ShortHops_Reimpl_k8_4k_3seed",
        display_label="ShortHops (re-impl., k=8, 4k, 3-seed)",
        expected_eval_episodes=pt_sh_k8_4k_raw["eval_episodes"],
        expected_eval_starts=pt_sh_k8_4k_raw["eval_starts"],
        direct_cost_source="solver_costs (CEMSolver mean elite squared L2 cost)",
        notes="3-seed (s42/43/44) ShortHops re-implementation (k=8 + dg/d1 + exact CEM veto) on 4,000 train episodes (101,375 blocks), paired on identical n=100 Push-T h=75 split.",
    )
    pt_zm_4k, pt_zm_4k_eps, pt_zm_4k_job_wall = summarize_swm_3seed_4k_h75(
        "results/zoom_jepa",
        "pusht_zoom_v2_4k_h75",
        arm_name="ZoomJEPA_v2_4k",
        display_label="Zoom-JEPA v2 (4k, 3-seed)",
        expected_eval_episodes=pt_sh_k8_4k_raw["eval_episodes"],
        expected_eval_starts=pt_sh_k8_4k_raw["eval_starts"],
        notes="3-seed Zoom-JEPA v2 trained on matched 4,000-episode Push-T latent cache (101,375 blocks), evaluated on identical n=100 h=75 split.",
    )
    pt_sh_k8_4k_eps = [int(x) for x in pt_sh_k8_4k_raw["results"]["h75"]["episode_successes"]]
    pt_flat_h75_eps = [int(x) for x in pt_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"]]
    pt_sh_k8_2k_eps = [int(x) for x in pt_sh_k8["results"]["h75"]["episode_successes"]]

    pusht_arms = {
        "Flat_LeWM_CEM_RH5": {
            "role": "main",
            "receding_horizon": 5,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(pt_v1["results_100pct"]["Flat_LeWM_CEM"][h]) for h in ("h25", "h50", "h75")},
        },
        "Flat_LeWM_CEM_RH3": {
            "role": "replan_parity_ablation",
            "receding_horizon": 3,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(pt_flat_rh3["results"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_TrueExactVeto_RH5": {
            "role": "main",
            "veto_mode": "exact_cost",
            "direct_cost_source": "solver_costs (CEMSolver returns mean elite squared L2 cost)",
            "receding_horizon": 5,
            "seeds": [42],
            "graph": {
                "n_nodes": 50174,
                "nn_edges": int(pt_v2_aud["diagnostics"]["reachability_std_k8_cut2"]["nn_edges"]),
                "nn_edges_note": "k-NN edges only (excludes within-episode consecutive successor edges)",
                "reachable_pct": float(pt_v2_aud["diagnostics"]["reachability_std_k8_cut2"]["reachable_pct"]),
                "median_d_rem": float(pt_v2_aud["diagnostics"]["reachability_std_k8_cut2"]["median_d_rem"]),
            },
            "horizons": {h: summarize_swm_horizon_entry(pt_sh_ev_rh5["results"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_TrueExactVeto_RH3": {
            "role": "replan_parity_ablation",
            "veto_mode": "exact_cost",
            "direct_cost_source": "solver_costs",
            "receding_horizon": 3,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(pt_sh_ev_rh3["results"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_Reimpl_k8_2k_RH5": {
            "display_label": "ShortHops (re-impl., k=8, 2k)",
            "role": "k8_verbatim_parity",
            "n_train_eps": 2000,
            "veto_mode": str(pt_sh_k8["veto_mode"]),
            "veto_allowed": bool(pt_sh_k8["veto_allowed"]),
            "attach_k": int(pt_sh_k8["attach_k"]),
            "charge_goal_dist": bool(pt_sh_k8["charge_goal_dist"]),
            "hop_h": int(pt_sh_k8["hop_h"]),
            "margin_m": int(pt_sh_k8["margin_m"]),
            "direct_cost_source": "solver_costs (CEMSolver mean elite squared L2 cost)",
            "receding_horizon": int(pt_sh_k8["receding_horizon"]),
            "seeds": [42],
            "eval_wall_s": float(pt_sh_k8["results"]["h75"]["total_wall_s"]),
            "job_wall_s": float(pt_sh_k8["wall_s"]),
            "wall_s": float(pt_sh_k8["wall_s"]),
            "horizons": {"h75": summarize_swm_horizon_entry(pt_sh_k8["results"]["h75"])},
            "notes": "ShortHops re-implementation matching Oved & Wolf (2026) short_hops/solver.py k=8 start/goal attachment + dg/d1 charging + exact CEM veto (2,000 train episodes).",
        },
        "ShortHops_Reimpl_k8_4k_RH5": pt_sh_k8_4k,
        "ShortHops_Reimpl_k8_4k_3seed_RH5": pt_sh_k8_4k_3s,
        "ZoomJEPA_v2_Unified_3seed": pt_uni,
        "ZoomJEPA_v2_4k_3seed": pt_zm_4k,
        "ZoomJEPA_v2_RH5_Strict_s42": {
            "role": "replan_parity_main",
            "receding_horizon": 5,
            "rev_leak": float(pt_zoom_rh5["rev_leak"]),
            "strict_rh5": True,
            "seeds": [42],
            "train_wall_s": float(pt_zoom_rh5["train"]["train_wall_s"]),
            "horizons": {h: summarize_swm_horizon_entry(pt_zoom_rh5["results"][h]) for h in ("h25", "h50", "h75")},
        },
        "ZoomJEPA_Flow_Adaptive_v1_s42": {
            "role": "ablation_baseline_revleak0",
            "rev_leak": 0.0,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"][h]) for h in ("h25", "h50", "h75")},
        },
        "ZoomJEPA_v2_Verify_revleak0_s42": {
            "role": "ablation_revleak0",
            "rev_leak": 0.0,
            "seeds": [42],
            "horizons": {"h75": summarize_swm_horizon_entry(pt_v2_aud["results"]["ZoomJEPA_v2_Verify"]["h75"])},
        },
        "ZoomJEPA_MSE_Ablation_v1_s42": {
            "role": "flow_vs_mse_ablation",
            "rev_leak": 0.0,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(pt_v1["results_100pct"]["ZoomJEPA_MSE_Ablation"][h]) for h in ("h25", "h50", "h75")},
        },
        "ZoomJEPA_Fixed_NoZoom_v1_s42": {
            "role": "adaptive_zoom_ablation",
            "rev_leak": 0.0,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(pt_v1["results_100pct"]["ZoomJEPA_Fixed_NoZoom"][h]) for h in ("h25", "h50", "h75")},
        },
        "LowCov_25pct_ShortHops_ProxyVeto_s42": {
            "role": "low_coverage_25pct_diagnostic",
            "n_train_eps": int(pt_v1["results_low_cov_25pct"]["meta"]["n_train_eps_25"]),
            "n_train_blocks": int(pt_v1["results_low_cov_25pct"]["meta"]["n_train_blocks_25"]),
            "horizons": {"h75": summarize_swm_horizon_entry(pt_v1["results_low_cov_25pct"]["ShortHops_PAT006_25pct"])},
        },
        "LowCov_25pct_ZoomJEPA_v1_s42": {
            "role": "low_coverage_25pct_diagnostic",
            "n_train_eps": int(pt_v1["results_low_cov_25pct"]["meta"]["n_train_eps_25"]),
            "n_train_blocks": int(pt_v1["results_low_cov_25pct"]["meta"]["n_train_blocks_25"]),
            "qm_d_rand_mean": float(pt_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/d_rand_mean"]),
            "qm_val_spearman": float(pt_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/val_spearman"]),
            "horizons": {"h75": summarize_swm_horizon_entry(pt_v1["results_low_cov_25pct"]["ZoomJEPA_Flow_Adaptive_25pct"])},
        },
    }
    pusht_diagnostic_audit_arms = {
        "ShortHops_ProxyVeto_DIAGNOSTIC_BUG": {
            "role": "proxy_veto_bug_audit_DO_NOT_USE_IN_MAIN_TABLES",
            "veto_mode": "l2_proxy",
            "horizons": {h: summarize_swm_horizon_entry(pt_v1["results_100pct"]["ShortHops_PAT006"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_NoVeto_audit": {
            "role": "veto_audit",
            "veto_mode": "none",
            "horizons": {h: summarize_swm_horizon_entry(pt_v2_aud["results"]["ShortHops_NoVeto"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_DenseSym_ProxyVeto_audit": {
            "role": "graph_symmetry_audit",
            "nn_edges": int(pt_v2_aud["diagnostics"]["reachability_dense_sym_k16_cut25"]["nn_edges"]),
            "horizons": {h: summarize_swm_horizon_entry(pt_v2_aud["results"]["ShortHops_DenseSym_Veto"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_DenseSym_NoVeto_audit": {
            "role": "graph_symmetry_audit",
            "horizons": {"h75": summarize_swm_horizon_entry(pt_v2_aud["results"]["ShortHops_DenseSym_NoVeto"]["h75"])},
        },
    }
    pusht_stats = {
        "h75_ZoomUnified3seed_vs_FlatRH5": clustered_3seed_vs_1seed_comparison(
            pt_uni_eps["h75"], pt_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"]
        ),
        "h75_ZoomUnified3seed_vs_ShortHopsTrueExactVetoRH5": clustered_3seed_vs_1seed_comparison(
            pt_uni_eps["h75"], pt_sh_ev_rh5["results"]["h75"]["episode_successes"]
        ),
        "h50_ZoomUnified3seed_vs_ShortHopsTrueExactVetoRH5": clustered_3seed_vs_1seed_comparison(
            pt_uni_eps["h50"], pt_sh_ev_rh5["results"]["h50"]["episode_successes"]
        ),
        "h25_ZoomUnified3seed_vs_ShortHopsTrueExactVetoRH5": clustered_3seed_vs_1seed_comparison(
            pt_uni_eps["h25"], pt_sh_ev_rh5["results"]["h25"]["episode_successes"]
        ),
        "h75_ZoomRH5Strict_vs_FlatRH5": paired_1seed_comparison(
            pt_zoom_rh5["results"]["h75"]["episode_successes"],
            pt_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"],
        ),
        "h75_ZoomRH5Strict_vs_ShortHopsTrueExactVetoRH5": paired_1seed_comparison(
            pt_zoom_rh5["results"]["h75"]["episode_successes"],
            pt_sh_ev_rh5["results"]["h75"]["episode_successes"],
        ),
        "h75_ZoomUnified3seed_vs_ShortHopsReimplK8_2k_RH5": clustered_3seed_vs_1seed_comparison(
            pt_uni_eps["h75"], pt_sh_k8_2k_eps
        ),
        "h75_ZoomRH5Strict_vs_ShortHopsReimplK8_2k_RH5": paired_1seed_comparison(
            pt_zoom_rh5["results"]["h75"]["episode_successes"],
            pt_sh_k8_2k_eps,
        ),
        "h75_ShortHopsReimplK8_2k_vs_ShortHopsK1ExactVeto": paired_1seed_comparison(
            pt_sh_k8_2k_eps,
            pt_sh_ev_rh5["results"]["h75"]["episode_successes"],
        ),
        "h75_Zoom4k_vs_ShortHopsReimplK8_4k": clustered_3seed_vs_1seed_comparison(
            pt_zm_4k_eps, pt_sh_k8_4k_eps
        ),
        "h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed": paired_3seed_comparison(
            pt_zm_4k_eps, pt_sh_k8_4k_3s_eps
        ),
        "h75_Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed": paired_3seed_comparison(
            pt_uni_eps["h75"], pt_sh_k8_4k_3s_eps
        ),
        "h75_ShortHopsReimplK8_4k_3seed_vs_FlatRH5": clustered_3seed_vs_1seed_comparison(
            pt_sh_k8_4k_3s_eps, pt_flat_h75_eps
        ),
        "h75_ShortHopsReimplK8_4k_3seed_vs_ShortHopsReimplK8_2k": clustered_3seed_vs_1seed_comparison(
            pt_sh_k8_4k_3s_eps, pt_sh_k8_2k_eps
        ),
        "h75_per_seed_Zoom4k_vs_ShortHopsReimplK8_4k": {
            str(s): paired_1seed_comparison(pt_zm_4k_eps[s], pt_sh_k8_4k_eps) for s in SEEDS_3
        },
        "h75_per_seed_matched_Zoom4k_vs_ShortHopsReimplK8_4k": {
            str(s): paired_1seed_comparison(pt_zm_4k_eps[s], pt_sh_k8_4k_3s_eps[s]) for s in SEEDS_3
        },
        "h75_Zoom2k_vs_ShortHopsReimplK8_4k": clustered_3seed_vs_1seed_comparison(
            pt_uni_eps["h75"], pt_sh_k8_4k_eps
        ),
        "h75_Zoom4k_vs_FlatRH5": clustered_3seed_vs_1seed_comparison(
            pt_zm_4k_eps, pt_flat_h75_eps
        ),
        "h75_per_seed_Zoom4k_vs_FlatRH5": {
            str(s): paired_1seed_comparison(pt_zm_4k_eps[s], pt_flat_h75_eps) for s in SEEDS_3
        },
        "h75_Zoom4k_vs_Zoom2k": paired_3seed_comparison(pt_zm_4k_eps, pt_uni_eps["h75"]),
        "h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k": paired_1seed_comparison(
            pt_sh_k8_4k_eps, pt_sh_k8_2k_eps
        ),
        "h75_Flow_vs_MSE_v1_paired": paired_1seed_comparison(
            pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["episode_successes"],
            pt_v1["results_100pct"]["ZoomJEPA_MSE_Ablation"]["h75"]["episode_successes"],
        ),
        "h75_FlowAdaptive_vs_FixedNoZoom_v1_paired": paired_1seed_comparison(
            pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["episode_successes"],
            pt_v1["results_100pct"]["ZoomJEPA_Fixed_NoZoom"]["h75"]["episode_successes"],
        ),
        "h25_FlowAdaptive_vs_FixedNoZoom_v1_paired": paired_1seed_comparison(
            pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h25"]["episode_successes"],
            pt_v1["results_100pct"]["ZoomJEPA_Fixed_NoZoom"]["h25"]["episode_successes"],
        ),
        "h75_FlowAdaptive_v1_vs_FlatRH5_paired": paired_1seed_comparison(
            pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["episode_successes"],
            pt_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"],
        ),
    }

    # ==================== 2. TWOROOM ====================
    tr_v1 = load_json("results/zoom_jepa/zoom_jepa_tworoom_v1/summary.json")
    tr_v2_aud = load_json("results/zoom_jepa/zoom_jepa_tworoom_v2_audit/summary.json")
    tr_uni, tr_uni_eps = summarize_swm_3seed_unified("results/zoom_jepa", "harden_tworoom_zoom_v2_unified")
    tr_sh_k8 = load_json("results/zoom_jepa/tworoom_shorthops_k8_h75/summary.json")
    tr_sh_k8_4k_raw = load_json("results/zoom_jepa/tworoom_shorthops_k8_4k_h75/summary.json")
    tr_sh_k8_4k = summarize_swm_shorthops_k8_4k_h75(
        tr_sh_k8_4k_raw,
        display_label="ShortHops (re-impl., k=8, 4k, s42)",
        role="4k_parity_s42",
        notes="Seed-42 ShortHops re-implementation (k=8 attachment + dg/d1 charging, veto OFF via sat=0.8805) on 4,000 train episodes (76,146 blocks), Dev split_seed=42 TwoRoom h=75.",
    )
    tr_sh_k8_4k_3s, tr_sh_k8_4k_3s_eps, tr_sh_k8_4k_3s_job_wall, tr_sh_k8_4k_s4344_wall = summarize_swm_shorthops_k8_4k_3seed_h75(
        {
            42: "results/zoom_jepa/tworoom_shorthops_k8_4k_h75/summary.json",
            43: "results/zoom_jepa/tworoom_shorthops_k8_4k_h75_s43/summary.json",
            44: "results/zoom_jepa/tworoom_shorthops_k8_4k_h75_s44/summary.json",
        },
        arm_name="ShortHops_Reimpl_k8_4k_3seed_OrigSplit",
        display_label="ShortHops (re-impl., k=8, 4k, 3-seed)",
        expected_eval_episodes=tr_sh_k8_4k_raw["eval_episodes"],
        expected_eval_starts=tr_sh_k8_4k_raw["eval_starts"],
        notes="3-seed (s42/43/44) ShortHops re-implementation (k=8 + dg/d1, veto OFF via sat=0.8805) on 4,000 train episodes (76,146 blocks), Dev split_seed=42 TwoRoom h=75.",
    )
    tr_zm_4k, tr_zm_4k_eps, tr_zm_4k_job_wall = summarize_swm_3seed_4k_h75(
        "results/zoom_jepa",
        "tworoom_zoom_v2_4k_h75",
        arm_name="ZoomJEPA_v2_4k",
        display_label="Zoom-JEPA v2 (4k, 3-seed)",
        expected_eval_episodes=tr_sh_k8_4k_raw["eval_episodes"],
        expected_eval_starts=tr_sh_k8_4k_raw["eval_starts"],
        notes="3-seed Zoom-JEPA v2 trained on matched 4,000-episode TwoRoom latent cache (76,146 blocks), evaluated on Dev split_seed=42 h=75 split.",
    )
    tr_sh_k8_4k_eps = [int(x) for x in tr_sh_k8_4k_raw["results"]["h75"]["episode_successes"]]
    tr_flat_h75_eps = [int(x) for x in tr_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"]]
    tr_sh_k8_2k_eps = [int(x) for x in tr_sh_k8["results"]["h75"]["episode_successes"]]

    tr_fresh_42 = load_json("results/zoom_jepa/tworoom_fresh_heldout_h75/summary.json")
    tr_fresh_43 = load_json("results/zoom_jepa/tworoom_fresh_heldout_h75_s43/summary.json")
    tr_fresh_44 = load_json("results/zoom_jepa/tworoom_fresh_heldout_h75_s44/summary.json")
    tr_sh_k8_4k_fresh_raw = load_json("results/zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75/summary.json")
    # Programmatic disjointness & paired-episode assertions on brand-new TwoRoom held-out split
    for _fd in (tr_fresh_42, tr_fresh_43, tr_fresh_44):
        assert _fd["disjoint_from_train_verified"] is True
        assert _fd["disjoint_from_orig_test_verified"] is True
    assert tr_fresh_42["fresh_eval_episodes"] == tr_fresh_43["fresh_eval_episodes"] == tr_fresh_44["fresh_eval_episodes"]
    assert tr_fresh_42["fresh_eval_starts"] == tr_fresh_43["fresh_eval_starts"] == tr_fresh_44["fresh_eval_starts"]
    tr_sh_k8_4k_fresh = summarize_swm_shorthops_k8_4k_h75(
        tr_sh_k8_4k_fresh_raw,
        display_label="ShortHops (re-impl., k=8, 4k, s42)",
        role="4k_parity_s42",
        expected_eval_episodes=tr_fresh_42["fresh_eval_episodes"],
        expected_eval_starts=tr_fresh_42["fresh_eval_starts"],
        notes="Seed-42 ShortHops re-implementation (k=8 + dg/d1, veto OFF via sat=0.8805) on 4,000 train episodes (76,146 blocks), evaluated on identical Held-Out split_seed=1337 n=100 episodes.",
    )
    tr_sh_k8_4k_fresh_3s, tr_sh_k8_4k_fresh_3s_eps, tr_sh_k8_4k_fresh_3s_job_wall, tr_sh_k8_4k_fresh_s4344_wall = summarize_swm_shorthops_k8_4k_3seed_h75(
        {
            42: "results/zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75/summary.json",
            43: "results/zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75_s43/summary.json",
            44: "results/zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75_s44/summary.json",
        },
        arm_name="ShortHops_Reimpl_k8_4k_3seed_HeldOut",
        display_label="ShortHops (re-impl., k=8, 4k, 3-seed)",
        expected_eval_episodes=tr_fresh_42["fresh_eval_episodes"],
        expected_eval_starts=tr_fresh_42["fresh_eval_starts"],
        notes="3-seed (s42/43/44) ShortHops re-implementation (k=8 + dg/d1, veto OFF via sat=0.8805) on 4,000 train episodes (76,146 blocks), evaluated on primary Held-Out split_seed=1337 n=100 episodes.",
    )
    tr_zm_4k_fresh, tr_zm_4k_fresh_eps, tr_zm_4k_fresh_job_wall = summarize_swm_3seed_4k_h75(
        "results/zoom_jepa",
        "tworoom_zoom_v2_4k_fresh_h75",
        arm_name="ZoomJEPA_v2_4k_ZeroRetrain",
        display_label="Zoom-JEPA v2 (4k, 3-seed, 0 retrain)",
        expected_eval_episodes=tr_fresh_42["fresh_eval_episodes"],
        expected_eval_starts=tr_fresh_42["fresh_eval_starts"],
        notes="Zero-retraining, zero-retuning evaluation of saved 4k Zoom-JEPA v2 checkpoints (s42/43/44) on identical fresh split_seed=1337 held-out n=100 episodes.",
    )
    tr_sh_k8_4k_fresh_eps = [int(x) for x in tr_sh_k8_4k_fresh_raw["results"]["h75"]["episode_successes"]]
    tr_fresh_zoom_eps = {
        42: [int(x) for x in tr_fresh_42["results"]["ZoomJEPA_v2_Unified_s42"]["h75"]["episode_successes"]],
        43: [int(x) for x in tr_fresh_43["results"]["ZoomJEPA_v2_Unified_s43"]["h75"]["episode_successes"]],
        44: [int(x) for x in tr_fresh_44["results"]["ZoomJEPA_v2_Unified_s44"]["h75"]["episode_successes"]],
    }
    tr_fresh_zoom_srs = [
        float(tr_fresh_42["results"]["ZoomJEPA_v2_Unified_s42"]["h75"]["success_rate_pct"]),
        float(tr_fresh_43["results"]["ZoomJEPA_v2_Unified_s43"]["h75"]["success_rate_pct"]),
        float(tr_fresh_44["results"]["ZoomJEPA_v2_Unified_s44"]["h75"]["success_rate_pct"]),
    ]
    tr_fresh_zm_m, tr_fresh_zm_se, tr_fresh_zm_sd = mean_se(tr_fresh_zoom_srs)
    tr_fresh_zm_pooled = sum(sum(tr_fresh_zoom_eps[s]) for s in SEEDS_3)
    tr_fresh_flat_eps = [int(x) for x in tr_fresh_42["results"]["Flat_LeWM_CEM"]["h75"]["episode_successes"]]
    tr_fresh_sh_eps = [int(x) for x in tr_fresh_42["results"]["ShortHops_k8_Official"]["h75"]["episode_successes"]]
    tr_fresh_wall_s = round(float(tr_fresh_42["wall_s"]) + float(tr_fresh_43["wall_s"]) + float(tr_fresh_44["wall_s"]), 2)
    tworoom_fresh_heldout = {
        "fresh_split_seed": int(tr_fresh_42["fresh_split_seed"]),
        "disjoint_from_train_verified": True,
        "disjoint_from_orig_test_verified": True,
        "n_train_eps_2k": int(tr_fresh_42["n_train_eps"]),
        "n_train_eps_4k": 4000,
        "n_orig_test_eps": int(tr_fresh_42["n_orig_test_eps"]),
        "n_fresh_eval_eps": int(tr_fresh_42["n_fresh_eval_eps"]),
        "horizon_steps": 75,
        "receding_horizon": int(tr_fresh_42["receding_horizon"]),
        "zero_retraining_zero_retuning": True,
        "sum_total_wall_s_2k": tr_fresh_wall_s,
        "sum_total_wall_s_4k": round(float(tr_sh_k8_4k_fresh_raw["wall_s"]) + tr_zm_4k_fresh_job_wall, 2),
        "arms": {
            "Flat_LeWM_CEM_RH5": summarize_swm_horizon_entry(tr_fresh_42["results"]["Flat_LeWM_CEM"]["h75"]),
            "ShortHops_Reimpl_k8_2k_RH5": {
                "display_label": "ShortHops (re-impl., k=8, 2k)",
                "n_train_eps": 2000,
                "attach_k": int(tr_fresh_42["shorthops_attach_k"]),
                "charge_goal_dist": bool(tr_fresh_42["shorthops_charge_goal_dist"]),
                "veto_allowed": bool(tr_fresh_42["shorthops_veto_allowed"]),
                **summarize_swm_horizon_entry(tr_fresh_42["results"]["ShortHops_k8_Official"]["h75"]),
            },
            "ShortHops_Reimpl_k8_4k_RH5": tr_sh_k8_4k_fresh,
            "ShortHops_Reimpl_k8_4k_3seed_RH5": tr_sh_k8_4k_fresh_3s,
            "ZoomJEPA_v2_Unified_3seed_ZeroRetrain": {
                "display_label": "Zoom-JEPA v2 (2k, 3-seed, 0 retrain)",
                "n_train_eps": 2000,
                "seeds": [42, 43, 44],
                "per_seed_success_pct": {"42": tr_fresh_zoom_srs[0], "43": tr_fresh_zoom_srs[1], "44": tr_fresh_zoom_srs[2]},
                "per_seed_n_success": {str(s): sum(tr_fresh_zoom_eps[s]) for s in SEEDS_3},
                "mean_success_pct": round(tr_fresh_zm_m, 2),
                "se_success_pct": round(tr_fresh_zm_se, 2),
                "sd_success_pct": round(tr_fresh_zm_sd, 2),
                "pooled_n_success": tr_fresh_zm_pooled,
                "pooled_n_total": 300,
                "pooled_str": f"{tr_fresh_zm_pooled}/300",
                "mean_cem_solves_per_ep": round(float(np.mean([
                    float(tr_fresh_42["results"]["ZoomJEPA_v2_Unified_s42"]["h75"]["cem_solves_per_ep"]),
                    float(tr_fresh_43["results"]["ZoomJEPA_v2_Unified_s43"]["h75"]["cem_solves_per_ep"]),
                    float(tr_fresh_44["results"]["ZoomJEPA_v2_Unified_s44"]["h75"]["cem_solves_per_ep"]),
                ])), 2),
                "mean_eval_wall_s": round(float(np.mean([
                    float(tr_fresh_42["results"]["ZoomJEPA_v2_Unified_s42"]["h75"]["total_wall_s"]),
                    float(tr_fresh_43["results"]["ZoomJEPA_v2_Unified_s43"]["h75"]["total_wall_s"]),
                    float(tr_fresh_44["results"]["ZoomJEPA_v2_Unified_s44"]["h75"]["total_wall_s"]),
                ])), 2),
                "self_calibrated_checkpoints": {
                    "42": tr_fresh_42["zoom_saved_checkpoints"]["s42"],
                    "43": tr_fresh_43["zoom_saved_checkpoints"]["s43"],
                    "44": tr_fresh_44["zoom_saved_checkpoints"]["s44"],
                },
                "per_seed_metrics": {
                    "42": summarize_swm_horizon_entry(tr_fresh_42["results"]["ZoomJEPA_v2_Unified_s42"]["h75"]),
                    "43": summarize_swm_horizon_entry(tr_fresh_43["results"]["ZoomJEPA_v2_Unified_s43"]["h75"]),
                    "44": summarize_swm_horizon_entry(tr_fresh_44["results"]["ZoomJEPA_v2_Unified_s44"]["h75"]),
                },
            },
            "ZoomJEPA_v2_4k_3seed_ZeroRetrain": tr_zm_4k_fresh,
        },
        "statistical_tests": {
            "ZoomUnified3seed_vs_ShortHopsReimplK8_2k": clustered_3seed_vs_1seed_comparison(tr_fresh_zoom_eps, tr_fresh_sh_eps),
            "ZoomUnified3seed_vs_Flat": clustered_3seed_vs_1seed_comparison(tr_fresh_zoom_eps, tr_fresh_flat_eps),
            "ShortHopsReimplK8_2k_vs_Flat": paired_1seed_comparison(tr_fresh_sh_eps, tr_fresh_flat_eps),
            "per_seed_Zoom2k_vs_ShortHopsReimplK8_2k": {
                str(s): paired_1seed_comparison(tr_fresh_zoom_eps[s], tr_fresh_sh_eps) for s in SEEDS_3
            },
            "per_seed_Zoom2k_vs_Flat": {
                str(s): paired_1seed_comparison(tr_fresh_zoom_eps[s], tr_fresh_flat_eps) for s in SEEDS_3
            },
            "Zoom4k_vs_ShortHopsReimplK8_4k": clustered_3seed_vs_1seed_comparison(tr_zm_4k_fresh_eps, tr_sh_k8_4k_fresh_eps),
            "Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed": paired_3seed_comparison(tr_zm_4k_fresh_eps, tr_sh_k8_4k_fresh_3s_eps),
            "Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed": paired_3seed_comparison(tr_fresh_zoom_eps, tr_sh_k8_4k_fresh_3s_eps),
            "ShortHopsReimplK8_4k_3seed_vs_Flat": clustered_3seed_vs_1seed_comparison(tr_sh_k8_4k_fresh_3s_eps, tr_fresh_flat_eps),
            "ShortHopsReimplK8_4k_3seed_vs_ShortHopsReimplK8_2k": clustered_3seed_vs_1seed_comparison(tr_sh_k8_4k_fresh_3s_eps, tr_fresh_sh_eps),
            "per_seed_Zoom4k_vs_ShortHopsReimplK8_4k": {
                str(s): paired_1seed_comparison(tr_zm_4k_fresh_eps[s], tr_sh_k8_4k_fresh_eps) for s in SEEDS_3
            },
            "per_seed_matched_Zoom4k_vs_ShortHopsReimplK8_4k": {
                str(s): paired_1seed_comparison(tr_zm_4k_fresh_eps[s], tr_sh_k8_4k_fresh_3s_eps[s]) for s in SEEDS_3
            },
            "Zoom2k_vs_ShortHopsReimplK8_4k": clustered_3seed_vs_1seed_comparison(tr_fresh_zoom_eps, tr_sh_k8_4k_fresh_eps),
            "Zoom4k_vs_Flat": clustered_3seed_vs_1seed_comparison(tr_zm_4k_fresh_eps, tr_fresh_flat_eps),
            "per_seed_Zoom4k_vs_Flat": {
                str(s): paired_1seed_comparison(tr_zm_4k_fresh_eps[s], tr_fresh_flat_eps) for s in SEEDS_3
            },
            "Zoom4k_vs_Zoom2k": paired_3seed_comparison(tr_zm_4k_fresh_eps, tr_fresh_zoom_eps),
            "ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k": paired_1seed_comparison(tr_sh_k8_4k_fresh_eps, tr_fresh_sh_eps),
        },
    }

    tworoom_arms = {
        "Flat_LeWM_CEM_RH5": {
            "role": "main",
            "receding_horizon": 5,
            "seeds": [42],
            "horizons": {h: summarize_swm_horizon_entry(tr_v1["results_100pct"]["Flat_LeWM_CEM"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_TrueExactVeto_RH5": {
            "role": "main",
            "veto_mode": "exact_cost_disabled_by_saturation_gate",
            "veto_allowed": False,
            "attach_k": 1,
            "receding_horizon": 5,
            "seeds": [42],
            "notes": "sat_ratio=0.8786 >= 0.5 disables direct veto identically under Oved & Wolf exact rule (k=1 attachment).",
            "horizons": {h: summarize_swm_horizon_entry(tr_v1["results_100pct"]["ShortHops_PAT006"][h]) for h in ("h25", "h50", "h75")},
        },
        "ShortHops_Reimpl_k8_2k_OrigSplit_RH5": {
            "display_label": "ShortHops (re-impl., k=8, 2k)",
            "role": "k8_verbatim_parity",
            "n_train_eps": 2000,
            "veto_mode": str(tr_sh_k8["veto_mode"]),
            "veto_allowed": bool(tr_sh_k8["veto_allowed"]),
            "attach_k": int(tr_sh_k8["attach_k"]),
            "charge_goal_dist": bool(tr_sh_k8["charge_goal_dist"]),
            "hop_h": int(tr_sh_k8["hop_h"]),
            "margin_m": int(tr_sh_k8["margin_m"]),
            "receding_horizon": int(tr_sh_k8["receding_horizon"]),
            "seeds": [42],
            "eval_wall_s": float(tr_sh_k8["results"]["h75"]["total_wall_s"]),
            "job_wall_s": float(tr_sh_k8["wall_s"]),
            "wall_s": float(tr_sh_k8["wall_s"]),
            "horizons": {"h75": summarize_swm_horizon_entry(tr_sh_k8["results"]["h75"])},
            "notes": "ShortHops re-implementation matching Oved & Wolf (2026) k=8 attachment + dg/d1 charging on original split_seed=42 TwoRoom h=75 (2,000 train eps; veto OFF via sat=0.8786).",
        },
        "ShortHops_Reimpl_k8_4k_OrigSplit_RH5": tr_sh_k8_4k,
        "ShortHops_Reimpl_k8_4k_3seed_OrigSplit_RH5": tr_sh_k8_4k_3s,
        "ZoomJEPA_v2_Unified_3seed": tr_uni,
        "ZoomJEPA_v2_4k_3seed": tr_zm_4k,
        "ZoomJEPA_v2_Stack_ZeroRetrain_s42": {
            "role": "zero_retraining_calibration_proof",
            "rev_leak": 0.0,
            "use_persistent_stack": True,
            "seeds": [42],
            "notes": "Reuses exact v1 zoom_jepa_100pct.pt (rev_leak=0.0, zero retraining), lifting h75 from 33.0% -> 83.0% (+50.0 pp).",
            "horizons": {h: summarize_swm_horizon_entry(tr_v2_aud["results"]["ZoomJEPA_v2_Stack"][h]) for h in ("h25", "h50", "h75")},
        },
        "ZoomJEPA_v2_Fresh_ZeroRetrain_s42": {
            "role": "unconfounded_flow_baseline_vs_mse",
            "rev_leak": 0.0,
            "use_persistent_stack": False,
            "seeds": [42],
            "notes": "Matches ZoomJEPA_v2_MSE (use_persistent_stack=False, rev_leak=0.0) for unconfounded Flow vs MSE ablation.",
            "horizons": {h: summarize_swm_horizon_entry(tr_v2_aud["results"]["ZoomJEPA_v2_Fresh"][h]) for h in ("h25", "h50", "h75")},
        },
        "ZoomJEPA_v2_MSE_Ablation_s42": {
            "role": "flow_vs_mse_ablation",
            "rev_leak": 0.0,
            "use_persistent_stack": False,
            "seeds": [42],
            "notes": "Reloads v1 rev_leak=0.0 checkpoint with use_persistent_stack=False; compare cleanly vs ZoomJEPA_v2_Fresh.",
            "horizons": {"h75": summarize_swm_horizon_entry(tr_v2_aud["results"]["ZoomJEPA_v2_MSE"]["h75"])},
        },
        "ZoomJEPA_v1_Uncalibrated_100pct_s42": {
            "role": "geodesic_scale_compression_diagnostic",
            "rev_leak": 0.0,
            "qm_d_rand_mean": float(tr_v1["train_logs_100"]["qm"]["qm/d_rand_mean"]),
            "qm_val_spearman": float(tr_v1["train_logs_100"]["qm"]["qm/val_spearman"]),
            "horizons": {h: summarize_swm_horizon_entry(tr_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"][h]) for h in ("h25", "h50", "h75")},
        },
        "ZoomJEPA_v1_Uncalibrated_25pct_s42": {
            "role": "geodesic_scale_compression_diagnostic",
            "n_train_eps": int(tr_v1["results_low_cov_25pct"]["meta"]["n_train_eps_25"]),
            "n_train_blocks": int(tr_v1["results_low_cov_25pct"]["meta"]["n_train_blocks_25"]),
            "qm_d_rand_mean": float(tr_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/d_rand_mean"]),
            "qm_val_spearman": float(tr_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/val_spearman"]),
            "horizons": {"h75": summarize_swm_horizon_entry(tr_v1["results_low_cov_25pct"]["ZoomJEPA_Flow_Adaptive_25pct"])},
        },
        "ShortHops_25pct_s42": {
            "role": "low_coverage_25pct_diagnostic",
            "n_train_eps": int(tr_v1["results_low_cov_25pct"]["meta"]["n_train_eps_25"]),
            "n_train_blocks": int(tr_v1["results_low_cov_25pct"]["meta"]["n_train_blocks_25"]),
            "horizons": {"h75": summarize_swm_horizon_entry(tr_v1["results_low_cov_25pct"]["ShortHops_PAT006_25pct"])},
        },
        "ZoomJEPA_Fixed_NoZoom_v1_s42": {
            "role": "ablation_v1_uncalibrated",
            "horizons": {h: summarize_swm_horizon_entry(tr_v1["results_100pct"]["ZoomJEPA_Fixed_NoZoom"][h]) for h in ("h25", "h50", "h75")},
        },
    }
    tworoom_stats = {
        "h75_ZoomUnified3seed_vs_FlatRH5": clustered_3seed_vs_1seed_comparison(
            tr_uni_eps["h75"], tr_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"]
        ),
        "h75_ZoomUnified3seed_vs_ShortHopsRH5": clustered_3seed_vs_1seed_comparison(
            tr_uni_eps["h75"], tr_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["episode_successes"]
        ),
        "h75_ZoomUnified3seed_vs_ShortHopsReimplK8_2k_RH5": clustered_3seed_vs_1seed_comparison(
            tr_uni_eps["h75"], tr_sh_k8_2k_eps
        ),
        "h75_ShortHopsReimplK8_2k_vs_ShortHopsK1": paired_1seed_comparison(
            tr_sh_k8_2k_eps,
            tr_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["episode_successes"],
        ),
        "h75_Zoom4k_vs_ShortHopsReimplK8_4k": clustered_3seed_vs_1seed_comparison(
            tr_zm_4k_eps, tr_sh_k8_4k_eps
        ),
        "h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed": paired_3seed_comparison(
            tr_zm_4k_eps, tr_sh_k8_4k_3s_eps
        ),
        "h75_Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed": paired_3seed_comparison(
            tr_uni_eps["h75"], tr_sh_k8_4k_3s_eps
        ),
        "h75_ShortHopsReimplK8_4k_3seed_vs_FlatRH5": clustered_3seed_vs_1seed_comparison(
            tr_sh_k8_4k_3s_eps, tr_flat_h75_eps
        ),
        "h75_ShortHopsReimplK8_4k_3seed_vs_ShortHopsReimplK8_2k": clustered_3seed_vs_1seed_comparison(
            tr_sh_k8_4k_3s_eps, tr_sh_k8_2k_eps
        ),
        "h75_Pooled200_DevPlusHeldOut_Zoom4k_3seed_vs_SH4k_3seed": paired_3seed_comparison(
            {s: tr_zm_4k_eps[s] + tr_zm_4k_fresh_eps[s] for s in SEEDS_3},
            {s: tr_sh_k8_4k_3s_eps[s] + tr_sh_k8_4k_fresh_3s_eps[s] for s in SEEDS_3},
        ),
        "h75_per_seed_Zoom4k_vs_ShortHopsReimplK8_4k": {
            str(s): paired_1seed_comparison(tr_zm_4k_eps[s], tr_sh_k8_4k_eps) for s in SEEDS_3
        },
        "h75_per_seed_matched_Zoom4k_vs_ShortHopsReimplK8_4k": {
            str(s): paired_1seed_comparison(tr_zm_4k_eps[s], tr_sh_k8_4k_3s_eps[s]) for s in SEEDS_3
        },
        "h75_Zoom2k_vs_ShortHopsReimplK8_4k": clustered_3seed_vs_1seed_comparison(
            tr_uni_eps["h75"], tr_sh_k8_4k_eps
        ),
        "h75_Zoom4k_vs_FlatRH5": clustered_3seed_vs_1seed_comparison(
            tr_zm_4k_eps, tr_flat_h75_eps
        ),
        "h75_per_seed_Zoom4k_vs_FlatRH5": {
            str(s): paired_1seed_comparison(tr_zm_4k_eps[s], tr_flat_h75_eps) for s in SEEDS_3
        },
        "h75_Zoom4k_vs_Zoom2k": paired_3seed_comparison(tr_zm_4k_eps, tr_uni_eps["h75"]),
        "h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k": paired_1seed_comparison(
            tr_sh_k8_4k_eps, tr_sh_k8_2k_eps
        ),
        "h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired": paired_1seed_comparison(
            tr_v2_aud["results"]["ZoomJEPA_v2_Fresh"]["h75"]["episode_successes"],
            tr_v2_aud["results"]["ZoomJEPA_v2_MSE"]["h75"]["episode_successes"],
        ),
        "h75_ZoomV2Stack_vs_ZoomV2MSE_stack_confounded_note": paired_1seed_comparison(
            tr_v2_aud["results"]["ZoomJEPA_v2_Stack"]["h75"]["episode_successes"],
            tr_v2_aud["results"]["ZoomJEPA_v2_MSE"]["h75"]["episode_successes"],
        ),
        "h75_ZoomV2Stack_vs_FlatRH5_paired": paired_1seed_comparison(
            tr_v2_aud["results"]["ZoomJEPA_v2_Stack"]["h75"]["episode_successes"],
            tr_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["episode_successes"],
        ),
        "h75_ZoomV2Stack_vs_ShortHops_paired": paired_1seed_comparison(
            tr_v2_aud["results"]["ZoomJEPA_v2_Stack"]["h75"]["episode_successes"],
            tr_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["episode_successes"],
        ),
        "h75_ZoomV2Stack_vs_ZoomV1Uncalibrated_paired": paired_1seed_comparison(
            tr_v2_aud["results"]["ZoomJEPA_v2_Stack"]["h75"]["episode_successes"],
            tr_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["episode_successes"],
        ),
    }

    # ==================== 3. VISUAL ANTMAZE ====================
    am_dir = "results/zoom_antmaze"
    am_flat, ep_am_flat, _ = summarize_h_jepa_arm(am_dir, "antmaze_flat_lewm", role="main", receding_horizon=2, local_horizon=23, gd_batch_size=5, solves_per_ep_fallback=35.0)
    am_hj3, ep_am_hj3, _ = summarize_h_jepa_arm(am_dir, "antmaze_hjepa_l3", role="main", receding_horizon=2, local_horizon=4, gd_batch_size=5, solves_per_ep_fallback=35.0)
    am_sh_tv, ep_am_sh_tv, _ = summarize_h_jepa_arm(
        am_dir, "antmaze_shorthops_trueveto", role="main", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="TRUE GradientSolver exact post-solver cost veto (direct_cost_source='predicted_embed_0'; 37.5% opportunity veto rate).",
    )
    am_sh_nv_dp, ep_am_sh_nv_dp, _ = summarize_h_jepa_arm(
        am_dir, "antmaze_shorthops_exactveto", role="shorthops_noveto_doublepass", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="Double-pass NoVeto run (k=1, hop=4): GradientSolver omits 'costs', so this silently ran NoVeto (0% veto) with an extra discarded direct GD pass (~2x wall time).",
    )
    am_sh_k8_nv, ep_am_sh_k8_nv, _ = summarize_h_jepa_arm(
        am_dir, "antmaze_shorthops_adapt_k8_noveto", role="k8_unmatched_hop5_ablation", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="Unmatched hop=5 > H_local=4 ablation (with limit=120.0, episode-capped 499,932/2,025,000 blocks = 24.7%, 6,172/25,000 eps): 68.00%, eval_wall_s=734.18 s.",
    )
    am_sh_k8_h4_nv, ep_am_sh_k8_h4_nv, _ = summarize_h_jepa_arm(
        am_dir, "antmaze_shorthops_adapt_k8_h4_noveto", role="k8_matched_h4_unbounded_main", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="Matched hop_h=H_local=4, k=8 + dg/d1, unbounded Dijkstra (no limit=120.0), 1-pass NoVeto, episode-capped 499,932/2,025,000 blocks (24.7%, 6,172/25,000 eps): 83.33% +/- 3.71%, 189.29 steps, pure eval_wall_s=648.75 s.",
    )
    am_v2, ep_am_v2, am_v2_exact = summarize_h_jepa_arm(am_dir, "antmaze_zoom_v2_nostitch_on_lewm", role="main", receding_horizon=2, local_horizon=4, gd_batch_size=5, notes="Primary pure-neural zero-graph Zoom-JEPA v2.")
    am_v3, ep_am_v3, am_v3_exact = summarize_h_jepa_arm(am_dir, "antmaze_zoom_v3_on_lewm", role="main_variant", receding_horizon=2, local_horizon=4, gd_batch_size=5, notes="Offline-stitched Zoom-JEPA v3 (graph discarded before test time); cuts SE 4.16->1.76 and speeds up eval 20%.")
    am_mse, ep_am_mse, _ = summarize_h_jepa_arm(am_dir, "antmaze_zoom_v2_mse", role="flow_vs_mse_ablation", receding_horizon=2, local_horizon=4, gd_batch_size=10)
    am_qm, ep_am_qm, _ = summarize_h_jepa_arm(am_dir, "antmaze_zoom_v2_qmcost", role="qmcost_regime_ablation", receding_horizon=2, local_horizon=4, gd_batch_size=10, notes="Zero-retraining QM-Cost negative control on distractor-free 3D locomotion.")
    am_sh_pr, ep_am_sh_pr, _ = summarize_h_jepa_arm(am_dir, "antmaze_shorthops_pat006_on_lewm", role="proxy_veto_bug_audit_DO_NOT_USE_IN_MAIN_TABLES", receding_horizon=2, local_horizon=4, gd_batch_size=5, notes="Proxy L2 veto bug handicapped ShortHops (17.9-20.9% false direct vetoes).")
    am_sh_nv_sp, ep_am_sh_nv_sp, _ = summarize_h_jepa_arm(am_dir, "antmaze_shorthops_noveto", seeds=(42,), role="veto_audit_singlepass_noveto", receding_horizon=2, local_horizon=4, gd_batch_size=10, notes="True single-pass NoVeto ShortHops (883.0 s wall — faster than Zoom-JEPA v3 1,051 s).")
    am_l3z, ep_am_l3z, _ = summarize_h_jepa_arm(am_dir, "antmaze_hjepa_l3_plus_zoom_v3", seeds=(42,), role="upper_latent_diagnostic", receding_horizon=2, local_horizon=4, gd_batch_size=5)
    am_verb50, ep_am_verb50, _ = summarize_h_jepa_arm(am_dir, "antmaze_hjepa_l3_official_bs1", seeds=(42,), role="verbatim_repro_audit", receding_horizon=2, local_horizon=4, gd_batch_size=1, solves_per_ep_fallback=35.0, notes="100% untouched official H-JEPA planning_eval.py (bs=1, chunk=1) on all 50 tasks.")
    am_verb13_raw = load_json(os.path.join(am_dir, "antmaze_hjepa_l3_official_bs1_audit13", "summary.json"))

    antmaze_stats = {
        "ZoomV2_vs_Flat": paired_3seed_comparison(ep_am_v2, ep_am_flat),
        "ZoomV2_vs_HJEPA3_repro": paired_3seed_comparison(ep_am_v2, ep_am_hj3),
        "ZoomV2_vs_ShortHopsTrueExactVeto": paired_3seed_comparison(ep_am_v2, ep_am_sh_tv),
        "ZoomV2_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_am_v2, ep_am_sh_nv_dp),
        "ZoomV2_vs_ShortHopsAdaptK8H5M2NoVeto": paired_3seed_comparison(ep_am_v2, ep_am_sh_k8_nv),
        "ZoomV3_vs_ShortHopsAdaptK8H5M2NoVeto": paired_3seed_comparison(ep_am_v3, ep_am_sh_k8_nv),
        "ZoomV2_vs_ShortHopsAdaptK8H4M2NoVeto": paired_3seed_comparison(ep_am_v2, ep_am_sh_k8_h4_nv),
        "ZoomV3_vs_ShortHopsAdaptK8H4M2NoVeto": paired_3seed_comparison(ep_am_v3, ep_am_sh_k8_h4_nv),
        "ShortHopsAdaptK8H4M2NoVeto_vs_ShortHopsAdaptK8H5M2NoVeto": paired_3seed_comparison(ep_am_sh_k8_h4_nv, ep_am_sh_k8_nv),
        "ShortHopsAdaptK8H4M2NoVeto_vs_ShortHopsK1H4NoVetoDP": paired_3seed_comparison(ep_am_sh_k8_h4_nv, ep_am_sh_nv_dp),
        "ShortHopsAdaptK8H5M2NoVeto_vs_ShortHopsK1H4NoVetoDP": paired_3seed_comparison(ep_am_sh_k8_nv, ep_am_sh_nv_dp),
        "ZoomV2_vs_ZoomMSE": paired_3seed_comparison(ep_am_v2, ep_am_mse),
        "ZoomV2QMCost_vs_ZoomV2L2": paired_3seed_comparison(ep_am_qm, ep_am_v2),
        "ZoomV3_vs_Flat": paired_3seed_comparison(ep_am_v3, ep_am_flat),
        "ZoomV3_vs_HJEPA3_repro": paired_3seed_comparison(ep_am_v3, ep_am_hj3),
        "ZoomV3_vs_ShortHopsTrueExactVeto": paired_3seed_comparison(ep_am_v3, ep_am_sh_tv),
        "ZoomV3_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_am_v3, ep_am_sh_nv_dp),
        "ZoomV3_vs_ZoomV2": paired_3seed_comparison(ep_am_v3, ep_am_v2),
        "ShortHopsTrueExactVeto_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_am_sh_tv, ep_am_sh_nv_dp),
        "ShortHopsTrueExactVeto_vs_ShortHopsProxyVeto": paired_3seed_comparison(ep_am_sh_tv, ep_am_sh_pr),
        "ShortHopsNoVetoDoublePass_vs_ShortHopsProxyVeto": paired_3seed_comparison(ep_am_sh_nv_dp, ep_am_sh_pr),
        "ZoomV2_vs_Published_HJEPA3_welch3": welch_from_summary(
            am_v2_exact[0], am_v2_exact[1], 3,
            published["antmaze"]["H_JEPA_3"]["mean_pct"], published["antmaze"]["H_JEPA_3"]["se_pct"], 3,
        ),
        "ZoomV3_vs_Published_HJEPA3_welch3": welch_from_summary(
            am_v3_exact[0], am_v3_exact[1], 3,
            published["antmaze"]["H_JEPA_3"]["mean_pct"], published["antmaze"]["H_JEPA_3"]["se_pct"], 3,
        ),
        "s42_ZoomV3_vs_VerbatimHJEPA3_bs1_n50": paired_1seed_comparison(ep_am_v3[42], ep_am_verb50[42]),
        "s42_ZoomV2_vs_VerbatimHJEPA3_bs1_n50": paired_1seed_comparison(ep_am_v2[42], ep_am_verb50[42]),
    }

    # ==================== 4. OGBENCH-CUBE ====================
    cb_dir = "results/zoom_cube"
    cb_flat, ep_cb_flat, _ = summarize_h_jepa_arm(cb_dir, "cube_flat_lewm", role="main", receding_horizon=2, local_horizon=4, gd_batch_size=1, solves_per_ep_fallback=3.0)
    cb_flat_rh1, ep_cb_flat_rh1, _ = summarize_h_jepa_arm(cb_dir, "cube_flat_lewm_rh1", role="replan_parity_main", receding_horizon=1, local_horizon=4, gd_batch_size=1, solves_per_ep_fallback=6.0)
    cb_hj3, ep_cb_hj3, _ = summarize_h_jepa_arm(cb_dir, "cube_hjepa_l3", role="main", receding_horizon=2, local_horizon=2, gd_batch_size=1, solves_per_ep_fallback=3.0)
    cb_hj4, ep_cb_hj4, _ = summarize_h_jepa_arm(cb_dir, "cube_hjepa_l4", role="main", receding_horizon=2, local_horizon=2, gd_batch_size=1, solves_per_ep_fallback=3.0, notes="Note: H-JEPA-4 sets H=(2,2,1,1) on Cube, skipping Levels 3-4 at planning time.")
    cb_hj4_rh1, ep_cb_hj4_rh1, _ = summarize_h_jepa_arm(cb_dir, "cube_hjepa_l4_rh1", role="replan_parity_main", receding_horizon=1, local_horizon=2, gd_batch_size=1, solves_per_ep_fallback=6.0, notes="H-JEPA-4 crashes -22.67 pp when forced to replan every block (RH=1).")
    cb_sh_tv, ep_cb_sh_tv, _ = summarize_h_jepa_arm(
        cb_dir, "cube_shorthops_trueveto", role="main", receding_horizon=2, local_horizon=2, gd_batch_size=1,
        notes="TRUE GradientSolver exact post-solver cost veto (direct_cost_source='predicted_embed_0'): unconstrained AdamW exploits 3D predictor blind spots (med cost 13.48 << thresh 40.82), triggering 91.3% false vetoes and collapsing ShortHops to 5.33%!",
    )
    cb_sh_nv_dp, ep_cb_sh_nv_dp, _ = summarize_h_jepa_arm(
        cb_dir, "cube_shorthops_exactveto", role="shorthops_noveto_doublepass", receding_horizon=2, local_horizon=2, gd_batch_size=1,
        notes="Double-pass NoVeto run (k=1, silently NoVeto due to missing 'costs' key): 26.67%.",
    )
    cb_sh_h5m2_k8, ep_cb_sh_h5m2_k8, _ = summarize_h_jepa_arm(
        cb_dir, "cube_shorthops_official_h5m2_k8", role="k8_h5m2_h4_adapt", receding_horizon=2, local_horizon=4, gd_batch_size=1,
        notes="ShortHops-Adapt using Oved & Wolf (2026) hop/margin/k parameters (hop=5, m=2, k=8, dg/d1) paired with Flat cube_lewm GradientSolver (H=4, 800 samples, lr=0.05) + exact post-solver veto: wp_used=2.2% (10/450), 91.9% opp veto, 18.00%.",
    )
    cb_sh_ad_k8_nv, ep_cb_sh_ad_k8_nv, _ = summarize_h_jepa_arm(
        cb_dir, "cube_shorthops_adapt_k8_noveto", role="k8_adapt_noveto_rh2_main", receding_horizon=2, local_horizon=2, gd_batch_size=1,
        notes="ShortHops-Adapt (hop=2, m=1, k=8, dg/d1, H=2, 400s, lr=0.1, RH=2, No-Veto, full 401,800-node split): 53.33% +/- 4.06%, eval_wall_s=178.47 s.",
    )
    cb_sh_ad_k8_nv_rh1, ep_cb_sh_ad_k8_nv_rh1, _ = summarize_h_jepa_arm(
        cb_dir, "cube_shorthops_adapt_k8_noveto_rh1", role="k8_adapt_noveto_rh1_matched", receding_horizon=1, local_horizon=2, gd_batch_size=1,
        notes="Matched RH=1 ShortHops-Adapt (hop=2, m=1, k=8, dg/d1, H=2, 400s, lr=0.1, RH=1, No-Veto, full 401,800-node split): 62.67% +/- 4.06%, 10.70 steps, pure eval_wall_s=307.77 s. Zero-graph Zoom RH=1 (80.00%, 228.14 s) still beats it by +17.33 pp (T50_t p=0.000333) and runs 1.35x faster.",
    )
    cb_sh_ad_k8_tv, ep_cb_sh_ad_k8_tv, _ = summarize_h_jepa_arm(
        cb_dir, "cube_shorthops_adapt_k8_trueveto", role="k8_adapt_trueveto_rh2", receding_horizon=2, local_horizon=2, gd_batch_size=1,
        notes="ShortHops-Adapt (hop=2, m=1, H=2, 400s, lr=0.1, action_cost_weight=0) with verbatim k=8 + dg/d1 and True Exact Veto: reproduces unregularized GradientSolver cost-exploitation veto collapse (90.7% opp veto, 5.33%).",
    )
    cb_rh2, ep_cb_rh2, cb_rh2_exact = summarize_h_jepa_arm(cb_dir, "cube_zoom_v2_h2_rh2", role="main", receding_horizon=2, local_horizon=2, gd_batch_size=1, notes="Strict 3-replan parity with H-JEPA-4 and ShortHops; 1/4 Flat FLOPs.")
    cb_rh1, ep_cb_rh1, cb_rh1_exact = summarize_h_jepa_arm(cb_dir, "cube_zoom_v2_adaptive_rh1", role="main_reactive", receding_horizon=1, local_horizon=2, gd_batch_size=1, notes="Zero-retraining reactive RH=1 + adaptive H_min=1 (mean H=1.35); climbs +6.67 pp to 80.0% while cutting steps 15.4->10.5.")
    cb_mse, ep_cb_mse, _ = summarize_h_jepa_arm(cb_dir, "cube_zoom_v2_h2_rh2_mse", role="flow_vs_mse_ablation", receding_horizon=2, local_horizon=2, gd_batch_size=1)
    cb_rh2_qm, ep_cb_rh2_qm, _ = summarize_h_jepa_arm(cb_dir, "cube_zoom_v2_h2_rh2_qmcost", role="qmcost_regime_ablation", receding_horizon=2, local_horizon=2, gd_batch_size=1, notes="Negative control: block-quantized QM-Cost drops -23.33 pp on distractor-free mm-precision manipulation.")
    cb_rh1_qm, ep_cb_rh1_qm, _ = summarize_h_jepa_arm(cb_dir, "cube_zoom_v2_adaptive_rh1_qmcost", role="qmcost_regime_ablation", receding_horizon=1, local_horizon=2, gd_batch_size=1, notes="Negative control: QM-Cost drops -20.67 pp on RH=1 Cube.")
    cb_sh_pr, ep_cb_sh_pr, _ = summarize_h_jepa_arm(cb_dir, "cube_shorthops_pat006", role="proxy_veto_bug_audit_DO_NOT_USE_IN_MAIN_TABLES", receding_horizon=2, local_horizon=2, gd_batch_size=1)
    cb_verb, ep_cb_verb, _ = summarize_h_jepa_arm(cb_dir, "cube_hjepa_l4_verbatim", seeds=(42,), role="verbatim_repro_audit", receding_horizon=2, local_horizon=2, gd_batch_size=1, solves_per_ep_fallback=3.0, notes="Untouched AMI Labs planning_eval.py (chunk_size=1, bs=1) scored 48.0% vs our chunk_size=10 56.0% on seed 42.")

    cube_stats = {
        "ZoomRH2_vs_FlatRH2": paired_3seed_comparison(ep_cb_rh2, ep_cb_flat),
        "ZoomRH2_vs_ShortHopsTrueExactVeto": paired_3seed_comparison(ep_cb_rh2, ep_cb_sh_tv),
        "ZoomRH2_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_cb_rh2, ep_cb_sh_nv_dp),
        "ZoomRH2_vs_ShortHopsAdaptH5M2K8": paired_3seed_comparison(ep_cb_rh2, ep_cb_sh_h5m2_k8),
        "ZoomRH1_vs_ShortHopsAdaptH5M2K8": paired_3seed_comparison(ep_cb_rh1, ep_cb_sh_h5m2_k8),
        "ZoomRH2_vs_ShortHopsAdaptK8NoVeto": paired_3seed_comparison(ep_cb_rh2, ep_cb_sh_ad_k8_nv),
        "ZoomRH1_vs_ShortHopsAdaptK8NoVeto": paired_3seed_comparison(ep_cb_rh1, ep_cb_sh_ad_k8_nv),
        "ZoomRH1_vs_ShortHopsAdaptK8NoVetoRH1": paired_3seed_comparison(ep_cb_rh1, ep_cb_sh_ad_k8_nv_rh1),
        "ShortHopsAdaptK8NoVetoRH1_vs_RH2": paired_3seed_comparison(ep_cb_sh_ad_k8_nv_rh1, ep_cb_sh_ad_k8_nv),
        "ZoomRH2_vs_ShortHopsAdaptK8TrueVeto": paired_3seed_comparison(ep_cb_rh2, ep_cb_sh_ad_k8_tv),
        "ZoomRH1_vs_ShortHopsAdaptK8TrueVeto": paired_3seed_comparison(ep_cb_rh1, ep_cb_sh_ad_k8_tv),
        "ShortHopsAdaptK8NoVeto_vs_ShortHopsK1NoVeto": paired_3seed_comparison(ep_cb_sh_ad_k8_nv, ep_cb_sh_nv_dp),
        "ShortHopsAdaptK8NoVeto_vs_ShortHopsAdaptH5M2K8": paired_3seed_comparison(ep_cb_sh_ad_k8_nv, ep_cb_sh_h5m2_k8),
        "ZoomRH2_vs_HJEPA4_repro_RH2": paired_3seed_comparison(ep_cb_rh2, ep_cb_hj4),
        "ZoomRH2_vs_HJEPA3_repro_RH2": paired_3seed_comparison(ep_cb_rh2, ep_cb_hj3),
        "ZoomRH2_vs_ZoomMSE_RH2": paired_3seed_comparison(ep_cb_rh2, ep_cb_mse),
        "ZoomRH2QMCost_vs_ZoomRH2L2": paired_3seed_comparison(ep_cb_rh2_qm, ep_cb_rh2),
        "ZoomRH1_vs_FlatRH1": paired_3seed_comparison(ep_cb_rh1, ep_cb_flat_rh1),
        "ZoomRH1_vs_HJEPA4_repro_RH1": paired_3seed_comparison(ep_cb_rh1, ep_cb_hj4_rh1),
        "ZoomRH1_vs_HJEPA4_repro_RH2": paired_3seed_comparison(ep_cb_rh1, ep_cb_hj4),
        "ZoomRH1_vs_ShortHopsTrueExactVeto": paired_3seed_comparison(ep_cb_rh1, ep_cb_sh_tv),
        "ZoomRH1_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_cb_rh1, ep_cb_sh_nv_dp),
        "ZoomRH1_vs_ZoomRH2": paired_3seed_comparison(ep_cb_rh1, ep_cb_rh2),
        "ZoomRH1QMCost_vs_ZoomRH1L2": paired_3seed_comparison(ep_cb_rh1_qm, ep_cb_rh1),
        "HJEPA4_RH1_vs_HJEPA4_RH2": paired_3seed_comparison(ep_cb_hj4_rh1, ep_cb_hj4),
        "ShortHopsTrueExactVeto_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_cb_sh_tv, ep_cb_sh_nv_dp),
        "ZoomRH2_vs_Published_HJEPA4_welch3": welch_from_summary(
            cb_rh2_exact[0], cb_rh2_exact[1], 3,
            published["cube"]["H_JEPA_4"]["mean_pct"], published["cube"]["H_JEPA_4"]["se_pct"], 3,
        ),
        "ZoomRH1_vs_Published_HJEPA4_welch3": welch_from_summary(
            cb_rh1_exact[0], cb_rh1_exact[1], 3,
            published["cube"]["H_JEPA_4"]["mean_pct"], published["cube"]["H_JEPA_4"]["se_pct"], 3,
        ),
        "ZoomRH2_vs_Published_HJEPA3_welch3": welch_from_summary(
            cb_rh2_exact[0], cb_rh2_exact[1], 3,
            published["cube"]["H_JEPA_3"]["mean_pct"], published["cube"]["H_JEPA_3"]["se_pct"], 3,
        ),
        "s42_ZoomRH2_vs_VerbatimHJEPA4": paired_1seed_comparison(ep_cb_rh2[42], ep_cb_verb[42]),
    }

    # ==================== 5. FOURROOM DISTRACTORS ====================
    fr_dir = "results/zoom_fourroom"
    fr_flat, ep_fr_flat, _ = summarize_h_jepa_arm(fr_dir, "fourroom_flat_lewm", role="main", receding_horizon=2, local_horizon=23, gd_batch_size="s42=5; s43,s44=10", solves_per_ep_fallback=21.0)
    fr_flat_qm, ep_fr_flat_qm, _ = summarize_h_jepa_arm(fr_dir, "fourroom_flat_lewm_qmcost", role="factorial_2x2_qmcost", receding_horizon=2, local_horizon=23, gd_batch_size=10, solves_per_ep_fallback=21.0, notes="Zero-retraining differentiable QM-Cost alone lifts Flat LeWM +59.33 pp (38.67% -> 98.00%).")
    fr_hj3, ep_fr_hj3, _ = summarize_h_jepa_arm(fr_dir, "fourroom_hjepa_l3", role="main", receding_horizon=2, local_horizon=2, gd_batch_size=5, solves_per_ep_fallback=21.0)
    fr_hwm3, ep_fr_hwm3, _ = summarize_h_jepa_arm(fr_dir, "fourroom_hwm_l3", role="main", receding_horizon=2, local_horizon=2, gd_batch_size=5, solves_per_ep_fallback=21.0, notes="Shared-latent hierarchical world model baseline (Zhang et al., 2026b; CoRL 2026, arXiv:2604.03208).")
    fr_sh_tv, ep_fr_sh_tv, _ = summarize_h_jepa_arm(
        fr_dir, "fourroom_shorthops_trueveto", role="main", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="TRUE GradientSolver exact post-solver cost veto (direct_cost_source='predicted_embed_0'; 40.2% opportunity veto rate). Genuinely improves ShortHops to 98.67% (148/150) & 119.7 steps.",
    )
    fr_sh_nv_dp, ep_fr_sh_nv_dp, _ = summarize_h_jepa_arm(
        fr_dir, "fourroom_shorthops_exactveto", role="shorthops_noveto_doublepass", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="Double-pass NoVeto run (k=1, silently NoVeto due to missing 'costs' key): 96.00% (144/150), 140.9 steps.",
    )
    fr_sh_k8_tv, ep_fr_sh_k8_tv, _ = summarize_h_jepa_arm(
        fr_dir, "fourroom_shorthops_adapt_k8_trueveto", role="k8_verbatim_parity", receding_horizon=2, local_horizon=4, gd_batch_size=10,
        notes="Verbatim k=8 + dg/d1 + hop=5, margin=2 True-Veto ShortHops-Adapt (full 303,750-node split): reaches 100.00% (150/150) in 84.27 mean steps (331.48 s eval wall), tying 0-graph Zoom QM-Cost at ceiling with 304k-node graph.",
    )
    fr_l2, ep_fr_l2, _ = summarize_h_jepa_arm(fr_dir, "fourroom_zoom_v2_l2cost", role="main_variant", receding_horizon=2, local_horizon=4, gd_batch_size=5, notes="Zoom-JEPA v2 with standard L2 local cost (98.67%, 148/150).")
    fr_qm, ep_fr_qm, fr_qm_exact = summarize_h_jepa_arm(fr_dir, "fourroom_zoom_v2_qmcost", role="main", receding_horizon=2, local_horizon=4, gd_batch_size=5, notes="Zoom-JEPA v2 with zero-retraining differentiable QM-Cost: 150/150 (100.00%), 126.82 steps.")
    fr_mse, ep_fr_mse, _ = summarize_h_jepa_arm(fr_dir, "fourroom_zoom_v2_qmcost_mse", role="flow_vs_mse_ablation", receding_horizon=2, local_horizon=4, gd_batch_size=5)
    fr_sh_pr, ep_fr_sh_pr, _ = summarize_h_jepa_arm(fr_dir, "fourroom_shorthops_pat006", role="proxy_veto_bug_audit_DO_NOT_USE_IN_MAIN_TABLES", receding_horizon=2, local_horizon=4, gd_batch_size=5)

    fourroom_stats = {
        "ZoomQMCost_vs_FlatL2": paired_3seed_comparison(ep_fr_qm, ep_fr_flat),
        "ZoomQMCost_vs_ShortHopsTrueExactVeto": paired_3seed_comparison(ep_fr_qm, ep_fr_sh_tv),
        "ZoomQMCost_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_fr_qm, ep_fr_sh_nv_dp),
        "ZoomQMCost_vs_ShortHopsAdaptK8H5M2TrueVeto": paired_3seed_comparison(ep_fr_qm, ep_fr_sh_k8_tv),
        "ZoomL2_vs_ShortHopsAdaptK8H5M2TrueVeto": paired_3seed_comparison(ep_fr_l2, ep_fr_sh_k8_tv),
        "ShortHopsAdaptK8H5M2TrueVeto_vs_ShortHopsK1H4TrueVeto": paired_3seed_comparison(ep_fr_sh_k8_tv, ep_fr_sh_tv),
        "ZoomQMCost_vs_HJEPA3_repro": paired_3seed_comparison(ep_fr_qm, ep_fr_hj3),
        "ZoomQMCost_vs_HWM3_repro": paired_3seed_comparison(ep_fr_qm, ep_fr_hwm3),
        "ZoomQMCost_vs_ZoomL2": paired_3seed_comparison(ep_fr_qm, ep_fr_l2),
        "ZoomQMCost_vs_ZoomMSE": paired_3seed_comparison(ep_fr_qm, ep_fr_mse),
        "ZoomQMCost_vs_FlatQMCost": paired_3seed_comparison(ep_fr_qm, ep_fr_flat_qm),
        "FlatQMCost_vs_FlatL2": paired_3seed_comparison(ep_fr_flat_qm, ep_fr_flat),
        "ZoomL2_vs_FlatL2": paired_3seed_comparison(ep_fr_l2, ep_fr_flat),
        "ZoomL2_vs_ShortHopsTrueExactVeto": paired_3seed_comparison(ep_fr_l2, ep_fr_sh_tv),
        "ZoomL2_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_fr_l2, ep_fr_sh_nv_dp),
        "ZoomL2_vs_HJEPA3_repro": paired_3seed_comparison(ep_fr_l2, ep_fr_hj3),
        "ShortHopsTrueExactVeto_vs_ShortHopsNoVetoDoublePass": paired_3seed_comparison(ep_fr_sh_tv, ep_fr_sh_nv_dp),
        "ZoomQMCost_vs_Published_HJEPA3_welch3": welch_from_summary(
            fr_qm_exact[0], fr_qm_exact[1], 3,
            published["fourroom"]["H_JEPA_3"]["mean_pct"], published["fourroom"]["H_JEPA_3"]["se_pct"], 3,
        ),
        "ZoomQMCost_vs_Published_HWM3_welch3": welch_from_summary(
            fr_qm_exact[0], fr_qm_exact[1], 3,
            published["fourroom"]["HWM_3"]["mean_pct"], published["fourroom"]["HWM_3"]["se_pct"], 3,
        ),
    }

    # ==================== DATASETS, CHECKPOINTS & DIAGNOSTICS ====================
    datasets_and_diagnostics = {
        "pusht": {
            "env_id": "swm/PushT-v1",
            "obs_resolution": "224x224 RGB",
            "action_block": 5,
            "latent_dim": int(m_swm_enc["pusht"]["latent_dim"]),
            "dataset_file": "pusht_expert_train.h5",
            "dataset_size_gb": float(m_swm_stage["pusht"]["h5_size_gb"]),
            "total_h5_episodes": int(m_swm_stage["pusht"]["num_episodes"]),
            "train_episodes": int(m_swm_enc["pusht"]["n_train_eps"]),
            "train_blocks": int(m_swm_enc["pusht"]["n_train_blocks"]),
            "test_episodes": int(m_swm_enc["pusht"]["n_test_eps"]),
            "test_blocks": int(m_swm_enc["pusht"]["n_test_blocks"]),
            "eval_horizons_steps": [25, 50, 75],
            "checkpoints_mb": {"lewm_pusht": float(m_swm_stage["pusht"]["ckpt_size_mb"])},
            "encoded_latent_cache_mb": float(m_swm_enc["pusht"]["cache_mb"]),
            "diag_source_split": "train (lewm_bridge.py:254-262)",
            "latent_diagnostics": {
                "d1": float(m_swm_enc["pusht"]["d1"]),
                "d_rand": float(m_swm_enc["pusht"]["d_rand"]),
                "sat_ratio": float(m_swm_enc["pusht"]["sat_ratio"]),
                "veto_allowed_pat006": bool(m_swm_enc["pusht"]["veto_allowed_pat006"]),
                "qm_val_spearman_unified_3seed_mean": pt_uni["qm_val_spearman_mean"],
                "qm_val_spearman_v1": float(pt_v1["train_logs_100"]["qm"]["qm/val_spearman"]),
                "l2_val_spearman": float(pt_v1["train_logs_100"]["qm"]["qm/val_l2_spearman"]),
                "qm_d1_mean_unified": pt_uni["qm_d1_mean"],
                "qm_d_rand_mean_unified": pt_uni["qm_d_rand_mean"],
                "qm_d_rand_mean_v1": float(pt_v1["train_logs_100"]["qm"]["qm/d_rand_mean"]),
            },
            "cache_4k": {
                "cache_filename": "lewm_pusht_latents_4k.pt",
                "cache_mb": float(m_swm_enc_4k["pusht"]["cache_mb"]),
                "n_train_eps": int(m_swm_enc_4k["pusht"]["n_train_eps"]),
                "n_new_encoded_eps": int(m_swm_enc_4k["pusht"]["n_new_encoded_eps"]),
                "n_train_blocks": int(m_swm_enc_4k["pusht"]["n_train_blocks"]),
                "n_test_eps": int(m_swm_enc_4k["pusht"]["n_test_eps"]),
                "n_extra_excluded_test_eps": int(m_swm_enc_4k["pusht"]["n_extra_excluded_test_eps"]),
                "n_test_blocks": int(m_swm_enc_4k["pusht"]["n_test_blocks"]),
                "disjoint_from_orig_test_verified": bool(m_swm_enc_4k["pusht"]["disjoint_from_orig_test_verified"]),
                "disjoint_from_extra_test_verified": bool(m_swm_enc_4k["pusht"]["disjoint_from_extra_test_verified"]),
                "d1": float(m_swm_enc_4k["pusht"]["d1"]),
                "d_rand": float(m_swm_enc_4k["pusht"]["d_rand"]),
                "sat_ratio": float(m_swm_enc_4k["pusht"]["sat_ratio"]),
                "veto_allowed_pat006": bool(m_swm_enc_4k["pusht"]["veto_allowed_pat006"]),
                "copy_nvme_s": float(m_swm_enc_4k["pusht"]["copy_nvme_s"]),
                "encode_wall_s": float(m_swm_enc_4k["pusht"]["wall_s"]),
                "qm_val_spearman_4k_3seed_mean": pt_zm_4k["qm_val_spearman_mean"],
                "qm_d1_mean_4k_3seed": pt_zm_4k["qm_d1_mean"],
                "qm_d_rand_mean_4k_3seed": pt_zm_4k["qm_d_rand_mean"],
                "h_max_self_cal_4k_3seed_mean": pt_zm_4k["mean_h_max_self_cal"],
            },
        },
        "tworoom": {
            "env_id": "swm/TwoRoom-v1",
            "obs_resolution": "224x224 RGB",
            "action_block": 5,
            "latent_dim": int(m_swm_enc["tworoom"]["latent_dim"]),
            "dataset_file": "tworoom.h5",
            "dataset_size_gb": float(m_swm_stage["tworoom"]["h5_size_gb"]),
            "total_h5_episodes": int(m_swm_stage["tworoom"]["num_episodes"]),
            "train_episodes": int(m_swm_enc["tworoom"]["n_train_eps"]),
            "train_blocks": int(m_swm_enc["tworoom"]["n_train_blocks"]),
            "test_episodes": int(m_swm_enc["tworoom"]["n_test_eps"]),
            "test_blocks": int(m_swm_enc["tworoom"]["n_test_blocks"]),
            "eval_horizons_steps": [25, 50, 75],
            "checkpoints_mb": {"lewm_tworooms": float(m_swm_stage["tworoom"]["ckpt_size_mb"])},
            "encoded_latent_cache_mb": float(m_swm_enc["tworoom"]["cache_mb"]),
            "diag_source_split": "train (lewm_bridge.py:254-262)",
            "latent_diagnostics": {
                "d1": float(m_swm_enc["tworoom"]["d1"]),
                "d_rand": float(m_swm_enc["tworoom"]["d_rand"]),
                "sat_ratio": float(m_swm_enc["tworoom"]["sat_ratio"]),
                "veto_allowed_pat006": bool(m_swm_enc["tworoom"]["veto_allowed_pat006"]),
                "qm_val_spearman_unified_3seed_mean": tr_uni["qm_val_spearman_mean"],
                "qm_val_spearman_v1": float(tr_v1["train_logs_100"]["qm"]["qm/val_spearman"]),
                "l2_val_spearman": float(tr_v1["train_logs_100"]["qm"]["qm/val_l2_spearman"]),
                "qm_d1_mean_unified": tr_uni["qm_d1_mean"],
                "qm_d_rand_mean_unified": tr_uni["qm_d_rand_mean"],
                "qm_d_rand_mean_100pct_v1": float(tr_v1["train_logs_100"]["qm"]["qm/d_rand_mean"]),
                "qm_d_rand_mean_25pct_v1": float(tr_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/d_rand_mean"]),
            },
            "cache_4k": {
                "cache_filename": "lewm_tworoom_latents_4k.pt",
                "cache_mb": float(m_swm_enc_4k["tworoom"]["cache_mb"]),
                "n_train_eps": int(m_swm_enc_4k["tworoom"]["n_train_eps"]),
                "n_new_encoded_eps": int(m_swm_enc_4k["tworoom"]["n_new_encoded_eps"]),
                "n_train_blocks": int(m_swm_enc_4k["tworoom"]["n_train_blocks"]),
                "n_test_eps": int(m_swm_enc_4k["tworoom"]["n_test_eps"]),
                "n_extra_excluded_test_eps": int(m_swm_enc_4k["tworoom"]["n_extra_excluded_test_eps"]),
                "n_test_blocks": int(m_swm_enc_4k["tworoom"]["n_test_blocks"]),
                "disjoint_from_orig_test_verified": bool(m_swm_enc_4k["tworoom"]["disjoint_from_orig_test_verified"]),
                "disjoint_from_extra_test_verified": bool(m_swm_enc_4k["tworoom"]["disjoint_from_extra_test_verified"]),
                "d1": float(m_swm_enc_4k["tworoom"]["d1"]),
                "d_rand": float(m_swm_enc_4k["tworoom"]["d_rand"]),
                "sat_ratio": float(m_swm_enc_4k["tworoom"]["sat_ratio"]),
                "veto_allowed_pat006": bool(m_swm_enc_4k["tworoom"]["veto_allowed_pat006"]),
                "copy_nvme_s": float(m_swm_enc_4k["tworoom"]["copy_nvme_s"]),
                "encode_wall_s": float(m_swm_enc_4k["tworoom"]["wall_s"]),
                "qm_val_spearman_4k_3seed_mean": tr_zm_4k["qm_val_spearman_mean"],
                "qm_d1_mean_4k_3seed": tr_zm_4k["qm_d1_mean"],
                "qm_d_rand_mean_4k_3seed": tr_zm_4k["qm_d_rand_mean"],
                "h_max_self_cal_4k_3seed_mean": tr_zm_4k["mean_h_max_self_cal"],
            },
        },
        "antmaze": {
            "env_id": "swm/OGBAntMaze-v0 (maze_type=medium)",
            "obs_resolution": "64x64 back-facing RGB + 27-d proprio (qpos[2:], qvel)",
            "action_block": 5,
            "eval_budget_steps": 350,
            "eval_suite": "eval_trajs/ant/expert_grid_d3_n50.pt (50 tasks, 3 grid cells apart)",
            "offline_stitch_span_note": "Offline dataset combines 12,500 explore + 12,500 stitch 400-step episodes (stitch drives lightly noised expert toward goals 4 cells away; Zhang et al. 2026a App. B(b)).",
            "latent_dim": 384,
            "dataset_file": "visual_antmaze_medium_explore_stitch_train.h5",
            "dataset_size_mb": float(m_am_stage42["files"]["visual_antmaze_medium_explore_stitch_train.h5"]),
            "train_episodes": int(m_am_enc42["n_train_eps"]),
            "train_blocks": int(m_am_enc42["n_train_blocks"]),
            "val_episodes": int(m_am_enc42["n_val_eps"]),
            "val_blocks": int(m_am_enc42["n_val_blocks"]),
            "checkpoints_mb": {
                "ant_lewm": float(m_am_stage42["files"]["ant/ant_lewm/seed42/ant_lewm_object.ckpt"]),
                "ant_hjepa_l3": float(m_am_stage42["files"]["ant/ant_hjepa_l3/seed42/ant_hjepa_l3_object.ckpt"]),
            },
            "encoded_latent_cache_mb_per_seed": float(m_am_enc42["lewm_cache_mb"]),
            "diag_source_split": "val (held-out visual_antmaze_medium_stitch_val.h5, disjoint from 50 official eval tasks; qm_d_rand computed strictly on train)",
            "latent_diagnostics": {
                "ant_lewm_l1_per_seed": {
                    "42": m_am_enc42["diag_ant_lewm_l1"],
                    "43": m_am_enc4344["per_seed"]["43"]["diag_ant_lewm_l1"],
                    "44": m_am_enc4344["per_seed"]["44"]["diag_ant_lewm_l1"],
                },
                "ant_lewm_l1_3seed_mean": {
                    "d1": round(float(np.mean([m_am_enc42["diag_ant_lewm_l1"]["d1"], m_am_enc4344["per_seed"]["43"]["diag_ant_lewm_l1"]["d1"], m_am_enc4344["per_seed"]["44"]["diag_ant_lewm_l1"]["d1"]])), 4),
                    "d_rand": round(float(np.mean([m_am_enc42["diag_ant_lewm_l1"]["d_rand"], m_am_enc4344["per_seed"]["43"]["diag_ant_lewm_l1"]["d_rand"], m_am_enc4344["per_seed"]["44"]["diag_ant_lewm_l1"]["d_rand"]])), 4),
                    "sat_ratio": round(float(np.mean([m_am_enc42["diag_ant_lewm_l1"]["sat_ratio"], m_am_enc4344["per_seed"]["43"]["diag_ant_lewm_l1"]["sat_ratio"], m_am_enc4344["per_seed"]["44"]["diag_ant_lewm_l1"]["sat_ratio"]])), 4),
                    "knn_xy_median_m": round(float(np.mean([m_am_enc42["diag_ant_lewm_l1"]["knn_xy_median_m"], m_am_enc4344["per_seed"]["43"]["diag_ant_lewm_l1"]["knn_xy_median_m"], m_am_enc4344["per_seed"]["44"]["diag_ant_lewm_l1"]["knn_xy_median_m"]])), 4),
                    "knn_xy_p90_m": round(float(np.mean([m_am_enc42["diag_ant_lewm_l1"]["knn_xy_p90_m"], m_am_enc4344["per_seed"]["43"]["diag_ant_lewm_l1"]["knn_xy_p90_m"], m_am_enc4344["per_seed"]["44"]["diag_ant_lewm_l1"]["knn_xy_p90_m"]])), 4),
                    "rand_xy_median_m": 9.32,
                },
                "ant_hjepa_l3_s42": m_am_enc42["diag_ant_hjepa_l3"],
                "qm_v2_val_spearman_mean": am_v2["qm_val_spearman_mean"],
                "l2_val_spearman_mean": am_v2["l2_val_spearman_mean"],
                "qm_v3_val_spearman_mean": am_v3["qm_val_spearman_mean"],
            },
        },
        "cube": {
            "env_id": "swm/OGBCube-v0 (single, pure vision)",
            "obs_resolution": "224x224 RGB",
            "action_block": 5,
            "goal_offset_steps": 20,
            "eval_budget_steps": 30,
            "eval_suite": "eval_trajs/ogbench/goal_offset_20_pickup_val.pt (50 tasks, batch_size=1)",
            "latent_dim": 192,
            "dataset_file": "quentinll/lewm-cube (cube_single_expert.tar.zst, split_cube.py: first 9,800 eps train)",
            "dataset_archive_gb": 46.2,
            "total_h5_episodes": int(m_cb_enc["h5_meta"]["num_episodes"]),
            "train_episodes": int(m_cb_enc["n_train_eps"]),
            "train_blocks": int(m_cb_enc["n_train_blocks"]),
            "val_episodes": int(m_cb_enc["n_val_eps"]),
            "val_blocks": int(m_cb_enc["n_val_blocks"]),
            "checkpoints_mb": {
                "cube_lewm": float(m_cb_stage["files"]["cube/cube_lewm/seed42/cube_lewm_object.ckpt"]),
                "cube_hjepa_l3": float(m_cb_stage["files"]["cube/cube_hjepa_l3/seed42/cube_hjepa_l3_object.ckpt"]),
                "cube_hjepa_l4": float(m_cb_stage["files"]["cube/cube_hjepa_l4/seed42/cube_hjepa_l4_object.ckpt"]),
            },
            "encoded_latent_cache_mb_per_seed": float(m_cb_enc["per_seed"]["42"]["cache_mb"]),
            "diag_source_split": "val (held-out last 200 episodes, disjoint from 50 official eval tasks; qm_d_rand computed strictly on train)",
            "latent_diagnostics": {
                "per_seed": {s: m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"] for s in ("42", "43", "44")},
                "3seed_mean": {
                    "d1": round(float(np.mean([m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"]["d1"] for s in ("42", "43", "44")])), 4),
                    "d_rand": round(float(np.mean([m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"]["d_rand"] for s in ("42", "43", "44")])), 4),
                    "sat_ratio": round(float(np.mean([m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"]["sat_ratio"] for s in ("42", "43", "44")])), 4),
                    "knn_cube_xyz_median_m": round(float(np.mean([m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"]["knn_cube_xyz_median_m"] for s in ("42", "43", "44")])), 4),
                    "knn_cube_xyz_median_mm": round(float(np.mean([m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"]["knn_cube_xyz_median_m"] for s in ("42", "43", "44")])) * 1000.0, 2),
                    "knn_cube_xyz_p90_m": round(float(np.mean([m_cb_enc["per_seed"][s]["diag_cube_lewm_l1"]["knn_cube_xyz_p90_m"] for s in ("42", "43", "44")])), 4),
                    "rand_cube_xyz_median_m": 0.2424,
                },
                "qm_val_spearman_mean": cb_rh2["qm_val_spearman_mean"],
                "l2_val_spearman_mean": cb_rh2["l2_val_spearman_mean"],
                "qm_d_rand_mean": cb_rh2["qm_d_rand_mean"],
            },
        },
        "fourroom": {
            "env_id": "swm/FourRoomDistractors-v0 (close_door_prob=0.5, d1: 1 single Poisson-teleporting distractor tau=35)",
            "n_distractors_verified": 1,
            "n_distractors_note": "Verified against upstream kevinghst/H-JEPA fourroom_tp35_d1.yaml (min_distractors=1, max_distractors=1) and arXiv:2610.06805v2 Sec. 3 & App. B ('a single distractor dot').",
            "obs_resolution": "224x224 RGB",
            "action_block": 5,
            "goal_offset_steps": 60,
            "eval_budget_steps": 210,
            "eval_suite": "eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt (50 tasks)",
            "latent_dim": 192,
            "dataset_file": "fourroom_tp35_d1.h5",
            "dataset_size_mb": float(m_fr_stage["files"]["fourroom_tp35_d1.h5"]),
            "train_episodes": int(m_fr_enc["n_train_eps"]),
            "train_blocks": int(m_fr_enc["n_train_blocks"]),
            "val_episodes": int(m_fr_enc["n_val_eps"]),
            "checkpoints_mb": {
                "fourroom_lewm": float(m_fr_stage["files"]["fourroom/fourroom_lewm/seed42/fourroom_lewm_object.ckpt"]),
                "fourroom_hjepa_l3": float(m_fr_stage["files"]["fourroom/fourroom_hjepa_l3/seed42/fourroom_hjepa_l3_object.ckpt"]),
                "fourroom_hwm_l3": float(m_fr_stage["files"]["fourroom/fourroom_hwm_l3/seed42/fourroom_hwm_l3_object.ckpt"]),
            },
            "encoded_latent_cache_mb_per_seed": float(m_fr_enc["per_seed"]["42"]["cache_mb"]),
            "diag_source_split": "val (held-out fourroom_tp35_d1_val.h5, disjoint from 50 official eval tasks; qm_d_rand computed strictly on train)",
            "latent_diagnostics": {
                "per_seed": {s: m_fr_enc["per_seed"][s]["diag"] for s in ("42", "43", "44")},
                "3seed_mean": {
                    "d1": round(float(np.mean([m_fr_enc["per_seed"][s]["diag"]["d1"] for s in ("42", "43", "44")])), 4),
                    "d_rand": round(float(np.mean([m_fr_enc["per_seed"][s]["diag"]["d_rand"] for s in ("42", "43", "44")])), 4),
                    "sat_ratio": round(float(np.mean([m_fr_enc["per_seed"][s]["diag"]["sat_ratio"] for s in ("42", "43", "44")])), 4),
                    "knn_agent_xy_median_px": round(float(np.mean([m_fr_enc["per_seed"][s]["diag"]["knn_agent_xy_median"] for s in ("42", "43", "44")])), 2),
                    "knn_agent_xy_p90_px": round(float(np.mean([m_fr_enc["per_seed"][s]["diag"]["knn_agent_xy_p90"] for s in ("42", "43", "44")])), 2),
                    "rand_agent_xy_median_px": 98.85,
                    "knn_distractor0_xy_median_px": round(float(np.mean([m_fr_enc["per_seed"][s]["diag"]["knn_distractor0_xy_median"] for s in ("42", "43", "44")])), 2),
                },
                "qm_val_spearman_mean": fr_l2["qm_val_spearman_mean"],
                "l2_val_spearman_mean": fr_l2["l2_val_spearman_mean"],
            },
        },
    }

    # ==================== READY-TO-PLOT SUMMARY TABLES ====================
    summary_tables = {
        "master_five_benchmark_table": [
            {
                "benchmark": "Push-T (h=75)",
                "key": "pusht",
                "flat_mean": 16.0, "flat_se": 0.0,
                "shorthops_true_exact_veto_mean": 58.0, "shorthops_true_exact_veto_se": 0.0,
                "shorthops_noveto_mean": 48.0, "shorthops_noveto_se": 0.0,
                "shorthops_exact_mean": 58.0, "shorthops_exact_se": 0.0,
                "shorthops_4k_3seed_mean": pt_sh_k8_4k_3s["mean_success_pct"],
                "shorthops_4k_3seed_se": pt_sh_k8_4k_3s["se_success_pct"],
                "hjepa_repro_mean": None, "hjepa_repro_se": None,
                "hjepa_pub_mean": None, "hjepa_pub_se": None,
                "zoom_primary_mean": pt_uni["horizons"]["h75"]["mean_success_pct"],
                "zoom_primary_se": pt_uni["horizons"]["h75"]["se_success_pct"],
                "zoom_4k_3seed_mean": pt_zm_4k["mean_success_pct"],
                "zoom_4k_3seed_se": pt_zm_4k["se_success_pct"],
                "zoom_secondary_label": "Strict RH=5 (s42)",
                "zoom_secondary_mean": 61.0, "zoom_secondary_se": 0.0,
                "zoom_label": "Zoom-JEPA v2 (Unified, 3-seed)",
            },
            {
                "benchmark": "TwoRoom (h=75)",
                "key": "tworoom",
                "primary_split_note": "Held-Out split_seed=1337 (4k) is the primary TwoRoom benchmark (Zoom 89.00+/-1.15% vs SH 4k 64.33+/-1.86%); Dev split_seed=42 (4k: Zoom 81.67+/-0.88% vs SH 4k 67.67+/-1.76%) is diagnostic.",
                "flat_mean": 30.0, "flat_se": 0.0,
                "flat_heldout_mean": 31.0, "flat_heldout_se": 0.0,
                "shorthops_true_exact_veto_mean": 76.0, "shorthops_true_exact_veto_se": 0.0,
                "shorthops_noveto_mean": 76.0, "shorthops_noveto_se": 0.0,
                "shorthops_exact_mean": 76.0, "shorthops_exact_se": 0.0,
                "shorthops_4k_3seed_heldout_mean": tr_sh_k8_4k_fresh_3s["mean_success_pct"],
                "shorthops_4k_3seed_heldout_se": tr_sh_k8_4k_fresh_3s["se_success_pct"],
                "shorthops_4k_3seed_dev_mean": tr_sh_k8_4k_3s["mean_success_pct"],
                "shorthops_4k_3seed_dev_se": tr_sh_k8_4k_3s["se_success_pct"],
                "hjepa_repro_mean": None, "hjepa_repro_se": None,
                "hjepa_pub_mean": None, "hjepa_pub_se": None,
                "zoom_primary_mean": tr_uni["horizons"]["h75"]["mean_success_pct"],
                "zoom_primary_se": tr_uni["horizons"]["h75"]["se_success_pct"],
                "zoom_4k_3seed_heldout_mean": tr_zm_4k_fresh["mean_success_pct"],
                "zoom_4k_3seed_heldout_se": tr_zm_4k_fresh["se_success_pct"],
                "zoom_4k_3seed_dev_mean": tr_zm_4k["mean_success_pct"],
                "zoom_4k_3seed_dev_se": tr_zm_4k["se_success_pct"],
                "zoom_secondary_label": "Zero-Retrain v2 (s42)",
                "zoom_secondary_mean": 83.0, "zoom_secondary_se": 0.0,
                "zoom_label": "Zoom-JEPA v2 (Unified, 3-seed)",
            },
            {
                "benchmark": "Visual AntMaze",
                "key": "antmaze",
                "flat_mean": am_flat["mean_success_pct"], "flat_se": am_flat["se_success_pct"],
                "shorthops_true_exact_veto_mean": am_sh_tv["mean_success_pct"], "shorthops_true_exact_veto_se": am_sh_tv["se_success_pct"],
                "shorthops_noveto_mean": am_sh_nv_dp["mean_success_pct"], "shorthops_noveto_se": am_sh_nv_dp["se_success_pct"],
                "shorthops_exact_mean": am_sh_tv["mean_success_pct"], "shorthops_exact_se": am_sh_tv["se_success_pct"],
                "hjepa_repro_mean": am_hj3["mean_success_pct"], "hjepa_repro_se": am_hj3["se_success_pct"],
                "hjepa_pub_mean": 73.3, "hjepa_pub_se": 3.5, "hjepa_name": "H-JEPA-3",
                "zoom_primary_mean": am_v2["mean_success_pct"], "zoom_primary_se": am_v2["se_success_pct"],
                "zoom_secondary_label": "Zoom-JEPA v3 (Offline-Stitched)",
                "zoom_secondary_mean": am_v3["mean_success_pct"], "zoom_secondary_se": am_v3["se_success_pct"],
                "zoom_label": "Zoom-JEPA v2 (0-Graph, 3-seed)",
            },
            {
                "benchmark": "OGBench-Cube",
                "key": "cube",
                "flat_mean": cb_flat["mean_success_pct"], "flat_se": cb_flat["se_success_pct"],
                "shorthops_true_exact_veto_mean": cb_sh_tv["mean_success_pct"], "shorthops_true_exact_veto_se": cb_sh_tv["se_success_pct"],
                "shorthops_noveto_mean": cb_sh_nv_dp["mean_success_pct"], "shorthops_noveto_se": cb_sh_nv_dp["se_success_pct"],
                "shorthops_exact_mean": cb_sh_tv["mean_success_pct"], "shorthops_exact_se": cb_sh_tv["se_success_pct"],
                "hjepa_repro_mean": cb_hj4["mean_success_pct"], "hjepa_repro_se": cb_hj4["se_success_pct"],
                "hjepa_pub_mean": 62.7, "hjepa_pub_se": 2.4, "hjepa_name": "H-JEPA-4",
                "zoom_primary_mean": cb_rh2["mean_success_pct"], "zoom_primary_se": cb_rh2["se_success_pct"],
                "zoom_secondary_label": "Zoom-JEPA v2 Adaptive (RH=1)",
                "zoom_secondary_mean": cb_rh1["mean_success_pct"], "zoom_secondary_se": cb_rh1["se_success_pct"],
                "zoom_label": "Zoom-JEPA v2 (Strict RH=2)",
            },
            {
                "benchmark": "FourRoom Distractors",
                "key": "fourroom",
                "flat_mean": fr_flat["mean_success_pct"], "flat_se": fr_flat["se_success_pct"],
                "shorthops_true_exact_veto_mean": fr_sh_tv["mean_success_pct"], "shorthops_true_exact_veto_se": fr_sh_tv["se_success_pct"],
                "shorthops_noveto_mean": fr_sh_nv_dp["mean_success_pct"], "shorthops_noveto_se": fr_sh_nv_dp["se_success_pct"],
                "shorthops_exact_mean": fr_sh_tv["mean_success_pct"], "shorthops_exact_se": fr_sh_tv["se_success_pct"],
                "hjepa_repro_mean": fr_hj3["mean_success_pct"], "hjepa_repro_se": fr_hj3["se_success_pct"],
                "hjepa_pub_mean": 96.0, "hjepa_pub_se": 1.1, "hjepa_name": "H-JEPA-3",
                "hwm_repro_mean": fr_hwm3["mean_success_pct"], "hwm_repro_se": fr_hwm3["se_success_pct"],
                "hwm_pub_mean": 99.3, "hwm_pub_se": 0.7,
                "zoom_primary_mean": fr_qm["mean_success_pct"], "zoom_primary_se": fr_qm["se_success_pct"],
                "zoom_secondary_label": "Zoom-JEPA v2 (L2Cost)",
                "zoom_secondary_mean": fr_l2["mean_success_pct"], "zoom_secondary_se": fr_l2["se_success_pct"],
                "zoom_label": "Zoom-JEPA v2 (QM-Cost)",
            },
        ],
        "flow_vs_mse_ablation_table": [
            {
                "benchmark": "Push-T (h=75, s42 paired, rev_leak=0)",
                "n_trials": 100,
                "mse_mean": 62.0, "mse_se": 0.0,
                "flow_mean": 74.0, "flow_se": 0.0,
                "gain_pp": 12.0,
                "test_type": "paired_mcnemar_n100",
                "p_value": pusht_stats["h75_Flow_vs_MSE_v1_paired"]["mcnemar_exact_p"],
                "p_formatted": pusht_stats["h75_Flow_vs_MSE_v1_paired"]["mcnemar_exact_p_formatted"],
                "wins": pusht_stats["h75_Flow_vs_MSE_v1_paired"]["wins"],
                "losses": pusht_stats["h75_Flow_vs_MSE_v1_paired"]["losses"],
            },
            {
                "benchmark": "TwoRoom (h=75, s42 paired Fresh vs MSE, rev_leak=0)",
                "n_trials": 100,
                "mse_mean": 75.0, "mse_se": 0.0,
                "flow_mean": 83.0, "flow_se": 0.0,
                "gain_pp": 8.0,
                "test_type": "paired_mcnemar_n100",
                "p_value": tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["mcnemar_exact_p"],
                "p_formatted": tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["mcnemar_exact_p_formatted"],
                "wins": tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["wins"],
                "losses": tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["losses"],
                "note": "Unconfounded comparison: both ZoomJEPA_v2_Fresh (Flow) and ZoomJEPA_v2_MSE use use_persistent_stack=False and rev_leak=0.0.",
            },
            {
                "benchmark": "Visual AntMaze (3-seed)",
                "n_trials": 150,
                "mse_mean": am_mse["mean_success_pct"], "mse_se": am_mse["se_success_pct"],
                "flow_mean": am_v2["mean_success_pct"], "flow_se": am_v2["se_success_pct"],
                "gain_pp": antmaze_stats["ZoomV2_vs_ZoomMSE"]["diff_pp"],
                "test_type": "task_clustered_paired_t_n50",
                "p_value": antmaze_stats["ZoomV2_vs_ZoomMSE"]["task_clustered_paired_t"]["p"],
                "p_formatted": antmaze_stats["ZoomV2_vs_ZoomMSE"]["task_clustered_paired_t"]["p_formatted"],
                "wilcoxon_p": antmaze_stats["ZoomV2_vs_ZoomMSE"]["task_clustered_wilcoxon"]["p"],
                "wins": antmaze_stats["ZoomV2_vs_ZoomMSE"]["paired_trial_counts_n150"]["wins"],
                "losses": antmaze_stats["ZoomV2_vs_ZoomMSE"]["paired_trial_counts_n150"]["losses"],
            },
            {
                "benchmark": "OGBench-Cube (strict RH=2, 3-seed)",
                "n_trials": 150,
                "mse_mean": cb_mse["mean_success_pct"], "mse_se": cb_mse["se_success_pct"],
                "flow_mean": cb_rh2["mean_success_pct"], "flow_se": cb_rh2["se_success_pct"],
                "gain_pp": cube_stats["ZoomRH2_vs_ZoomMSE_RH2"]["diff_pp"],
                "test_type": "task_clustered_paired_t_n50",
                "p_value": cube_stats["ZoomRH2_vs_ZoomMSE_RH2"]["task_clustered_paired_t"]["p"],
                "p_formatted": cube_stats["ZoomRH2_vs_ZoomMSE_RH2"]["task_clustered_paired_t"]["p_formatted"],
                "wilcoxon_p": cube_stats["ZoomRH2_vs_ZoomMSE_RH2"]["task_clustered_wilcoxon"]["p"],
                "wins": cube_stats["ZoomRH2_vs_ZoomMSE_RH2"]["paired_trial_counts_n150"]["wins"],
                "losses": cube_stats["ZoomRH2_vs_ZoomMSE_RH2"]["paired_trial_counts_n150"]["losses"],
            },
            {
                "benchmark": "FourRoom Distractors (3-seed)",
                "n_trials": 150,
                "mse_mean": fr_mse["mean_success_pct"], "mse_se": fr_mse["se_success_pct"],
                "flow_mean": fr_qm["mean_success_pct"], "flow_se": fr_qm["se_success_pct"],
                "gain_pp": fourroom_stats["ZoomQMCost_vs_ZoomMSE"]["diff_pp"],
                "test_type": "task_clustered_paired_t_n50",
                "p_value": fourroom_stats["ZoomQMCost_vs_ZoomMSE"]["task_clustered_paired_t"]["p"],
                "p_formatted": fourroom_stats["ZoomQMCost_vs_ZoomMSE"]["task_clustered_paired_t"]["p_formatted"],
                "wins": fourroom_stats["ZoomQMCost_vs_ZoomMSE"]["paired_trial_counts_n150"]["wins"],
                "losses": fourroom_stats["ZoomQMCost_vs_ZoomMSE"]["paired_trial_counts_n150"]["losses"],
                "note": "Ceiling regime (99.33% vs 100.00%).",
            },
        ],
        "cube_replan_parity_table": {
            "Flat_LeWM": {
                "RH2": {"mean": cb_flat["mean_success_pct"], "se": cb_flat["se_success_pct"], "solves_per_ep": 3.0, "wall_s": cb_flat["mean_eval_wall_s"]},
                "RH1": {"mean": cb_flat_rh1["mean_success_pct"], "se": cb_flat_rh1["se_success_pct"], "solves_per_ep": 6.0, "wall_s": cb_flat_rh1["mean_eval_wall_s"]},
                "delta_rh1_minus_rh2_pp": round(100.0 * (cb_flat_rh1["pooled_n_success"] - cb_flat["pooled_n_success"]) / 150.0, 2),
            },
            "ShortHops_TrueExactVeto": {
                "RH2": {"mean": cb_sh_tv["mean_success_pct"], "se": cb_sh_tv["se_success_pct"], "solves_per_ep": 3.0, "wall_s": cb_sh_tv["mean_eval_wall_s"]},
                "RH1": None,
            },
            "ShortHops_NoVeto_DoublePass": {
                "RH2": {"mean": cb_sh_nv_dp["mean_success_pct"], "se": cb_sh_nv_dp["se_success_pct"], "solves_per_ep": 3.0, "wall_s": cb_sh_nv_dp["mean_eval_wall_s"]},
                "RH1": None,
            },
            "ShortHops_Adapt_k8_NoVeto": {
                "RH2": {"mean": cb_sh_ad_k8_nv["mean_success_pct"], "se": cb_sh_ad_k8_nv["se_success_pct"], "solves_per_ep": 3.0, "wall_s": cb_sh_ad_k8_nv["mean_eval_wall_s"]},
                "RH1": {"mean": cb_sh_ad_k8_nv_rh1["mean_success_pct"], "se": cb_sh_ad_k8_nv_rh1["se_success_pct"], "solves_per_ep": 6.0, "wall_s": cb_sh_ad_k8_nv_rh1["mean_eval_wall_s"]},
                "delta_rh1_minus_rh2_pp": round(100.0 * (cb_sh_ad_k8_nv_rh1["pooled_n_success"] - cb_sh_ad_k8_nv["pooled_n_success"]) / 150.0, 2),
            },
            "H_JEPA_4": {
                "RH2": {"mean": cb_hj4["mean_success_pct"], "se": cb_hj4["se_success_pct"], "solves_per_ep": 3.0, "wall_s": cb_hj4["mean_eval_wall_s"]},
                "RH1": {"mean": cb_hj4_rh1["mean_success_pct"], "se": cb_hj4_rh1["se_success_pct"], "solves_per_ep": 6.0, "wall_s": cb_hj4_rh1["mean_eval_wall_s"]},
                "delta_rh1_minus_rh2_pp": round(100.0 * (cb_hj4_rh1["pooled_n_success"] - cb_hj4["pooled_n_success"]) / 150.0, 2),
            },
            "ZoomJEPA_v2": {
                "RH2": {"mean": cb_rh2["mean_success_pct"], "se": cb_rh2["se_success_pct"], "solves_per_ep": 3.0, "wall_s": cb_rh2["mean_eval_wall_s"]},
                "RH1": {"mean": cb_rh1["mean_success_pct"], "se": cb_rh1["se_success_pct"], "solves_per_ep": 6.0, "wall_s": cb_rh1["mean_eval_wall_s"]},
                "delta_rh1_minus_rh2_pp": round(100.0 * (cb_rh1["pooled_n_success"] - cb_rh2["pooled_n_success"]) / 150.0, 2),
            },
        },
        "fourroom_2x2_factorial": {
            "Flat_L2Cost": {
                "mean_pct": fr_flat["mean_success_pct"], "se_pct": fr_flat["se_success_pct"],
                "pooled": fr_flat["pooled_str"],
                "mean_steps_pooled_weighted": fr_flat["mean_steps_to_success_pooled_weighted"],
                "mean_steps_seed_avg": fr_flat["mean_steps_to_success_seed_avg"],
                "mean_eval_wall_s": fr_flat["mean_eval_wall_s"],
            },
            "Flat_QMCost": {
                "mean_pct": fr_flat_qm["mean_success_pct"], "se_pct": fr_flat_qm["se_success_pct"],
                "pooled": fr_flat_qm["pooled_str"],
                "mean_steps_pooled_weighted": fr_flat_qm["mean_steps_to_success_pooled_weighted"],
                "mean_steps_seed_avg": fr_flat_qm["mean_steps_to_success_seed_avg"],
                "mean_eval_wall_s": fr_flat_qm["mean_eval_wall_s"],
            },
            "Zoom_L2Cost": {
                "mean_pct": fr_l2["mean_success_pct"], "se_pct": fr_l2["se_success_pct"],
                "pooled": fr_l2["pooled_str"],
                "mean_steps_pooled_weighted": fr_l2["mean_steps_to_success_pooled_weighted"],
                "mean_steps_seed_avg": fr_l2["mean_steps_to_success_seed_avg"],
                "mean_eval_wall_s": fr_l2["mean_eval_wall_s"],
            },
            "Zoom_QMCost": {
                "mean_pct": fr_qm["mean_success_pct"], "se_pct": fr_qm["se_success_pct"],
                "pooled": fr_qm["pooled_str"],
                "mean_steps_pooled_weighted": fr_qm["mean_steps_to_success_pooled_weighted"],
                "mean_steps_seed_avg": fr_qm["mean_steps_to_success_seed_avg"],
                "mean_eval_wall_s": fr_qm["mean_eval_wall_s"],
            },
        },
        "qmcost_regime_law_table": [
            {
                "setting": "OGBench-Cube (H2/RH2)",
                "regime": "Distractor-free precision control (7.3 mm k-NN)",
                "l2_mean": cb_rh2["mean_success_pct"], "l2_se": cb_rh2["se_success_pct"],
                "qm_mean": cb_rh2_qm["mean_success_pct"], "qm_se": cb_rh2_qm["se_success_pct"],
                "delta_pp": cube_stats["ZoomRH2QMCost_vs_ZoomRH2L2"]["diff_pp"],
                "t50_p": cube_stats["ZoomRH2QMCost_vs_ZoomRH2L2"]["task_clustered_paired_t"]["p"],
            },
            {
                "setting": "OGBench-Cube (Adaptive RH1)",
                "regime": "Distractor-free precision control (7.3 mm k-NN)",
                "l2_mean": cb_rh1["mean_success_pct"], "l2_se": cb_rh1["se_success_pct"],
                "qm_mean": cb_rh1_qm["mean_success_pct"], "qm_se": cb_rh1_qm["se_success_pct"],
                "delta_pp": cube_stats["ZoomRH1QMCost_vs_ZoomRH1L2"]["diff_pp"],
                "t50_p": cube_stats["ZoomRH1QMCost_vs_ZoomRH1L2"]["task_clustered_paired_t"]["p"],
            },
            {
                "setting": "Visual AntMaze (Zoom v2)",
                "regime": "Distractor-free 3D locomotion (13.6 cm k-NN)",
                "l2_mean": am_v2["mean_success_pct"], "l2_se": am_v2["se_success_pct"],
                "qm_mean": am_qm["mean_success_pct"], "qm_se": am_qm["se_success_pct"],
                "delta_pp": antmaze_stats["ZoomV2QMCost_vs_ZoomV2L2"]["diff_pp"],
                "t50_p": antmaze_stats["ZoomV2QMCost_vs_ZoomV2L2"]["task_clustered_paired_t"]["p"],
            },
            {
                "setting": "FourRoom Distractors (Zoom H=4)",
                "regime": "1 Poisson-teleporting distractor (tau=35)",
                "l2_mean": fr_l2["mean_success_pct"], "l2_se": fr_l2["se_success_pct"],
                "qm_mean": fr_qm["mean_success_pct"], "qm_se": fr_qm["se_success_pct"],
                "delta_pp": fourroom_stats["ZoomQMCost_vs_ZoomL2"]["diff_pp"],
                "t50_p": fourroom_stats["ZoomQMCost_vs_ZoomL2"]["task_clustered_paired_t"]["p"],
            },
            {
                "setting": "FourRoom Distractors (Flat H=23)",
                "regime": "1 Poisson-teleporting distractor (tau=35)",
                "l2_mean": fr_flat["mean_success_pct"], "l2_se": fr_flat["se_success_pct"],
                "qm_mean": fr_flat_qm["mean_success_pct"], "qm_se": fr_flat_qm["se_success_pct"],
                "delta_pp": fourroom_stats["FlatQMCost_vs_FlatL2"]["diff_pp"],
                "t50_p": fourroom_stats["FlatQMCost_vs_FlatL2"]["task_clustered_paired_t"]["p"],
            },
        ],
        "methodological_audit_geodesic_scale_compression_tworoom": {
            "v1_100pct_uncalibrated": {
                "success_h75_pct": 33.0,
                "qm_d_rand_mean": float(tr_v1["train_logs_100"]["qm"]["qm/d_rand_mean"]),
                "qm_val_spearman": float(tr_v1["train_logs_100"]["qm"]["qm/val_spearman"]),
                "mean_zoom_depth_h75": float(tr_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["mean_zoom_depth"]),
                "mean_horizon_eff_h75": float(tr_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["mean_horizon_eff"]),
                "h_max_used": 5.5,
            },
            "v1_25pct_uncalibrated": {
                "success_h75_pct": 69.0,
                "qm_d_rand_mean": float(tr_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/d_rand_mean"]),
                "qm_val_spearman": float(tr_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/val_spearman"]),
                "mean_zoom_depth_h75": float(tr_v1["results_low_cov_25pct"]["ZoomJEPA_Flow_Adaptive_25pct"]["mean_zoom_depth"]),
                "mean_horizon_eff_h75": float(tr_v1["results_low_cov_25pct"]["ZoomJEPA_Flow_Adaptive_25pct"]["mean_horizon_eff"]),
                "h_max_used": 5.5,
            },
            "v2_100pct_zero_retraining_calibrated": {
                "success_h75_pct": 83.0,
                "qm_d_rand_mean": float(tr_v2_aud["diagnostics"]["qm_d_rand"]),
                "h_max_eff": round(min(5.5, 0.55 * float(tr_v2_aud["diagnostics"]["qm_d_rand"])), 2),
                "mean_zoom_depth_h75": float(tr_v2_aud["results"]["ZoomJEPA_v2_Stack"]["h75"]["mean_zoom_depth"]),
                "mean_horizon_eff_h75": float(tr_v2_aud["results"]["ZoomJEPA_v2_Stack"]["h75"]["mean_horizon_eff"]),
                "gain_over_v1_pp": 50.0,
            },
            "v2_100pct_unified_3seed": {
                "mean_h75_pct": tr_uni["horizons"]["h75"]["mean_success_pct"],
                "se_h75_pct": tr_uni["horizons"]["h75"]["se_success_pct"],
            },
        },
        "methodological_audit_shorthops_veto_ablation": {
            "description": (
                "Complete 3-way ShortHops veto audit across all 5 benchmarks comparing: "
                "(1) Proxy L2 veto bug (pre-planner Euclidean heuristic), "
                "(2) NoVeto (graph-only; single-pass on Push-T & AntMaze s42, double-pass 3-seed on AntMaze/Cube/FourRoom), and "
                "(3) TRUE Exact Post-Solver Cost Veto (CEMSolver 'costs' on Push-T; JEPA.criterion() over predicted_embed_0 on AntMaze/Cube/FourRoom; disabled by sat>=0.5 gate on TwoRoom). "
                "Reveals both proxy-veto sabotage (AntMaze 50.7% -> 87.3% NoVeto / 79.3% TrueVeto) AND adversarial gradient-solver cost exploitation on 3D Cube (91.3% false vetoes collapsing Cube 26.7% NoVeto -> 5.3% TrueVeto) vs genuine benefit on FourRoom (96.0% -> 98.7%) and Push-T (48% -> 58% h75, 71% -> 83% h25)."
            ),
            "rows": [
                {
                    "benchmark": "Visual AntMaze (3-seed)",
                    "proxy_veto_mean": am_sh_pr["mean_success_pct"],
                    "proxy_veto_se": am_sh_pr["se_success_pct"],
                    "proxy_veto_rate": am_sh_pr["mean_veto_rate"],
                    "noveto_3seed_mean": am_sh_nv_dp["mean_success_pct"],
                    "noveto_3seed_se": am_sh_nv_dp["se_success_pct"],
                    "noveto_singlepass_s42": am_sh_nv_sp["mean_success_pct"],
                    "noveto_singlepass_s42_wall_s": am_sh_nv_sp["mean_eval_wall_s"],
                    "true_exact_veto_mean": am_sh_tv["mean_success_pct"],
                    "true_exact_veto_se": am_sh_tv["se_success_pct"],
                    "true_exact_veto_rate_all": am_sh_tv["mean_veto_rate"],
                    "true_exact_veto_rate_opp": am_sh_tv["mean_veto_rate_of_opportunities"],
                    "direct_cost_median_vs_thresh": [
                        am_sh_tv["direct_cost_diagnostics"]["median_mean"],
                        am_sh_tv["direct_cost_diagnostics"]["thresh_mean"],
                    ],
                    "delta_true_minus_proxy_pp": round(100.0 * (am_sh_tv["pooled_n_success"] - am_sh_pr["pooled_n_success"]) / 150.0, 2),
                    "delta_true_minus_noveto_pp": round(100.0 * (am_sh_tv["pooled_n_success"] - am_sh_nv_dp["pooled_n_success"]) / 150.0, 2),
                },
                {
                    "benchmark": "OGBench-Cube (3-seed)",
                    "proxy_veto_mean": cb_sh_pr["mean_success_pct"],
                    "proxy_veto_se": cb_sh_pr["se_success_pct"],
                    "proxy_veto_rate": cb_sh_pr["mean_veto_rate"],
                    "noveto_3seed_mean": cb_sh_nv_dp["mean_success_pct"],
                    "noveto_3seed_se": cb_sh_nv_dp["se_success_pct"],
                    "noveto_singlepass_s42": None,
                    "true_exact_veto_mean": cb_sh_tv["mean_success_pct"],
                    "true_exact_veto_se": cb_sh_tv["se_success_pct"],
                    "true_exact_veto_rate_all": cb_sh_tv["mean_veto_rate"],
                    "true_exact_veto_rate_opp": cb_sh_tv["mean_veto_rate_of_opportunities"],
                    "direct_cost_median_vs_thresh": [
                        cb_sh_tv["direct_cost_diagnostics"]["median_mean"],
                        cb_sh_tv["direct_cost_diagnostics"]["thresh_mean"],
                    ],
                    "delta_true_minus_proxy_pp": round(100.0 * (cb_sh_tv["pooled_n_success"] - cb_sh_pr["pooled_n_success"]) / 150.0, 2),
                    "delta_true_minus_noveto_pp": round(100.0 * (cb_sh_tv["pooled_n_success"] - cb_sh_nv_dp["pooled_n_success"]) / 150.0, 2),
                },
                {
                    "benchmark": "FourRoom Distractors (3-seed)",
                    "proxy_veto_mean": fr_sh_pr["mean_success_pct"],
                    "proxy_veto_se": fr_sh_pr["se_success_pct"],
                    "proxy_veto_rate": fr_sh_pr["mean_veto_rate"],
                    "noveto_3seed_mean": fr_sh_nv_dp["mean_success_pct"],
                    "noveto_3seed_se": fr_sh_nv_dp["se_success_pct"],
                    "noveto_singlepass_s42": None,
                    "true_exact_veto_mean": fr_sh_tv["mean_success_pct"],
                    "true_exact_veto_se": fr_sh_tv["se_success_pct"],
                    "true_exact_veto_rate_all": fr_sh_tv["mean_veto_rate"],
                    "true_exact_veto_rate_opp": fr_sh_tv["mean_veto_rate_of_opportunities"],
                    "direct_cost_median_vs_thresh": [
                        fr_sh_tv["direct_cost_diagnostics"]["median_mean"],
                        fr_sh_tv["direct_cost_diagnostics"]["thresh_mean"],
                    ],
                    "delta_true_minus_proxy_pp": round(100.0 * (fr_sh_tv["pooled_n_success"] - fr_sh_pr["pooled_n_success"]) / 150.0, 2),
                    "delta_true_minus_noveto_pp": round(100.0 * (fr_sh_tv["pooled_n_success"] - fr_sh_nv_dp["pooled_n_success"]) / 150.0, 2),
                },
                {
                    "benchmark": "Push-T h=25 (n=100)",
                    "proxy_veto_mean": 70.0, "proxy_veto_se": 0.0,
                    "proxy_veto_rate": float(pt_v1["results_100pct"]["ShortHops_PAT006"]["h25"]["direct_veto_rate"]),
                    "noveto_3seed_mean": None, "noveto_3seed_se": None,
                    "noveto_singlepass_s42": 71.0,
                    "true_exact_veto_mean": 83.0, "true_exact_veto_se": 0.0,
                    "true_exact_veto_rate_all": float(pt_sh_ev_rh5["results"]["h25"]["direct_veto_rate"]),
                    "true_exact_veto_rate_opp": None,
                    "delta_true_minus_proxy_pp": 13.0,
                    "delta_true_minus_noveto_pp": 12.0,
                },
                {
                    "benchmark": "Push-T h=50 (n=100)",
                    "proxy_veto_mean": 67.0, "proxy_veto_se": 0.0,
                    "proxy_veto_rate": float(pt_v1["results_100pct"]["ShortHops_PAT006"]["h50"]["direct_veto_rate"]),
                    "noveto_3seed_mean": None, "noveto_3seed_se": None,
                    "noveto_singlepass_s42": 68.0,
                    "true_exact_veto_mean": 66.0, "true_exact_veto_se": 0.0,
                    "true_exact_veto_rate_all": float(pt_sh_ev_rh5["results"]["h50"]["direct_veto_rate"]),
                    "true_exact_veto_rate_opp": None,
                    "delta_true_minus_proxy_pp": -1.0,
                    "delta_true_minus_noveto_pp": -2.0,
                },
                {
                    "benchmark": "Push-T h=75 (n=100)",
                    "proxy_veto_mean": 54.0, "proxy_veto_se": 0.0,
                    "proxy_veto_rate": float(pt_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["direct_veto_rate"]),
                    "noveto_3seed_mean": None, "noveto_3seed_se": None,
                    "noveto_singlepass_s42": 48.0,
                    "true_exact_veto_mean": 58.0, "true_exact_veto_se": 0.0,
                    "true_exact_veto_rate_all": float(pt_sh_ev_rh5["results"]["h75"]["direct_veto_rate"]),
                    "true_exact_veto_rate_opp": None,
                    "delta_true_minus_proxy_pp": 4.0,
                    "delta_true_minus_noveto_pp": 10.0,
                },
                {
                    "benchmark": "TwoRoom h=75 (n=100, veto OFF)",
                    "proxy_veto_mean": 76.0, "proxy_veto_se": 0.0,
                    "proxy_veto_rate": 0.0,
                    "noveto_3seed_mean": None, "noveto_3seed_se": None,
                    "noveto_singlepass_s42": 76.0,
                    "true_exact_veto_mean": 76.0, "true_exact_veto_se": 0.0,
                    "true_exact_veto_rate_all": 0.0,
                    "true_exact_veto_rate_opp": 0.0,
                    "delta_true_minus_proxy_pp": 0.0,
                    "delta_true_minus_noveto_pp": 0.0,
                },
            ],
        },
        "k8_and_4k_parity_table": {
            "description": (
                "Matched k=8 ShortHops re-implementation/adaptation parity (k=8 start/goal attachment + dg/d1 charging) "
                "across all 5 benchmarks (including matched Cube RH=1 and matched AntMaze hop=4 unbounded Dijkstra controls), "
                "strictly disjoint n=100 TwoRoom fresh held-out confirmation (split_seed=1337, zero retraining), "
                "and matched 4,000-episode Push-T & TwoRoom (original & fresh) parity runs for both ShortHops (re-impl., k=8, 4k) and 3-seed Zoom-JEPA v2 (4k)."
            ),
            "rows": [
                {
                    "benchmark": "Push-T (h=75, orig split, RH=5, 2k, exact CEM veto)",
                    "arm": "ShortHops_Reimpl_k8_2k_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 2k)",
                    "sr_mean_pct": float(pt_sh_k8["results"]["h75"]["success_rate_pct"]),
                    "sr_se_pct": 0.0,
                    "pooled_str": f"{int(pt_sh_k8['results']['h75']['n_success'])}/100",
                    "k1_ref_mean_pct": 58.0,
                    "wp_trig_rate": float(pt_sh_k8["results"]["h75"]["waypoint_trigger_rate"]),
                    "wp_used_rate": float(pt_sh_k8["results"]["h75"]["wp_used_rate"]),
                    "veto_rate_opp_or_plans": float(pt_sh_k8["results"]["h75"]["veto_rate_of_plans"]),
                    "eval_wall_s": float(pt_sh_k8["results"]["h75"]["total_wall_s"]),
                    "total_wall_s": float(pt_sh_k8["wall_s"]),
                    "zoom_vs_arm_diff_pp": pusht_stats["h75_ZoomUnified3seed_vs_ShortHopsReimplK8_2k_RH5"]["diff_pp"],
                    "zoom_vs_arm_p": pusht_stats["h75_ZoomUnified3seed_vs_ShortHopsReimplK8_2k_RH5"]["episode_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "Push-T (h=75, orig split, RH=5, 4k, exact CEM veto)",
                    "arm": "ShortHops_Reimpl_k8_4k_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 4k)",
                    "sr_mean_pct": float(pt_sh_k8_4k_raw["results"]["h75"]["success_rate_pct"]),
                    "sr_se_pct": 0.0,
                    "pooled_str": f"{int(pt_sh_k8_4k_raw['results']['h75']['n_success'])}/100",
                    "k8_2k_ref_mean_pct": float(pt_sh_k8["results"]["h75"]["success_rate_pct"]),
                    "delta_4k_minus_2k_pp": pusht_stats["h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "wp_trig_rate": float(pt_sh_k8_4k_raw["results"]["h75"]["waypoint_trigger_rate"]),
                    "wp_used_rate": float(pt_sh_k8_4k_raw["results"]["h75"]["wp_used_rate"]),
                    "veto_rate_opp_or_plans": float(pt_sh_k8_4k_raw["results"]["h75"]["veto_rate_of_plans"]),
                    "eval_wall_s": float(pt_sh_k8_4k_raw["results"]["h75"]["total_wall_s"]),
                    "total_wall_s": float(pt_sh_k8_4k_raw["wall_s"]),
                    "zoom_4k_vs_arm_diff_pp": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_4k_vs_arm_t100_p": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_arm_wilcoxon_p": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_2k_vs_arm_diff_pp": pusht_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_2k_vs_arm_t100_p": pusht_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "Push-T (h=75, orig split, RH=5, 4k, 3-seed, exact CEM veto)",
                    "arm": "ShortHops_Reimpl_k8_4k_3seed_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 4k, 3-seed)",
                    "sr_mean_pct": pt_sh_k8_4k_3s["mean_success_pct"],
                    "sr_se_pct": pt_sh_k8_4k_3s["se_success_pct"],
                    "ci95_episode_bootstrap_10k_pct": pt_sh_k8_4k_3s["ci95_episode_bootstrap_10k_pct"],
                    "pooled_str": pt_sh_k8_4k_3s["pooled_str"],
                    "mean_cem_solves_per_ep": pt_sh_k8_4k_3s["mean_cem_solves_per_ep"],
                    "wp_trig_rate": pt_sh_k8_4k_3s["horizons"]["h75"]["mean_waypoint_trigger_rate"],
                    "wp_used_rate": pt_sh_k8_4k_3s["mean_wp_used_rate"],
                    "veto_rate_opp_or_plans": pt_sh_k8_4k_3s["horizons"]["h75"]["mean_veto_rate_of_plans"],
                    "eval_wall_s": pt_sh_k8_4k_3s["mean_eval_wall_s"],
                    "total_wall_s": pt_sh_k8_4k_3s["sum_job_wall_s"],
                    "zoom_4k_vs_arm_diff_pp": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_4k_vs_arm_boot95_pp": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["ci95_episode_bootstrap_10k_pp"],
                    "zoom_4k_vs_arm_t100_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_4k_vs_arm_wilcoxon_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_wilcoxon"]["p"],
                    "zoom_4k_vs_arm_sign_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["p"],
                    "zoom_4k_vs_arm_s3_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["seed3_paired_t"]["p"],
                },
                {
                    "benchmark": "Push-T (h=75, orig split, RH=5, 4k, 3-seed)",
                    "arm": "ZoomJEPA_v2_4k_3seed",
                    "display_label": "Zoom-JEPA v2 (4k, 3-seed)",
                    "sr_mean_pct": pt_zm_4k["mean_success_pct"],
                    "sr_se_pct": pt_zm_4k["se_success_pct"],
                    "pooled_str": pt_zm_4k["pooled_str"],
                    "h_max_mean": pt_zm_4k["mean_h_max_self_cal"],
                    "wp_trig_rate": pt_zm_4k["horizons"]["h75"]["mean_waypoint_trigger_rate"],
                    "wp_used_rate": pt_zm_4k["horizons"]["h75"]["mean_wp_used_rate"],
                    "eval_wall_s": pt_zm_4k["mean_eval_wall_s"],
                    "total_wall_s": pt_zm_4k["sum_job_wall_s"],
                    "vs_sh_4k_diff_pp": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "vs_sh_4k_t100_p": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "vs_sh_4k_wilcoxon_p": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "vs_flat_diff_pp": pusht_stats["h75_Zoom4k_vs_FlatRH5"]["diff_pp"],
                    "vs_flat_t100_p": pusht_stats["h75_Zoom4k_vs_FlatRH5"]["episode_clustered_paired_t"]["p"],
                    "vs_zoom_2k_diff_pp": pusht_stats["h75_Zoom4k_vs_Zoom2k"]["diff_pp"],
                    "vs_zoom_2k_t100_p": pusht_stats["h75_Zoom4k_vs_Zoom2k"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom (h=75, orig split, RH=5, 2k, veto OFF)",
                    "arm": "ShortHops_Reimpl_k8_2k_OrigSplit_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 2k)",
                    "sr_mean_pct": float(tr_sh_k8["results"]["h75"]["success_rate_pct"]),
                    "sr_se_pct": 0.0,
                    "pooled_str": f"{int(tr_sh_k8['results']['h75']['n_success'])}/100",
                    "k1_ref_mean_pct": 76.0,
                    "wp_trig_rate": float(tr_sh_k8["results"]["h75"]["waypoint_trigger_rate"]),
                    "wp_used_rate": float(tr_sh_k8["results"]["h75"]["wp_used_rate"]),
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": float(tr_sh_k8["results"]["h75"]["total_wall_s"]),
                    "total_wall_s": float(tr_sh_k8["wall_s"]),
                    "zoom_vs_arm_diff_pp": tworoom_stats["h75_ZoomUnified3seed_vs_ShortHopsReimplK8_2k_RH5"]["diff_pp"],
                    "zoom_vs_arm_p": tworoom_stats["h75_ZoomUnified3seed_vs_ShortHopsReimplK8_2k_RH5"]["episode_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom (h=75, orig split, RH=5, 4k, veto OFF)",
                    "arm": "ShortHops_Reimpl_k8_4k_OrigSplit_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 4k)",
                    "sr_mean_pct": float(tr_sh_k8_4k_raw["results"]["h75"]["success_rate_pct"]),
                    "sr_se_pct": 0.0,
                    "pooled_str": f"{int(tr_sh_k8_4k_raw['results']['h75']['n_success'])}/100",
                    "k8_2k_ref_mean_pct": float(tr_sh_k8["results"]["h75"]["success_rate_pct"]),
                    "delta_4k_minus_2k_pp": tworoom_stats["h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "wp_trig_rate": float(tr_sh_k8_4k_raw["results"]["h75"]["waypoint_trigger_rate"]),
                    "wp_used_rate": float(tr_sh_k8_4k_raw["results"]["h75"]["wp_used_rate"]),
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": float(tr_sh_k8_4k_raw["results"]["h75"]["total_wall_s"]),
                    "total_wall_s": float(tr_sh_k8_4k_raw["wall_s"]),
                    "zoom_4k_vs_arm_diff_pp": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_4k_vs_arm_t100_p": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_arm_wilcoxon_p": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_2k_vs_arm_diff_pp": tworoom_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_2k_vs_arm_t100_p": tworoom_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom Dev (h=75, orig split s42, RH=5, 4k, 3-seed, veto OFF)",
                    "arm": "ShortHops_Reimpl_k8_4k_3seed_OrigSplit_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 4k, 3-seed)",
                    "sr_mean_pct": tr_sh_k8_4k_3s["mean_success_pct"],
                    "sr_se_pct": tr_sh_k8_4k_3s["se_success_pct"],
                    "ci95_episode_bootstrap_10k_pct": tr_sh_k8_4k_3s["ci95_episode_bootstrap_10k_pct"],
                    "pooled_str": tr_sh_k8_4k_3s["pooled_str"],
                    "mean_cem_solves_per_ep": tr_sh_k8_4k_3s["mean_cem_solves_per_ep"],
                    "wp_trig_rate": tr_sh_k8_4k_3s["horizons"]["h75"]["mean_waypoint_trigger_rate"],
                    "wp_used_rate": tr_sh_k8_4k_3s["mean_wp_used_rate"],
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": tr_sh_k8_4k_3s["mean_eval_wall_s"],
                    "total_wall_s": tr_sh_k8_4k_3s["sum_job_wall_s"],
                    "zoom_4k_vs_arm_diff_pp": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_4k_vs_arm_boot95_pp": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["ci95_episode_bootstrap_10k_pp"],
                    "zoom_4k_vs_arm_t100_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_4k_vs_arm_wilcoxon_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_wilcoxon"]["p"],
                    "zoom_4k_vs_arm_sign_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["p"],
                    "zoom_4k_vs_arm_s3_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["seed3_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom (h=75, orig split, RH=5, 4k, 3-seed)",
                    "arm": "ZoomJEPA_v2_4k_3seed",
                    "display_label": "Zoom-JEPA v2 (4k, 3-seed)",
                    "sr_mean_pct": tr_zm_4k["mean_success_pct"],
                    "sr_se_pct": tr_zm_4k["se_success_pct"],
                    "pooled_str": tr_zm_4k["pooled_str"],
                    "h_max_mean": tr_zm_4k["mean_h_max_self_cal"],
                    "wp_trig_rate": tr_zm_4k["horizons"]["h75"]["mean_waypoint_trigger_rate"],
                    "wp_used_rate": tr_zm_4k["horizons"]["h75"]["mean_wp_used_rate"],
                    "eval_wall_s": tr_zm_4k["mean_eval_wall_s"],
                    "total_wall_s": tr_zm_4k["sum_job_wall_s"],
                    "vs_sh_4k_diff_pp": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "vs_sh_4k_t100_p": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "vs_sh_4k_wilcoxon_p": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "vs_flat_diff_pp": tworoom_stats["h75_Zoom4k_vs_FlatRH5"]["diff_pp"],
                    "vs_flat_t100_p": tworoom_stats["h75_Zoom4k_vs_FlatRH5"]["episode_clustered_paired_t"]["p"],
                    "vs_zoom_2k_diff_pp": tworoom_stats["h75_Zoom4k_vs_Zoom2k"]["diff_pp"],
                    "vs_zoom_2k_t100_p": tworoom_stats["h75_Zoom4k_vs_Zoom2k"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom FRESH Held-Out (h=75, n=100, split_seed=1337, 2k, 0 retrain)",
                    "arm": "TwoRoom_Fresh_2k_Summary",
                    "display_label": "Flat=31.0% | SH(re-impl., k=8, 2k)=69.0% | Zoom v2(2k)=83.33+/-1.20%",
                    "flat_sr_pct": 31.0,
                    "shorthops_k8_sr_pct": 69.0,
                    "zoom_3seed_mean_pct": round(tr_fresh_zm_m, 2),
                    "zoom_3seed_se_pct": round(tr_fresh_zm_se, 2),
                    "zoom_pooled_str": f"{tr_fresh_zm_pooled}/300",
                    "total_wall_s": tr_fresh_wall_s,
                    "zoom_vs_sh_k8_diff_pp": tworoom_fresh_heldout["statistical_tests"]["ZoomUnified3seed_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "zoom_vs_sh_k8_t100_p": tworoom_fresh_heldout["statistical_tests"]["ZoomUnified3seed_vs_ShortHopsReimplK8_2k"]["episode_clustered_paired_t"]["p"],
                    "zoom_vs_sh_k8_wilcoxon_p": tworoom_fresh_heldout["statistical_tests"]["ZoomUnified3seed_vs_ShortHopsReimplK8_2k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_vs_flat_diff_pp": tworoom_fresh_heldout["statistical_tests"]["ZoomUnified3seed_vs_Flat"]["diff_pp"],
                    "zoom_vs_flat_t100_p": tworoom_fresh_heldout["statistical_tests"]["ZoomUnified3seed_vs_Flat"]["episode_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom FRESH Held-Out (h=75, n=100, split_seed=1337, 4k, veto OFF)",
                    "arm": "ShortHops_Reimpl_k8_4k_FreshSplit_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 4k)",
                    "sr_mean_pct": float(tr_sh_k8_4k_fresh_raw["results"]["h75"]["success_rate_pct"]),
                    "sr_se_pct": 0.0,
                    "pooled_str": f"{int(tr_sh_k8_4k_fresh_raw['results']['h75']['n_success'])}/100",
                    "k8_2k_ref_mean_pct": 69.0,
                    "delta_4k_minus_2k_pp": tworoom_fresh_heldout["statistical_tests"]["ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "wp_trig_rate": float(tr_sh_k8_4k_fresh_raw["results"]["h75"]["waypoint_trigger_rate"]),
                    "wp_used_rate": float(tr_sh_k8_4k_fresh_raw["results"]["h75"]["wp_used_rate"]),
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": float(tr_sh_k8_4k_fresh_raw["results"]["h75"]["total_wall_s"]),
                    "total_wall_s": float(tr_sh_k8_4k_fresh_raw["wall_s"]),
                    "zoom_4k_vs_arm_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_4k_vs_arm_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_arm_wilcoxon_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_2k_vs_arm_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom2k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_2k_vs_arm_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom2k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom Held-Out PRIMARY (h=75, n=100, split_seed=1337, 4k, 3-seed, veto OFF)",
                    "arm": "ShortHops_Reimpl_k8_4k_3seed_FreshSplit_RH5",
                    "display_label": "ShortHops (re-impl., k=8, 4k, 3-seed)",
                    "sr_mean_pct": tr_sh_k8_4k_fresh_3s["mean_success_pct"],
                    "sr_se_pct": tr_sh_k8_4k_fresh_3s["se_success_pct"],
                    "ci95_episode_bootstrap_10k_pct": tr_sh_k8_4k_fresh_3s["ci95_episode_bootstrap_10k_pct"],
                    "pooled_str": tr_sh_k8_4k_fresh_3s["pooled_str"],
                    "mean_cem_solves_per_ep": tr_sh_k8_4k_fresh_3s["mean_cem_solves_per_ep"],
                    "wp_trig_rate": tr_sh_k8_4k_fresh_3s["horizons"]["h75"]["mean_waypoint_trigger_rate"],
                    "wp_used_rate": tr_sh_k8_4k_fresh_3s["mean_wp_used_rate"],
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": tr_sh_k8_4k_fresh_3s["mean_eval_wall_s"],
                    "total_wall_s": tr_sh_k8_4k_fresh_3s["sum_job_wall_s"],
                    "zoom_4k_vs_arm_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_4k_vs_arm_boot95_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["ci95_episode_bootstrap_10k_pp"],
                    "zoom_4k_vs_arm_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_4k_vs_arm_wilcoxon_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_wilcoxon"]["p"],
                    "zoom_4k_vs_arm_sign_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["p"],
                    "zoom_4k_vs_arm_s3_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["seed3_paired_t"]["p"],
                },
                {
                    "benchmark": "TwoRoom FRESH Held-Out (h=75, n=100, split_seed=1337, 4k, 3-seed, 0 retrain)",
                    "arm": "ZoomJEPA_v2_4k_3seed_FreshZeroRetrain",
                    "display_label": "Zoom-JEPA v2 (4k, 3-seed, 0 retrain)",
                    "sr_mean_pct": tr_zm_4k_fresh["mean_success_pct"],
                    "sr_se_pct": tr_zm_4k_fresh["se_success_pct"],
                    "pooled_str": tr_zm_4k_fresh["pooled_str"],
                    "h_max_mean": tr_zm_4k_fresh["mean_h_max_self_cal"],
                    "wp_trig_rate": tr_zm_4k_fresh["horizons"]["h75"]["mean_waypoint_trigger_rate"],
                    "wp_used_rate": tr_zm_4k_fresh["horizons"]["h75"]["mean_wp_used_rate"],
                    "eval_wall_s": tr_zm_4k_fresh["mean_eval_wall_s"],
                    "total_wall_s": tr_zm_4k_fresh["sum_job_wall_s"],
                    "vs_sh_4k_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "vs_sh_4k_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "vs_sh_4k_wilcoxon_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "vs_flat_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Flat"]["diff_pp"],
                    "vs_flat_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Flat"]["episode_clustered_paired_t"]["p"],
                    "vs_zoom_2k_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Zoom2k"]["diff_pp"],
                    "vs_zoom_2k_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Zoom2k"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "OGBench-Cube Adapt (hop=5,m=2,k=8, H=4, 800s, lr=0.05, exact veto)",
                    "arm": "ShortHops_Adapt_h5m2_k8_H4_ExactVeto",
                    "display_label": "ShortHops-Adapt (hop=5, m=2, k=8, H=4, exact veto)",
                    "sr_mean_pct": cb_sh_h5m2_k8["mean_success_pct"],
                    "sr_se_pct": cb_sh_h5m2_k8["se_success_pct"],
                    "pooled_str": cb_sh_h5m2_k8["pooled_str"],
                    "wp_trig_rate": cb_sh_h5m2_k8["waypoint_trigger_rate_mean"],
                    "wp_used_rate": cb_sh_h5m2_k8["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": cb_sh_h5m2_k8["mean_veto_rate_of_opportunities"],
                    "eval_wall_s": cb_sh_h5m2_k8["mean_eval_wall_s"],
                    "total_wall_s": cb_sh_h5m2_k8["sum_total_wall_s"],
                    "zoom_rh2_vs_arm_diff_pp": cube_stats["ZoomRH2_vs_ShortHopsAdaptH5M2K8"]["diff_pp"],
                    "zoom_rh2_vs_arm_t50_p": cube_stats["ZoomRH2_vs_ShortHopsAdaptH5M2K8"]["task_clustered_paired_t"]["p"],
                    "zoom_rh1_vs_arm_diff_pp": cube_stats["ZoomRH1_vs_ShortHopsAdaptH5M2K8"]["diff_pp"],
                    "zoom_rh1_vs_arm_t50_p": cube_stats["ZoomRH1_vs_ShortHopsAdaptH5M2K8"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "OGBench-Cube Adapt k=8 No-Veto (hop=2,m=1, H=2, 400s, lr=0.1)",
                    "arm": "ShortHops_Adapt_k8_NoVeto",
                    "sr_mean_pct": cb_sh_ad_k8_nv["mean_success_pct"],
                    "sr_se_pct": cb_sh_ad_k8_nv["se_success_pct"],
                    "pooled_str": cb_sh_ad_k8_nv["pooled_str"],
                    "k1_ref_mean_pct": cb_sh_nv_dp["mean_success_pct"],
                    "wp_trig_rate": cb_sh_ad_k8_nv["waypoint_trigger_rate_mean"],
                    "wp_used_rate": cb_sh_ad_k8_nv["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": cb_sh_ad_k8_nv["mean_eval_wall_s"],
                    "total_wall_s": cb_sh_ad_k8_nv["sum_total_wall_s"],
                    "zoom_rh2_vs_arm_diff_pp": cube_stats["ZoomRH2_vs_ShortHopsAdaptK8NoVeto"]["diff_pp"],
                    "zoom_rh2_vs_arm_t50_p": cube_stats["ZoomRH2_vs_ShortHopsAdaptK8NoVeto"]["task_clustered_paired_t"]["p"],
                    "zoom_rh1_vs_arm_diff_pp": cube_stats["ZoomRH1_vs_ShortHopsAdaptK8NoVeto"]["diff_pp"],
                    "zoom_rh1_vs_arm_t50_p": cube_stats["ZoomRH1_vs_ShortHopsAdaptK8NoVeto"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "OGBench-Cube Adapt k=8 True-Veto (hop=2,m=1, H=2, 400s, lr=0.1)",
                    "arm": "ShortHops_Adapt_k8_TrueVeto",
                    "sr_mean_pct": cb_sh_ad_k8_tv["mean_success_pct"],
                    "sr_se_pct": cb_sh_ad_k8_tv["se_success_pct"],
                    "pooled_str": cb_sh_ad_k8_tv["pooled_str"],
                    "k1_ref_mean_pct": cb_sh_tv["mean_success_pct"],
                    "wp_trig_rate": cb_sh_ad_k8_tv["waypoint_trigger_rate_mean"],
                    "wp_used_rate": cb_sh_ad_k8_tv["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": cb_sh_ad_k8_tv["mean_veto_rate_of_opportunities"],
                    "eval_wall_s": cb_sh_ad_k8_tv["mean_eval_wall_s"],
                    "total_wall_s": cb_sh_ad_k8_tv["sum_total_wall_s"],
                    "zoom_rh2_vs_arm_diff_pp": cube_stats["ZoomRH2_vs_ShortHopsAdaptK8TrueVeto"]["diff_pp"],
                    "zoom_rh2_vs_arm_t50_p": cube_stats["ZoomRH2_vs_ShortHopsAdaptK8TrueVeto"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "OGBench-Cube Adapt k=8 No-Veto (hop=2,m=1, H=2, RH=1, 400s, lr=0.1)",
                    "arm": "ShortHops_Adapt_k8_NoVeto_RH1",
                    "sr_mean_pct": cb_sh_ad_k8_nv_rh1["mean_success_pct"],
                    "sr_se_pct": cb_sh_ad_k8_nv_rh1["se_success_pct"],
                    "pooled_str": cb_sh_ad_k8_nv_rh1["pooled_str"],
                    "mean_steps_seed_avg": cb_sh_ad_k8_nv_rh1["mean_steps_to_success_seed_avg"],
                    "wp_trig_rate": cb_sh_ad_k8_nv_rh1["waypoint_trigger_rate_mean"],
                    "wp_used_rate": cb_sh_ad_k8_nv_rh1["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": cb_sh_ad_k8_nv_rh1["mean_eval_wall_s"],
                    "total_wall_s": cb_sh_ad_k8_nv_rh1["sum_total_wall_s"],
                    "zoom_rh1_vs_arm_diff_pp": cube_stats["ZoomRH1_vs_ShortHopsAdaptK8NoVetoRH1"]["diff_pp"],
                    "zoom_rh1_vs_arm_t50_p": cube_stats["ZoomRH1_vs_ShortHopsAdaptK8NoVetoRH1"]["task_clustered_paired_t"]["p"],
                    "zoom_rh1_vs_arm_wilcoxon_p": cube_stats["ZoomRH1_vs_ShortHopsAdaptK8NoVetoRH1"]["task_clustered_wilcoxon"]["p"],
                    "zoom_rh1_vs_arm_mcnemar_p": cube_stats["ZoomRH1_vs_ShortHopsAdaptK8NoVetoRH1"]["paired_trial_counts_n150"]["mcnemar_exact_p"],
                    "speedup_zoom_over_arm": round(cb_sh_ad_k8_nv_rh1["mean_eval_wall_s"] / cb_rh1["mean_eval_wall_s"], 2),
                },
                {
                    "benchmark": "Visual AntMaze Adapt k=8 1-Pass No-Veto Matched (hop=4=H, unbounded, bs=10, 500k cap=24.7%)",
                    "arm": "ShortHops_Adapt_k8_h4m2_1PassNoVeto",
                    "sr_mean_pct": am_sh_k8_h4_nv["mean_success_pct"],
                    "sr_se_pct": am_sh_k8_h4_nv["se_success_pct"],
                    "pooled_str": am_sh_k8_h4_nv["pooled_str"],
                    "mean_steps_seed_avg": am_sh_k8_h4_nv["mean_steps_to_success_seed_avg"],
                    "wp_trig_rate": am_sh_k8_h4_nv["waypoint_trigger_rate_mean"],
                    "wp_used_rate": am_sh_k8_h4_nv["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": am_sh_k8_h4_nv["mean_eval_wall_s"],
                    "total_wall_s": am_sh_k8_h4_nv["sum_total_wall_s"],
                    "zoom_v2_vs_arm_diff_pp": antmaze_stats["ZoomV2_vs_ShortHopsAdaptK8H4M2NoVeto"]["diff_pp"],
                    "zoom_v2_vs_arm_t50_p": antmaze_stats["ZoomV2_vs_ShortHopsAdaptK8H4M2NoVeto"]["task_clustered_paired_t"]["p"],
                    "zoom_v3_vs_arm_diff_pp": antmaze_stats["ZoomV3_vs_ShortHopsAdaptK8H4M2NoVeto"]["diff_pp"],
                    "zoom_v3_vs_arm_t50_p": antmaze_stats["ZoomV3_vs_ShortHopsAdaptK8H4M2NoVeto"]["task_clustered_paired_t"]["p"],
                    "delta_over_unmatched_hop5_pp": antmaze_stats["ShortHopsAdaptK8H4M2NoVeto_vs_ShortHopsAdaptK8H5M2NoVeto"]["diff_pp"],
                    "delta_over_unmatched_hop5_t50_p": antmaze_stats["ShortHopsAdaptK8H4M2NoVeto_vs_ShortHopsAdaptK8H5M2NoVeto"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "Visual AntMaze Adapt k=8 1-Pass No-Veto (unmatched hop=5>H, bs=10)",
                    "arm": "ShortHops_Adapt_k8_h5m2_1PassNoVeto",
                    "sr_mean_pct": am_sh_k8_nv["mean_success_pct"],
                    "sr_se_pct": am_sh_k8_nv["se_success_pct"],
                    "pooled_str": am_sh_k8_nv["pooled_str"],
                    "k1_hop4_ref_mean_pct": am_sh_nv_dp["mean_success_pct"],
                    "wp_trig_rate": am_sh_k8_nv["waypoint_trigger_rate_mean"],
                    "wp_used_rate": am_sh_k8_nv["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": 0.0,
                    "eval_wall_s": am_sh_k8_nv["mean_eval_wall_s"],
                    "total_wall_s": am_sh_k8_nv["sum_total_wall_s"],
                    "zoom_v2_vs_arm_diff_pp": antmaze_stats["ZoomV2_vs_ShortHopsAdaptK8H5M2NoVeto"]["diff_pp"],
                    "zoom_v2_vs_arm_t50_p": antmaze_stats["ZoomV2_vs_ShortHopsAdaptK8H5M2NoVeto"]["task_clustered_paired_t"]["p"],
                    "zoom_v3_vs_arm_diff_pp": antmaze_stats["ZoomV3_vs_ShortHopsAdaptK8H5M2NoVeto"]["diff_pp"],
                    "zoom_v3_vs_arm_t50_p": antmaze_stats["ZoomV3_vs_ShortHopsAdaptK8H5M2NoVeto"]["task_clustered_paired_t"]["p"],
                },
                {
                    "benchmark": "FourRoom Adapt k=8 True-Veto (hop=5,m=2, bs=10)",
                    "arm": "ShortHops_Adapt_k8_h5m2_TrueVeto",
                    "sr_mean_pct": fr_sh_k8_tv["mean_success_pct"],
                    "sr_se_pct": fr_sh_k8_tv["se_success_pct"],
                    "pooled_str": fr_sh_k8_tv["pooled_str"],
                    "mean_steps_pooled_weighted": fr_sh_k8_tv["mean_steps_to_success_pooled_weighted"],
                    "k1_hop4_ref_mean_pct": fr_sh_tv["mean_success_pct"],
                    "wp_trig_rate": fr_sh_k8_tv["waypoint_trigger_rate_mean"],
                    "wp_used_rate": fr_sh_k8_tv["wp_used_rate_mean"],
                    "veto_rate_opp_or_plans": fr_sh_k8_tv["mean_veto_rate_of_opportunities"],
                    "eval_wall_s": fr_sh_k8_tv["mean_eval_wall_s"],
                    "total_wall_s": fr_sh_k8_tv["sum_total_wall_s"],
                    "zoom_qm_vs_arm_diff_pp": fourroom_stats["ZoomQMCost_vs_ShortHopsAdaptK8H5M2TrueVeto"]["diff_pp"],
                },
            ],
        },
        "parity_4k_pusht_tworoom_table": {
            "description": (
                "Matched 3-seed vs. 3-seed 4,000-episode parity comparison (alongside 2k references) on Push-T (orig split), "
                "TwoRoom Held-Out (split_seed=1337, PRIMARY TwoRoom benchmark, zero retraining), and TwoRoom Dev (orig split_seed=42, diagnostic) "
                "at h=75, n=100, RH=5, with deterministic 10,000-resample episode-level bootstrap 95% CIs (rng=2026)."
            ),
            "rows": [
                {
                    "split": "Push-T (orig, h=75, n=100)",
                    "role": "primary_pusht",
                    "flat_pct": 16.0,
                    "sh_reimpl_k8_2k_pct": float(pt_sh_k8["results"]["h75"]["success_rate_pct"]),
                    "sh_reimpl_k8_4k_pct": float(pt_sh_k8_4k_raw["results"]["h75"]["success_rate_pct"]),
                    "sh_reimpl_k8_4k_3seed_mean_pct": pt_sh_k8_4k_3s["mean_success_pct"],
                    "sh_reimpl_k8_4k_3seed_se_pct": pt_sh_k8_4k_3s["se_success_pct"],
                    "sh_reimpl_k8_4k_3seed_pooled_str": pt_sh_k8_4k_3s["pooled_str"],
                    "sh_reimpl_k8_4k_3seed_per_seed_pct": pt_sh_k8_4k_3s["horizons"]["h75"]["per_seed_success_pct"],
                    "sh_reimpl_k8_4k_3seed_solves_per_ep": pt_sh_k8_4k_3s["mean_cem_solves_per_ep"],
                    "sh_reimpl_k8_4k_3seed_wp_used_rate": pt_sh_k8_4k_3s["mean_wp_used_rate"],
                    "sh_reimpl_k8_4k_3seed_eval_wall_s": pt_sh_k8_4k_3s["mean_eval_wall_s"],
                    "zoom_v2_2k_mean_pct": pt_uni["horizons"]["h75"]["mean_success_pct"],
                    "zoom_v2_2k_se_pct": pt_uni["horizons"]["h75"]["se_success_pct"],
                    "zoom_v2_4k_mean_pct": pt_zm_4k["mean_success_pct"],
                    "zoom_v2_4k_se_pct": pt_zm_4k["se_success_pct"],
                    "zoom_v2_4k_pooled_str": pt_zm_4k["pooled_str"],
                    "sh_4k_eval_wall_s": pt_sh_k8_4k_3s["mean_eval_wall_s"],
                    "zoom_4k_eval_wall_s": pt_zm_4k["mean_eval_wall_s"],
                    "zoom_4k_vs_sh_4k_3seed_diff_pp": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_4k_vs_sh_4k_3seed_boot95_pp": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["ci95_episode_bootstrap_10k_pp"],
                    "zoom_4k_vs_sh_4k_3seed_t100_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_wilcoxon_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_wilcoxon"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_sign_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_s3_p": pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["seed3_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_pos_neg_eps": [
                        pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["pos_tasks"],
                        pusht_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["neg_tasks"],
                    ],
                    "zoom_4k_vs_sh_4k_diff_pp": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_4k_vs_sh_4k_t100_p": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_wilcoxon_p": pusht_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_2k_vs_sh_4k_3seed_diff_pp": pusht_stats["h75_Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_2k_vs_sh_4k_3seed_t100_p": pusht_stats["h75_Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_2k_vs_sh_4k_diff_pp": pusht_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_2k_vs_sh_4k_t100_p": pusht_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_flat_diff_pp": pusht_stats["h75_Zoom4k_vs_FlatRH5"]["diff_pp"],
                    "zoom_4k_vs_flat_t100_p": pusht_stats["h75_Zoom4k_vs_FlatRH5"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_zoom_2k_diff_pp": pusht_stats["h75_Zoom4k_vs_Zoom2k"]["diff_pp"],
                    "zoom_4k_vs_zoom_2k_t100_p": pusht_stats["h75_Zoom4k_vs_Zoom2k"]["task_clustered_paired_t"]["p"],
                    "sh_4k_vs_sh_2k_diff_pp": pusht_stats["h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "sh_4k_vs_sh_2k_mcnemar_p": pusht_stats["h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["mcnemar_exact_p"],
                },
                {
                    "split": "TwoRoom Held-Out (s1337, h=75, n=100, 0 retrain)",
                    "role": "primary_tworoom",
                    "flat_pct": 31.0,
                    "sh_reimpl_k8_2k_pct": 69.0,
                    "sh_reimpl_k8_4k_pct": float(tr_sh_k8_4k_fresh_raw["results"]["h75"]["success_rate_pct"]),
                    "sh_reimpl_k8_4k_3seed_mean_pct": tr_sh_k8_4k_fresh_3s["mean_success_pct"],
                    "sh_reimpl_k8_4k_3seed_se_pct": tr_sh_k8_4k_fresh_3s["se_success_pct"],
                    "sh_reimpl_k8_4k_3seed_pooled_str": tr_sh_k8_4k_fresh_3s["pooled_str"],
                    "sh_reimpl_k8_4k_3seed_per_seed_pct": tr_sh_k8_4k_fresh_3s["horizons"]["h75"]["per_seed_success_pct"],
                    "sh_reimpl_k8_4k_3seed_solves_per_ep": tr_sh_k8_4k_fresh_3s["mean_cem_solves_per_ep"],
                    "sh_reimpl_k8_4k_3seed_wp_used_rate": tr_sh_k8_4k_fresh_3s["mean_wp_used_rate"],
                    "sh_reimpl_k8_4k_3seed_eval_wall_s": tr_sh_k8_4k_fresh_3s["mean_eval_wall_s"],
                    "zoom_v2_2k_mean_pct": round(tr_fresh_zm_m, 2),
                    "zoom_v2_2k_se_pct": round(tr_fresh_zm_se, 2),
                    "zoom_v2_4k_mean_pct": tr_zm_4k_fresh["mean_success_pct"],
                    "zoom_v2_4k_se_pct": tr_zm_4k_fresh["se_success_pct"],
                    "zoom_v2_4k_pooled_str": tr_zm_4k_fresh["pooled_str"],
                    "sh_4k_eval_wall_s": tr_sh_k8_4k_fresh_3s["mean_eval_wall_s"],
                    "zoom_4k_eval_wall_s": tr_zm_4k_fresh["mean_eval_wall_s"],
                    "zoom_4k_vs_sh_4k_3seed_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_4k_vs_sh_4k_3seed_boot95_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["ci95_episode_bootstrap_10k_pp"],
                    "zoom_4k_vs_sh_4k_3seed_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_wilcoxon_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_wilcoxon"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_sign_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_s3_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["seed3_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_pos_neg_eps": [
                        tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["pos_tasks"],
                        tworoom_fresh_heldout["statistical_tests"]["Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["neg_tasks"],
                    ],
                    "zoom_4k_vs_sh_4k_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_4k_vs_sh_4k_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_wilcoxon_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_2k_vs_sh_4k_3seed_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_2k_vs_sh_4k_3seed_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_2k_vs_sh_4k_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom2k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_2k_vs_sh_4k_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom2k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_flat_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Flat"]["diff_pp"],
                    "zoom_4k_vs_flat_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Flat"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_zoom_2k_diff_pp": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Zoom2k"]["diff_pp"],
                    "zoom_4k_vs_zoom_2k_t100_p": tworoom_fresh_heldout["statistical_tests"]["Zoom4k_vs_Zoom2k"]["task_clustered_paired_t"]["p"],
                    "sh_4k_vs_sh_2k_diff_pp": tworoom_fresh_heldout["statistical_tests"]["ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "sh_4k_vs_sh_2k_mcnemar_p": tworoom_fresh_heldout["statistical_tests"]["ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["mcnemar_exact_p"],
                },
                {
                    "split": "TwoRoom Dev (orig s42, h=75, n=100)",
                    "role": "diagnostic_tworoom_dev",
                    "flat_pct": 30.0,
                    "sh_reimpl_k8_2k_pct": float(tr_sh_k8["results"]["h75"]["success_rate_pct"]),
                    "sh_reimpl_k8_4k_pct": float(tr_sh_k8_4k_raw["results"]["h75"]["success_rate_pct"]),
                    "sh_reimpl_k8_4k_3seed_mean_pct": tr_sh_k8_4k_3s["mean_success_pct"],
                    "sh_reimpl_k8_4k_3seed_se_pct": tr_sh_k8_4k_3s["se_success_pct"],
                    "sh_reimpl_k8_4k_3seed_pooled_str": tr_sh_k8_4k_3s["pooled_str"],
                    "sh_reimpl_k8_4k_3seed_per_seed_pct": tr_sh_k8_4k_3s["horizons"]["h75"]["per_seed_success_pct"],
                    "sh_reimpl_k8_4k_3seed_solves_per_ep": tr_sh_k8_4k_3s["mean_cem_solves_per_ep"],
                    "sh_reimpl_k8_4k_3seed_wp_used_rate": tr_sh_k8_4k_3s["mean_wp_used_rate"],
                    "sh_reimpl_k8_4k_3seed_eval_wall_s": tr_sh_k8_4k_3s["mean_eval_wall_s"],
                    "zoom_v2_2k_mean_pct": tr_uni["horizons"]["h75"]["mean_success_pct"],
                    "zoom_v2_2k_se_pct": tr_uni["horizons"]["h75"]["se_success_pct"],
                    "zoom_v2_4k_mean_pct": tr_zm_4k["mean_success_pct"],
                    "zoom_v2_4k_se_pct": tr_zm_4k["se_success_pct"],
                    "zoom_v2_4k_pooled_str": tr_zm_4k["pooled_str"],
                    "sh_4k_eval_wall_s": tr_sh_k8_4k_3s["mean_eval_wall_s"],
                    "zoom_4k_eval_wall_s": tr_zm_4k["mean_eval_wall_s"],
                    "zoom_4k_vs_sh_4k_3seed_diff_pp": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_4k_vs_sh_4k_3seed_boot95_pp": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["ci95_episode_bootstrap_10k_pp"],
                    "zoom_4k_vs_sh_4k_3seed_t100_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_wilcoxon_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_wilcoxon"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_sign_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_s3_p": tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["seed3_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_3seed_pos_neg_eps": [
                        tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["pos_tasks"],
                        tworoom_stats["h75_Zoom4k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_exact_sign"]["neg_tasks"],
                    ],
                    "zoom_4k_vs_sh_4k_diff_pp": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_4k_vs_sh_4k_t100_p": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_sh_4k_wilcoxon_p": tworoom_stats["h75_Zoom4k_vs_ShortHopsReimplK8_4k"]["episode_clustered_wilcoxon"]["p"],
                    "zoom_2k_vs_sh_4k_3seed_diff_pp": tworoom_stats["h75_Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["diff_pp"],
                    "zoom_2k_vs_sh_4k_3seed_t100_p": tworoom_stats["h75_Zoom2k_3seed_vs_ShortHopsReimplK8_4k_3seed"]["task_clustered_paired_t"]["p"],
                    "zoom_2k_vs_sh_4k_diff_pp": tworoom_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["diff_pp"],
                    "zoom_2k_vs_sh_4k_t100_p": tworoom_stats["h75_Zoom2k_vs_ShortHopsReimplK8_4k"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_flat_diff_pp": tworoom_stats["h75_Zoom4k_vs_FlatRH5"]["diff_pp"],
                    "zoom_4k_vs_flat_t100_p": tworoom_stats["h75_Zoom4k_vs_FlatRH5"]["episode_clustered_paired_t"]["p"],
                    "zoom_4k_vs_zoom_2k_diff_pp": tworoom_stats["h75_Zoom4k_vs_Zoom2k"]["diff_pp"],
                    "zoom_4k_vs_zoom_2k_t100_p": tworoom_stats["h75_Zoom4k_vs_Zoom2k"]["task_clustered_paired_t"]["p"],
                    "sh_4k_vs_sh_2k_diff_pp": tworoom_stats["h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["diff_pp"],
                    "sh_4k_vs_sh_2k_mcnemar_p": tworoom_stats["h75_ShortHopsReimplK8_4k_vs_ShortHopsReimplK8_2k"]["mcnemar_exact_p"],
                },
            ],
        },
        "episode_bootstrap_95ci": {
            "method": "10,000-resample episode/task-level percentile bootstrap (np.random.default_rng(2026), fresh per-call deterministic seed); averages each method's 3 seeds per episode/task before resampling N episodes/tasks with replacement.",
            "n_resamples": 10000,
            "rng_seed": 2026,
            "suites": {
                "pusht_4k": {
                    "n_episodes": 100,
                    "arms": {
                        "Flat_LeWM_CEM": bootstrap_arm_summary(pt_flat_h75_eps, "Flat LeWM + CEM (h=75)"),
                        "ShortHops_Reimpl_k8_4k_3seed": bootstrap_arm_summary(pt_sh_k8_4k_3s_eps, "ShortHops (re-impl., k=8, 4k, 3-seed)"),
                        "ZoomJEPA_v2_4k_3seed": bootstrap_arm_summary(pt_zm_4k_eps, "Zoom-JEPA v2 (4k, 3-seed)"),
                        "ShortHops_Reimpl_k8_2k_s42": bootstrap_arm_summary(pt_sh_k8_2k_eps, "ShortHops (re-impl., k=8, 2k, s42)"),
                        "ZoomJEPA_v2_2k_3seed": bootstrap_arm_summary(pt_uni_eps["h75"], "Zoom-JEPA v2 (2k, 3-seed)"),
                    },
                    "paired_gains": {
                        "Zoom4k_vs_SH4k_3seed": bootstrap_diff_summary(pt_zm_4k_eps, pt_sh_k8_4k_3s_eps, "Zoom-JEPA v2 (4k) - ShortHops (re-impl., k=8, 4k)"),
                        "Zoom4k_vs_Flat": bootstrap_diff_summary(pt_zm_4k_eps, pt_flat_h75_eps, "Zoom-JEPA v2 (4k) - Flat LeWM"),
                        "SH4k_3seed_vs_Flat": bootstrap_diff_summary(pt_sh_k8_4k_3s_eps, pt_flat_h75_eps, "ShortHops (re-impl., k=8, 4k) - Flat LeWM"),
                        "Zoom2k_vs_SH4k_3seed": bootstrap_diff_summary(pt_uni_eps["h75"], pt_sh_k8_4k_3s_eps, "Zoom-JEPA v2 (2k) - ShortHops (re-impl., k=8, 4k)"),
                        "Zoom4k_vs_Zoom2k": bootstrap_diff_summary(pt_zm_4k_eps, pt_uni_eps["h75"], "Zoom-JEPA v2 (4k) - Zoom-JEPA v2 (2k)"),
                        "Flow_vs_MSE_s42": bootstrap_diff_summary(
                            pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["episode_successes"],
                            pt_v1["results_100pct"]["ZoomJEPA_MSE_Ablation"]["h75"]["episode_successes"],
                            "Zoom-JEPA Flow - Deterministic MSE (s42)",
                        ),
                    },
                },
                "tworoom_heldout_s1337_4k": {
                    "role": "primary_tworoom",
                    "n_episodes": 100,
                    "arms": {
                        "Flat_LeWM_CEM": bootstrap_arm_summary(tr_fresh_flat_eps, "Flat LeWM + CEM (Held-Out s1337)"),
                        "ShortHops_Reimpl_k8_4k_3seed": bootstrap_arm_summary(tr_sh_k8_4k_fresh_3s_eps, "ShortHops (re-impl., k=8, 4k, 3-seed, Held-Out)"),
                        "ZoomJEPA_v2_4k_3seed_ZeroRetrain": bootstrap_arm_summary(tr_zm_4k_fresh_eps, "Zoom-JEPA v2 (4k, 3-seed, Held-Out, 0 retrain)"),
                        "ShortHops_Reimpl_k8_2k_s42": bootstrap_arm_summary(tr_fresh_sh_eps, "ShortHops (re-impl., k=8, 2k, Held-Out)"),
                        "ZoomJEPA_v2_2k_3seed_ZeroRetrain": bootstrap_arm_summary(tr_fresh_zoom_eps, "Zoom-JEPA v2 (2k, 3-seed, Held-Out, 0 retrain)"),
                    },
                    "paired_gains": {
                        "Zoom4k_vs_SH4k_3seed": bootstrap_diff_summary(tr_zm_4k_fresh_eps, tr_sh_k8_4k_fresh_3s_eps, "Zoom-JEPA v2 (4k) - ShortHops (re-impl., k=8, 4k) [Held-Out]"),
                        "Zoom4k_vs_Flat": bootstrap_diff_summary(tr_zm_4k_fresh_eps, tr_fresh_flat_eps, "Zoom-JEPA v2 (4k) - Flat LeWM [Held-Out]"),
                        "SH4k_3seed_vs_Flat": bootstrap_diff_summary(tr_sh_k8_4k_fresh_3s_eps, tr_fresh_flat_eps, "ShortHops (re-impl., k=8, 4k) - Flat LeWM [Held-Out]"),
                        "Zoom2k_vs_SH4k_3seed": bootstrap_diff_summary(tr_fresh_zoom_eps, tr_sh_k8_4k_fresh_3s_eps, "Zoom-JEPA v2 (2k) - ShortHops (re-impl., k=8, 4k) [Held-Out]"),
                        "Zoom4k_vs_Zoom2k": bootstrap_diff_summary(tr_zm_4k_fresh_eps, tr_fresh_zoom_eps, "Zoom-JEPA v2 (4k) - Zoom-JEPA v2 (2k) [Held-Out]"),
                    },
                },
                "tworoom_dev_s42_4k": {
                    "role": "diagnostic_tworoom_dev",
                    "n_episodes": 100,
                    "arms": {
                        "Flat_LeWM_CEM": bootstrap_arm_summary(tr_flat_h75_eps, "Flat LeWM + CEM (Dev s42)"),
                        "ShortHops_Reimpl_k8_4k_3seed": bootstrap_arm_summary(tr_sh_k8_4k_3s_eps, "ShortHops (re-impl., k=8, 4k, 3-seed, Dev)"),
                        "ZoomJEPA_v2_4k_3seed": bootstrap_arm_summary(tr_zm_4k_eps, "Zoom-JEPA v2 (4k, 3-seed, Dev)"),
                        "ShortHops_Reimpl_k8_2k_s42": bootstrap_arm_summary(tr_sh_k8_2k_eps, "ShortHops (re-impl., k=8, 2k, Dev)"),
                        "ZoomJEPA_v2_2k_3seed": bootstrap_arm_summary(tr_uni_eps["h75"], "Zoom-JEPA v2 (2k, 3-seed, Dev)"),
                    },
                    "paired_gains": {
                        "Zoom4k_vs_SH4k_3seed": bootstrap_diff_summary(tr_zm_4k_eps, tr_sh_k8_4k_3s_eps, "Zoom-JEPA v2 (4k) - ShortHops (re-impl., k=8, 4k) [Dev]"),
                        "Zoom4k_vs_Flat": bootstrap_diff_summary(tr_zm_4k_eps, tr_flat_h75_eps, "Zoom-JEPA v2 (4k) - Flat LeWM [Dev]"),
                        "SH4k_3seed_vs_Flat": bootstrap_diff_summary(tr_sh_k8_4k_3s_eps, tr_flat_h75_eps, "ShortHops (re-impl., k=8, 4k) - Flat LeWM [Dev]"),
                        "Zoom2k_vs_SH4k_3seed": bootstrap_diff_summary(tr_uni_eps["h75"], tr_sh_k8_4k_3s_eps, "Zoom-JEPA v2 (2k) - ShortHops (re-impl., k=8, 4k) [Dev]"),
                        "Zoom4k_vs_Zoom2k": bootstrap_diff_summary(tr_zm_4k_eps, tr_uni_eps["h75"], "Zoom-JEPA v2 (4k) - Zoom-JEPA v2 (2k) [Dev]"),
                        "Flow_vs_MSE_s42": bootstrap_diff_summary(
                            tr_v2_aud["results"]["ZoomJEPA_v2_Fresh"]["h75"]["episode_successes"],
                            tr_v2_aud["results"]["ZoomJEPA_v2_MSE"]["h75"]["episode_successes"],
                            "Zoom-JEPA Flow (Non-Persistent) - Deterministic MSE (s42)",
                        ),
                    },
                },
                "tworoom_pooled_dev_plus_heldout_4k": {
                    "n_episodes": 200,
                    "arms": {
                        "ShortHops_Reimpl_k8_4k_3seed": bootstrap_arm_summary(
                            {s: tr_sh_k8_4k_3s_eps[s] + tr_sh_k8_4k_fresh_3s_eps[s] for s in SEEDS_3},
                            "ShortHops (re-impl., k=8, 4k, 3-seed, Pooled Dev+Held-Out n=200)",
                        ),
                        "ZoomJEPA_v2_4k_3seed": bootstrap_arm_summary(
                            {s: tr_zm_4k_eps[s] + tr_zm_4k_fresh_eps[s] for s in SEEDS_3},
                            "Zoom-JEPA v2 (4k, 3-seed, Pooled Dev+Held-Out n=200)",
                        ),
                    },
                    "paired_gains": {
                        "Zoom4k_vs_SH4k_3seed": bootstrap_diff_summary(
                            {s: tr_zm_4k_eps[s] + tr_zm_4k_fresh_eps[s] for s in SEEDS_3},
                            {s: tr_sh_k8_4k_3s_eps[s] + tr_sh_k8_4k_fresh_3s_eps[s] for s in SEEDS_3},
                            "Zoom-JEPA v2 (4k) - ShortHops (re-impl., k=8, 4k) [Pooled n=200]",
                        ),
                    },
                },
                "antmaze": {
                    "n_episodes": 50,
                    "arms": {
                        "Flat_LeWM": bootstrap_arm_summary(ep_am_flat, "Flat LeWM (H=23)"),
                        "H_JEPA_L3_repro": bootstrap_arm_summary(ep_am_hj3, "H-JEPA-3 (repro)"),
                        "ShortHops_TrueExactVeto": bootstrap_arm_summary(ep_am_sh_tv, "ShortHops-Adapt (k=1, True Exact Veto)"),
                        "ShortHops_NoVeto_DoublePass": bootstrap_arm_summary(ep_am_sh_nv_dp, "ShortHops-Adapt (k=1, h4, No-Veto)"),
                        "ShortHops_Adapt_k8_h4m2_1PassNoVeto": bootstrap_arm_summary(ep_am_sh_k8_h4_nv, "ShortHops-Adapt (k=8, h4, No-Veto, 500k)"),
                        "ZoomJEPA_v2_NoStitch": bootstrap_arm_summary(ep_am_v2, "Zoom-JEPA v2 (0-Graph)"),
                        "ZoomJEPA_v3_Stitched": bootstrap_arm_summary(ep_am_v3, "Zoom-JEPA v3 (Offline-Stitched)"),
                        "ZoomJEPA_v2_MSE": bootstrap_arm_summary(ep_am_mse, "Zoom-JEPA v2 (MSE Ablation)"),
                    },
                    "paired_gains": {
                        "ZoomV2_vs_SH_Adapt_k8_h4_NV": bootstrap_diff_summary(ep_am_v2, ep_am_sh_k8_h4_nv, "Zoom-JEPA v2 - ShortHops-Adapt (k=8, h4, NV)"),
                        "ZoomV3_vs_SH_Adapt_k8_h4_NV": bootstrap_diff_summary(ep_am_v3, ep_am_sh_k8_h4_nv, "Zoom-JEPA v3 - ShortHops-Adapt (k=8, h4, NV)"),
                        "ZoomV2_vs_SH_NoVeto_DP": bootstrap_diff_summary(ep_am_v2, ep_am_sh_nv_dp, "Zoom-JEPA v2 - ShortHops-Adapt (k=1, NV)"),
                        "ZoomV2_vs_SH_TrueExactVeto": bootstrap_diff_summary(ep_am_v2, ep_am_sh_tv, "Zoom-JEPA v2 - ShortHops-Adapt (True Veto)"),
                        "ZoomV2_vs_HJEPA3_repro": bootstrap_diff_summary(ep_am_v2, ep_am_hj3, "Zoom-JEPA v2 - H-JEPA-3 (repro)"),
                        "ZoomV3_vs_HJEPA3_repro": bootstrap_diff_summary(ep_am_v3, ep_am_hj3, "Zoom-JEPA v3 - H-JEPA-3 (repro)"),
                        "ZoomV2_vs_Flat": bootstrap_diff_summary(ep_am_v2, ep_am_flat, "Zoom-JEPA v2 - Flat LeWM"),
                        "ZoomV2_vs_ZoomMSE": bootstrap_diff_summary(ep_am_v2, ep_am_mse, "Zoom-JEPA v2 (Flow) - Deterministic MSE"),
                    },
                },
                "cube": {
                    "n_episodes": 50,
                    "arms": {
                        "Flat_LeWM_RH2": bootstrap_arm_summary(ep_cb_flat, "Flat LeWM (H=4, RH=2)"),
                        "Flat_LeWM_RH1": bootstrap_arm_summary(ep_cb_flat_rh1, "Flat LeWM (H=4, RH=1)"),
                        "H_JEPA_L4_repro_RH2": bootstrap_arm_summary(ep_cb_hj4, "H-JEPA-4 (repro, RH=2)"),
                        "H_JEPA_L4_repro_RH1": bootstrap_arm_summary(ep_cb_hj4_rh1, "H-JEPA-4 (repro, RH=1)"),
                        "ShortHops_Adapt_h5m2_k8_H4_ExactVeto": bootstrap_arm_summary(ep_cb_sh_h5m2_k8, "ShortHops-Adapt (h5/m2, k=8, H=4, Exact Veto)"),
                        "ShortHops_TrueExactVeto_RH2": bootstrap_arm_summary(ep_cb_sh_tv, "ShortHops-Adapt (k=1, H=2, True Exact Veto)"),
                        "ShortHops_Adapt_k8_NoVeto_RH2": bootstrap_arm_summary(ep_cb_sh_ad_k8_nv, "ShortHops-Adapt (k=8, H=2, No-Veto, RH=2)"),
                        "ShortHops_Adapt_k8_NoVeto_RH1": bootstrap_arm_summary(ep_cb_sh_ad_k8_nv_rh1, "ShortHops-Adapt (k=8, H=2, No-Veto, RH=1)"),
                        "ZoomJEPA_v2_H2_RH2": bootstrap_arm_summary(ep_cb_rh2, "Zoom-JEPA v2 (Strict RH=2)"),
                        "ZoomJEPA_v2_Adaptive_RH1": bootstrap_arm_summary(ep_cb_rh1, "Zoom-JEPA v2 (Adaptive RH=1)"),
                        "ZoomJEPA_v2_H2_RH2_MSE": bootstrap_arm_summary(ep_cb_mse, "Zoom-JEPA v2 (RH=2, MSE Ablation)"),
                    },
                    "paired_gains": {
                        "ZoomRH2_vs_SH_Adapt_k8_NV_RH2": bootstrap_diff_summary(ep_cb_rh2, ep_cb_sh_ad_k8_nv, "Zoom-JEPA v2 (RH=2) - ShortHops-Adapt (k=8, NV, RH=2)"),
                        "ZoomRH1_vs_SH_Adapt_k8_NV_RH1": bootstrap_diff_summary(ep_cb_rh1, ep_cb_sh_ad_k8_nv_rh1, "Zoom-JEPA v2 (RH=1) - ShortHops-Adapt (k=8, NV, RH=1)"),
                        "ZoomRH2_vs_HJEPA4_repro_RH2": bootstrap_diff_summary(ep_cb_rh2, ep_cb_hj4, "Zoom-JEPA v2 (RH=2) - H-JEPA-4 (repro, RH=2)"),
                        "ZoomRH1_vs_HJEPA4_repro_RH2": bootstrap_diff_summary(ep_cb_rh1, ep_cb_hj4, "Zoom-JEPA v2 (RH=1) - H-JEPA-4 (repro, RH=2)"),
                        "ZoomRH1_vs_HJEPA4_repro_RH1": bootstrap_diff_summary(ep_cb_rh1, ep_cb_hj4_rh1, "Zoom-JEPA v2 (RH=1) - H-JEPA-4 (repro, RH=1)"),
                        "ZoomRH2_vs_Flat_RH2": bootstrap_diff_summary(ep_cb_rh2, ep_cb_flat, "Zoom-JEPA v2 (RH=2) - Flat LeWM (RH=2)"),
                        "ZoomRH1_vs_Flat_RH1": bootstrap_diff_summary(ep_cb_rh1, ep_cb_flat_rh1, "Zoom-JEPA v2 (RH=1) - Flat LeWM (RH=1)"),
                        "ZoomRH2_vs_ZoomMSE": bootstrap_diff_summary(ep_cb_rh2, ep_cb_mse, "Zoom-JEPA v2 (Flow, RH=2) - Deterministic MSE (RH=2)"),
                        "ZoomRH1_vs_ZoomRH2": bootstrap_diff_summary(ep_cb_rh1, ep_cb_rh2, "Zoom-JEPA v2 (RH=1) - Zoom-JEPA v2 (RH=2)"),
                    },
                },
                "fourroom": {
                    "n_episodes": 50,
                    "arms": {
                        "Flat_LeWM_L2Cost": bootstrap_arm_summary(ep_fr_flat, "Flat LeWM (L2Cost)"),
                        "Flat_LeWM_QMCost": bootstrap_arm_summary(ep_fr_flat_qm, "Flat LeWM (QM-Cost)"),
                        "H_JEPA_L3_repro": bootstrap_arm_summary(ep_fr_hj3, "H-JEPA-3 (repro)"),
                        "HWM_L3_repro": bootstrap_arm_summary(ep_fr_hwm3, "HWM-3 (repro)"),
                        "ShortHops_TrueExactVeto": bootstrap_arm_summary(ep_fr_sh_tv, "ShortHops-Adapt (k=1, True Exact Veto)"),
                        "ShortHops_Adapt_k8_h5m2_TrueVeto": bootstrap_arm_summary(ep_fr_sh_k8_tv, "ShortHops-Adapt (k=8, True Exact Veto, 304k)"),
                        "ZoomJEPA_v2_L2Cost": bootstrap_arm_summary(ep_fr_l2, "Zoom-JEPA v2 (L2Cost)"),
                        "ZoomJEPA_v2_QMCost": bootstrap_arm_summary(ep_fr_qm, "Zoom-JEPA v2 (QM-Cost)"),
                        "ZoomJEPA_v2_QMCost_MSE": bootstrap_arm_summary(ep_fr_mse, "Zoom-JEPA v2 (QM-Cost, MSE Ablation)"),
                    },
                    "paired_gains": {
                        "ZoomQM_vs_SH_Adapt_k8_TV": bootstrap_diff_summary(ep_fr_qm, ep_fr_sh_k8_tv, "Zoom-JEPA v2 (QM-Cost) - ShortHops-Adapt (k=8, TV)"),
                        "ZoomQM_vs_SH_TrueExactVeto": bootstrap_diff_summary(ep_fr_qm, ep_fr_sh_tv, "Zoom-JEPA v2 (QM-Cost) - ShortHops-Adapt (k=1, TV)"),
                        "ZoomQM_vs_HJEPA3_repro": bootstrap_diff_summary(ep_fr_qm, ep_fr_hj3, "Zoom-JEPA v2 (QM-Cost) - H-JEPA-3 (repro)"),
                        "ZoomQM_vs_HWM3_repro": bootstrap_diff_summary(ep_fr_qm, ep_fr_hwm3, "Zoom-JEPA v2 (QM-Cost) - HWM-3 (repro)"),
                        "ZoomQM_vs_Flat_L2": bootstrap_diff_summary(ep_fr_qm, ep_fr_flat, "Zoom-JEPA v2 (QM-Cost) - Flat LeWM (L2Cost)"),
                        "FlatQM_vs_Flat_L2": bootstrap_diff_summary(ep_fr_flat_qm, ep_fr_flat, "Flat LeWM (QM-Cost) - Flat LeWM (L2Cost)"),
                        "ZoomQM_vs_ZoomMSE": bootstrap_diff_summary(ep_fr_qm, ep_fr_mse, "Zoom-JEPA v2 (Flow, QM-Cost) - Deterministic MSE"),
                    },
                },
            },
        },
        "fourroom_exact_3seed_step_diffs": {
            "H_JEPA_L3_3seed_mean_steps_exact": fr_hj3["mean_steps_to_success_seed_avg_exact"],
            "H_JEPA_L3_3seed_mean_steps_1dp": fr_hj3["mean_steps_to_success_seed_avg_1dp"],
            "HWM_L3_3seed_mean_steps_exact": fr_hwm3["mean_steps_to_success_seed_avg_exact"],
            "HWM_L3_3seed_mean_steps_1dp": fr_hwm3["mean_steps_to_success_seed_avg_1dp"],
            "ZoomJEPA_QMCost_3seed_mean_steps_exact": fr_qm["mean_steps_to_success_seed_avg_exact"],
            "ZoomJEPA_QMCost_3seed_mean_steps_1dp": fr_qm["mean_steps_to_success_seed_avg_1dp"],
            "ShortHops_Adapt_k8_3seed_mean_steps_exact": fr_sh_k8_tv["mean_steps_to_success_seed_avg_exact"],
            "ShortHops_Adapt_k8_3seed_mean_steps_1dp": fr_sh_k8_tv["mean_steps_to_success_seed_avg_1dp"],
            "ZoomQM_minus_HJEPA3_exact": round(fr_qm["mean_steps_to_success_seed_avg_exact"] - fr_hj3["mean_steps_to_success_seed_avg_exact"], 4),
            "ZoomQM_minus_HJEPA3_1dp": round(fr_qm["mean_steps_to_success_seed_avg_exact"] - fr_hj3["mean_steps_to_success_seed_avg_exact"], 1),
            "ZoomQM_minus_HWM3_repro_exact": round(fr_qm["mean_steps_to_success_seed_avg_exact"] - fr_hwm3["mean_steps_to_success_seed_avg_exact"], 4),
            "ZoomQM_minus_HWM3_repro_1dp": round(fr_qm["mean_steps_to_success_seed_avg_exact"] - fr_hwm3["mean_steps_to_success_seed_avg_exact"], 1),
            "ZoomQM_minus_ShortHopsK8_exact": round(fr_qm["mean_steps_to_success_seed_avg_exact"] - fr_sh_k8_tv["mean_steps_to_success_seed_avg_exact"], 4),
            "ZoomQM_minus_ShortHopsK8_1dp": round(fr_qm["mean_steps_to_success_seed_avg_exact"] - fr_sh_k8_tv["mean_steps_to_success_seed_avg_exact"], 1),
        },
    }

    # Exact true-veto, k=8 parity, 4k parity, and GIF v2 wall-clock compute from raw JSONs
    tv_am_s = am_sh_tv["sum_total_wall_s"]
    tv_cb_s = cb_sh_tv["sum_total_wall_s"]
    tv_fr_s = fr_sh_tv["sum_total_wall_s"]
    tv_tot_s = round(tv_am_s + tv_cb_s + tv_fr_s, 2)
    tv_usd = round(tv_tot_s / 3600.0 * 2.10, 2)
    verb_am_s = float(load_json("results/zoom_antmaze/antmaze_hjepa_l3_official_bs1_s42/summary.json")["wall_s"])
    verb_am_usd = round(verb_am_s / 3600.0 * 2.10, 2)

    k8_pt_s = float(pt_sh_k8["wall_s"])
    k8_tr_orig_s = float(tr_sh_k8["wall_s"])
    k8_tr_fresh_s = tr_fresh_wall_s
    k8_cb_h5_s = cb_sh_h5m2_k8["sum_total_wall_s"]
    k8_cb_ad_nv_s = cb_sh_ad_k8_nv["sum_total_wall_s"]
    k8_cb_ad_tv_s = cb_sh_ad_k8_tv["sum_total_wall_s"]
    k8_am_s = am_sh_k8_nv["sum_total_wall_s"]
    k8_fr_s = fr_sh_k8_tv["sum_total_wall_s"]
    k8_init20_tot_s = round(k8_pt_s + k8_tr_orig_s + k8_tr_fresh_s + k8_cb_h5_s + k8_cb_ad_nv_s + k8_cb_ad_tv_s + k8_am_s + k8_fr_s, 2)
    k8_init20_usd = round(k8_init20_tot_s / 3600.0 * 2.10, 2)

    k8_ctrl6_cb_rh1_s = cb_sh_ad_k8_nv_rh1["sum_total_wall_s"]
    k8_ctrl6_am_h4_s = am_sh_k8_h4_nv["sum_total_wall_s"]
    k8_ctrl6_tot_s = round(k8_ctrl6_cb_rh1_s + k8_ctrl6_am_h4_s, 2)
    k8_ctrl6_usd = round(k8_ctrl6_tot_s / 3600.0 * 2.10, 2)

    k8_all_tot_s = round(k8_init20_tot_s + k8_ctrl6_tot_s, 2)
    k8_all_usd = round(k8_init20_usd + k8_ctrl6_usd, 2)

    enc_4k_pt_s = float(m_swm_enc_4k["pusht"]["wall_s"])
    enc_4k_tr_s = float(m_swm_enc_4k["tworoom"]["wall_s"])
    enc_4k_tot_s = round(enc_4k_pt_s + enc_4k_tr_s, 2)
    enc_4k_usd = round(enc_4k_tot_s / 3600.0 * 2.10, 2)

    ev_4k_pt_sh_s = float(pt_sh_k8_4k_raw["wall_s"])
    ev_4k_pt_zm_s = pt_zm_4k_job_wall
    ev_4k_tr_sh_s = float(tr_sh_k8_4k_raw["wall_s"])
    ev_4k_tr_zm_s = tr_zm_4k_job_wall
    ev_4k_tr_fr_sh_s = float(tr_sh_k8_4k_fresh_raw["wall_s"])
    ev_4k_tr_fr_zm_s = tr_zm_4k_fresh_job_wall
    eval_4k_tot_s = round(ev_4k_pt_sh_s + ev_4k_pt_zm_s + ev_4k_tr_sh_s + ev_4k_tr_zm_s + ev_4k_tr_fr_sh_s + ev_4k_tr_fr_zm_s, 2)
    eval_4k_usd = round(eval_4k_tot_s / 3600.0 * 2.10, 2)

    gifs_v2_initial_tot_s = 888.64
    gifs_v2_initial_usd = round(gifs_v2_initial_tot_s / 3600.0 * 2.10, 2)

    parity_4k_all_tot_s = round(enc_4k_tot_s + eval_4k_tot_s + gifs_v2_initial_tot_s, 2)
    parity_4k_all_usd = round(parity_4k_all_tot_s / 3600.0 * 2.10, 2)

    ms_sh4k_s4344_tot_s = round(pt_sh_k8_4k_s4344_wall + tr_sh_k8_4k_s4344_wall + tr_sh_k8_4k_fresh_s4344_wall, 2)
    ms_sh4k_s4344_usd = round(ms_sh4k_s4344_tot_s / 3600.0 * 2.10, 2)
    ms_consistent_gifs_tot_s = 1538.87
    ms_consistent_gifs_usd = round(ms_consistent_gifs_tot_s / 3600.0 * 2.10, 2)
    ms_phase_tot_s = round(ms_sh4k_s4344_tot_s + ms_consistent_gifs_tot_s, 2)
    ms_phase_usd = round(ms_phase_tot_s / 3600.0 * 2.10, 2)

    # Programmatic zero-trust verification: EVERY panel of ALL 5 canonical GIFs matches logged summary.json runs!
    _pt_gif_idx = pt_sh_k8_4k_raw["eval_episodes"].index(int(m_gifs_v2["pusht"]["ep_id"]))
    assert int(pt_sh_k8_4k_raw["eval_starts"][_pt_gif_idx]) == int(m_gifs_v2["pusht"]["start_step"])
    _pt_gif_logged = {
        "Flat": int(pt_flat_h75_eps[_pt_gif_idx]),
        "SH_k8_4k": [int(pt_sh_k8_4k_3s_eps[s][_pt_gif_idx]) for s in SEEDS_3],
        "Zoom_v2_4k": [int(pt_zm_4k_eps[s][_pt_gif_idx]) for s in SEEDS_3],
    }
    assert _pt_gif_logged == m_gifs_v2["pusht"]["logged_3seed_parity"]
    assert m_gifs_v2["pusht"]["outcomes"]["Flat LeWM + CEM"] == bool(_pt_gif_logged["Flat"])
    assert m_gifs_v2["pusht"]["outcomes"]["ShortHops (k=8, 4k)"] == all(_pt_gif_logged["SH_k8_4k"])
    assert m_gifs_v2["pusht"]["outcomes"]["Zoom-JEPA v2 (4k)"] == all(_pt_gif_logged["Zoom_v2_4k"])

    _tr_gif_idx = tr_fresh_42["fresh_eval_episodes"].index(int(m_gifs_v2["tworoom"]["ep_id"]))
    assert int(tr_fresh_42["fresh_eval_starts"][_tr_gif_idx]) == int(m_gifs_v2["tworoom"]["start_step"])
    _tr_gif_logged = {
        "Flat": int(tr_fresh_flat_eps[_tr_gif_idx]),
        "SH_k8_4k": [int(tr_sh_k8_4k_fresh_3s_eps[s][_tr_gif_idx]) for s in SEEDS_3],
        "Zoom_v2_4k": [int(tr_zm_4k_fresh_eps[s][_tr_gif_idx]) for s in SEEDS_3],
    }
    assert _tr_gif_logged == m_gifs_v2["tworoom"]["logged_3seed_parity"]
    assert m_gifs_v2["tworoom"]["outcomes"]["Flat LeWM + CEM"] == bool(_tr_gif_logged["Flat"])
    assert m_gifs_v2["tworoom"]["outcomes"]["ShortHops (k=8, 4k)"] == all(_tr_gif_logged["SH_k8_4k"])
    assert m_gifs_v2["tworoom"]["outcomes"]["Zoom-JEPA v2 (4k)"] == all(_tr_gif_logged["Zoom_v2_4k"])

    _am_t = int(m_gifs_v2["antmaze"]["task_idx"])
    _am_gif_logged = {
        "Flat": [int(ep_am_flat[s][_am_t]) for s in SEEDS_3],
        "SH_k8_h4": [int(ep_am_sh_k8_h4_nv[s][_am_t]) for s in SEEDS_3],
        "H_JEPA_3": [int(ep_am_hj3[s][_am_t]) for s in SEEDS_3],
        "Zoom_v3": [int(ep_am_v3[s][_am_t]) for s in SEEDS_3],
    }
    assert _am_gif_logged == m_gifs_v2["antmaze"]["logged_3seed_parity"]
    assert m_gifs_v2["antmaze"]["outcomes"]["Flat LeWM (H=23)"]["solved"] == bool(_am_gif_logged["Flat"][0])
    assert m_gifs_v2["antmaze"]["outcomes"]["ShortHops-Adapt (k=8, 500k)"]["solved"] == bool(_am_gif_logged["SH_k8_h4"][0])
    assert m_gifs_v2["antmaze"]["outcomes"]["H-JEPA-3 (3-Level)"]["solved"] == bool(_am_gif_logged["H_JEPA_3"][0])
    assert m_gifs_v2["antmaze"]["outcomes"]["Zoom-JEPA v3 (0-Graph)"]["solved"] == bool(_am_gif_logged["Zoom_v3"][0])

    _cb_t = int(m_gifs_v2["cube"]["task_idx"])
    _cb_gif_logged = {
        "Flat": [int(ep_cb_flat[s][_cb_t]) for s in SEEDS_3],
        "SH_k8": [int(ep_cb_sh_ad_k8_nv[s][_cb_t]) for s in SEEDS_3],
        "H_JEPA_4": [int(ep_cb_hj4[s][_cb_t]) for s in SEEDS_3],
        "Zoom_v2_RH2": [int(ep_cb_rh2[s][_cb_t]) for s in SEEDS_3],
    }
    assert _cb_gif_logged == m_gifs_v2["cube"]["logged_3seed_parity"]
    assert m_gifs_v2["cube"]["outcomes"]["Flat LeWM (H=4)"]["solved"] == bool(_cb_gif_logged["Flat"][0])
    assert m_gifs_v2["cube"]["outcomes"]["ShortHops-Adapt (k=8, 402k)"]["solved"] == bool(_cb_gif_logged["SH_k8"][0])
    assert m_gifs_v2["cube"]["outcomes"]["H-JEPA-4 (4-Level)"]["solved"] == bool(_cb_gif_logged["H_JEPA_4"][0])
    assert m_gifs_v2["cube"]["outcomes"]["Zoom-JEPA v2 (0-Graph)"]["solved"] == bool(_cb_gif_logged["Zoom_v2_RH2"][0])

    _fr_t = int(m_gifs_v2["fourroom"]["task_idx"])
    _fr_gif_logged = {
        "Flat": [int(ep_fr_flat[s][_fr_t]) for s in SEEDS_3],
        "SH_k8": [int(ep_fr_sh_k8_tv[s][_fr_t]) for s in SEEDS_3],
        "H_JEPA_3": [int(ep_fr_hj3[s][_fr_t]) for s in SEEDS_3],
        "Zoom_v2_QM": [int(ep_fr_qm[s][_fr_t]) for s in SEEDS_3],
    }
    assert _fr_gif_logged == m_gifs_v2["fourroom"]["logged_3seed_parity"]
    assert m_gifs_v2["fourroom"]["outcomes"]["Flat LeWM (H=23)"]["solved"] == bool(_fr_gif_logged["Flat"][0])
    assert m_gifs_v2["fourroom"]["outcomes"]["ShortHops-Adapt (k=8, 304k)"]["solved"] == bool(_fr_gif_logged["SH_k8"][0])
    assert m_gifs_v2["fourroom"]["outcomes"]["H-JEPA-3 (3-Level)"]["solved"] == bool(_fr_gif_logged["H_JEPA_3"][0])
    assert m_gifs_v2["fourroom"]["outcomes"]["Zoom-JEPA v2 QM (0-Graph)"]["solved"] == bool(_fr_gif_logged["Zoom_v2_QM"][0])

    qualitative_rollout_gifs_v2 = {
        "source_manifest": "results/gifs_v2/gif_manifest_v2.json",
        "n_gifs": len(m_gifs_v2),
        "programmatic_logged_parity_verified": True,
        "per_seed_alignment_summary": (
            "All 5 canonical rollout animations match logged s42 outcomes and 3-seed majority/unanimous logged outcomes: "
            "AntMaze Task #10 and FourRoom Task #16 match 3/3 logged seeds on all 4 panels; "
            "Push-T Ep #3151 and TwoRoom Held-Out Ep #2030 match 3/3 logged seeds on ShortHops (re-impl., k=8, 4k) and Zoom-JEPA v2 (4k) while Flat LeWM has 1 logged seed (s42); "
            "Cube Task #46 matches 3/3 logged seeds on Flat LeWM, ShortHops-Adapt (k=8), and Zoom-JEPA v2 while H-JEPA-4 failed in 2/3 logged seeds (s42, s44; solved s43; animation renders bit-exact s42)."
        ),
        "per_seed_alignment_notes": {
            "pusht": "Ep #3151 (t0=50, 4k): matches 3/3 logged seeds on ShortHops (re-impl., k=8, 4k) [1,1,1] and Zoom-JEPA v2 (4k) [1,1,1]; Flat LeWM has 1 logged seed (s42=0).",
            "tworoom": "Held-Out split_seed=1337 Ep #2030 (t0=2, 4k): matches 3/3 logged seeds on ShortHops (re-impl., k=8, 4k) [1,1,1] and Zoom-JEPA v2 (4k) [1,1,1]; Flat LeWM has 1 logged seed (s42=0).",
            "antmaze": "Task #10 (350 steps): matches 3/3 logged seeds unanimously across all 4 panels (Flat [0,0,0], ShortHops-Adapt k=8 h4 [1,1,1], H-JEPA-3 [1,1,1], Zoom-JEPA v3 [1,1,1]).",
            "cube": "Task #46 (30 steps, bit-exact chunk 40..49, seed=82): matches 3/3 logged seeds on Flat [0,0,0], ShortHops-Adapt k=8 [0,0,0], and Zoom-JEPA v2 RH=2 [1,1,1]; H-JEPA-4 failed in 2/3 seeds (s42=0, s44=0; solved s43=1; animation renders s42).",
            "fourroom": "Task #16 (210 steps): matches 3/3 logged seeds unanimously across all 4 panels (Flat [0,0,0], ShortHops-Adapt k=8 [1,1,1], H-JEPA-3 [1,1,1], Zoom-JEPA v2 QM-Cost [1,1,1]).",
        },
        "initial_5_gif_render_wall_s": gifs_v2_initial_tot_s,
        "consistent_rerender_diag_and_final_wall_s": ms_consistent_gifs_tot_s,
        "benchmarks": m_gifs_v2,
    }

    compute_spend_audit = {
        "hardware": "Modal A100-40GB GPUs ($2.10/hr) + CPU staging",
        "main_five_benchmarks_usd": {
            "pusht_tworoom_and_initial_gifs": 6.24,
            "pusht_tworoom_breakdown": {"v1_stage_encode_eval": 4.56, "v2_calibration_audit": 1.48, "comparison_gifs": 0.20},
            "antmaze_core": 18.28,
            "antmaze_breakdown": {"seed42_and_audit13": 7.42, "seeds43_44_and_gifs": 10.86},
            "antmaze_full50_verbatim_bs1_s42": verb_am_usd,
            "antmaze_full50_verbatim_bs1_s42_wall_s": verb_am_s,
            "cube": 3.66,
            "fourroom": 7.22,
            "subtotal_main_5_benchmarks_excl_full_verbatim_usd": 35.40,
            "subtotal_main_5_benchmarks_incl_full_verbatim_usd": round(35.40 + verb_am_usd, 2),
        },
        "paper_hardening_ablations_usd": {
            "n_runs": 48,
            "gpu_hours": 8.52,
            "cube_hardening_19_runs": 4.22,
            "fourroom_hardening_9_runs": 3.41,
            "antmaze_hardening_10_runs": 6.29,
            "pusht_tworoom_hardening_10_runs": 3.98,
            "subtotal_hardening_usd": 17.90,
            "note_rounding": "Exact raw wall-clock sums: $4.22 + $3.41 + $6.29 + $3.98 = $17.90 (30,684.23 s = 8.5234 GPU-hr).",
        },
        "true_exact_veto_audit_usd": {
            "n_runs": 9,
            "total_wall_s": tv_tot_s,
            "gpu_hours": round(tv_tot_s / 3600.0, 4),
            "antmaze_3_runs_usd": round(tv_am_s / 3600.0 * 2.10, 2),
            "cube_3_runs_usd": round(tv_cb_s / 3600.0 * 2.10, 2),
            "fourroom_3_runs_usd": round(tv_fr_s / 3600.0 * 2.10, 2),
            "subtotal_true_exact_veto_usd": tv_usd,
        },
        "k8_parity_and_heldout_usd": {
            "n_runs": 26,
            "total_wall_s": k8_all_tot_s,
            "gpu_hours": round(k8_all_tot_s / 3600.0, 4),
            "initial_20_runs_wall_s": k8_init20_tot_s,
            "initial_20_runs_usd": k8_init20_usd,
            "matched_controls_6_runs_wall_s": k8_ctrl6_tot_s,
            "matched_controls_6_runs_usd": k8_ctrl6_usd,
            "pusht_k8_2k_1_run_usd": round(k8_pt_s / 3600.0 * 2.10, 2),
            "tworoom_orig_k8_2k_1_run_usd": round(k8_tr_orig_s / 3600.0 * 2.10, 2),
            "tworoom_fresh_heldout_2k_3_runs_usd": round(k8_tr_fresh_s / 3600.0 * 2.10, 2),
            "cube_adapt_h5m2_k8_h4_3_runs_usd": round(k8_cb_h5_s / 3600.0 * 2.10, 2),
            "cube_adapt_k8_noveto_rh2_3_runs_usd": round(k8_cb_ad_nv_s / 3600.0 * 2.10, 2),
            "cube_adapt_k8_noveto_rh1_3_runs_usd": round(k8_ctrl6_cb_rh1_s / 3600.0 * 2.10, 2),
            "cube_adapt_k8_trueveto_3_runs_usd": round(k8_cb_ad_tv_s / 3600.0 * 2.10, 2),
            "antmaze_adapt_k8_h5_noveto_3_runs_usd": round(k8_am_s / 3600.0 * 2.10, 2),
            "antmaze_adapt_k8_h4_noveto_3_runs_usd": round(k8_ctrl6_am_h4_s / 3600.0 * 2.10, 2),
            "fourroom_adapt_k8_trueveto_3_runs_usd": round(k8_fr_s / 3600.0 * 2.10, 2),
            "subtotal_k8_parity_usd": k8_all_usd,
        },
        "parity_4k_and_refreshed_gifs_usd": {
            "n_jobs": 19,
            "total_wall_s": parity_4k_all_tot_s,
            "gpu_hours": round(parity_4k_all_tot_s / 3600.0, 4),
            "encode_4k_2_jobs_wall_s": enc_4k_tot_s,
            "encode_4k_2_jobs_usd": enc_4k_usd,
            "encode_4k_breakdown_usd": {
                "pusht_4k": round(enc_4k_pt_s / 3600.0 * 2.10, 2),
                "tworoom_4k": round(enc_4k_tr_s / 3600.0 * 2.10, 2),
            },
            "eval_4k_12_runs_wall_s": eval_4k_tot_s,
            "eval_4k_12_runs_usd": eval_4k_usd,
            "eval_4k_breakdown_usd": {
                "pusht_shorthops_k8_4k_1_run": round(ev_4k_pt_sh_s / 3600.0 * 2.10, 2),
                "pusht_zoom_v2_4k_3_runs": round(ev_4k_pt_zm_s / 3600.0 * 2.10, 2),
                "pusht_4k_4_runs_subtotal": round((ev_4k_pt_sh_s + ev_4k_pt_zm_s) / 3600.0 * 2.10, 2),
                "tworoom_orig_shorthops_k8_4k_1_run": round(ev_4k_tr_sh_s / 3600.0 * 2.10, 2),
                "tworoom_orig_zoom_v2_4k_3_runs": round(ev_4k_tr_zm_s / 3600.0 * 2.10, 2),
                "tworoom_orig_4k_4_runs_subtotal": round((ev_4k_tr_sh_s + ev_4k_tr_zm_s) / 3600.0 * 2.10, 2),
                "tworoom_fresh_shorthops_k8_4k_1_run": round(ev_4k_tr_fr_sh_s / 3600.0 * 2.10, 2),
                "tworoom_fresh_zoom_v2_4k_3_runs": round(ev_4k_tr_fr_zm_s / 3600.0 * 2.10, 2),
                "tworoom_fresh_4k_4_runs_subtotal": round((ev_4k_tr_fr_sh_s + ev_4k_tr_fr_zm_s) / 3600.0 * 2.10, 2),
            },
            "refreshed_rollout_gifs_v2_5_jobs_wall_s": gifs_v2_initial_tot_s,
            "refreshed_rollout_gifs_v2_5_jobs_usd": gifs_v2_initial_usd,
            "subtotal_4k_parity_and_gifs_usd": parity_4k_all_usd,
        },
        "multiseed_shorthops_4k_and_consistent_gifs_usd": {
            "n_shorthops_runs": 6,
            "shorthops_4k_s43_s44_6_runs_wall_s": ms_sh4k_s4344_tot_s,
            "shorthops_4k_s43_s44_6_runs_usd": ms_sh4k_s4344_usd,
            "shorthops_4k_s43_s44_breakdown_wall_s": {
                "pusht_s43_s44": pt_sh_k8_4k_s4344_wall,
                "tworoom_dev_s43_s44": tr_sh_k8_4k_s4344_wall,
                "tworoom_heldout_s43_s44": tr_sh_k8_4k_fresh_s4344_wall,
            },
            "consistent_gifs_diag_and_rerenders_wall_s": ms_consistent_gifs_tot_s,
            "consistent_gifs_diag_and_rerenders_usd": ms_consistent_gifs_usd,
            "total_wall_s": ms_phase_tot_s,
            "gpu_hours": round(ms_phase_tot_s / 3600.0, 4),
            "subtotal_multiseed_4k_and_consistent_gifs_usd": ms_phase_usd,
            "note_rounding": "Exact sum: (1,589.12 + 1,538.87) s = 3,127.99 s = 0.8689 GPU-hr @ $2.10/hr = $1.8247 -> $1.82 (individual subtotals $0.9270 -> $0.93 and $0.8977 -> $0.90).",
        },
        "subtotal_main_plus_hardening_usd": round(35.40 + verb_am_usd + 17.90, 2),
        "subtotal_pre_k8_parity_usd": round(35.40 + verb_am_usd + 17.90 + tv_usd, 2),
        "subtotal_pre_4k_parity_usd": round(35.40 + verb_am_usd + 17.90 + tv_usd + k8_all_usd, 2),
        "subtotal_pre_multiseed_4k_usd": round(35.40 + verb_am_usd + 17.90 + tv_usd + k8_all_usd + parity_4k_all_usd, 2),
        "grand_total_usd": round(35.40 + verb_am_usd + 17.90 + tv_usd + k8_all_usd + parity_4k_all_usd + ms_phase_usd, 2),
    }

    verified_facts = {
        "meta": {
            "paper_title": "Think Coarse, Act Fine: Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models",
            "short_name": "Zoom-JEPA",
            "author": "Michael Jon Scott",
            "schema_version": "2.5-exact-wilcoxon",
            "statistical_policy": (
                "All 3-seed H-JEPA benchmark claims use strictly task-clustered (n=50) paired t-test, "
                "exact tie-aware big-integer DP Wilcoxon signed-rank test over the full 2^m sign-flip null (zero normal approximation), "
                "exact sign test, 3-seed paired t-test (df=2) against paired reproductions, deterministic 10,000-resample episode/task-level "
                "bootstrap 95% CIs (np.random.default_rng(2026)), and exact unrounded 3-seed Welch t-test against AMI Labs published means. "
                "Pseudo-i.i.d. pooled n=150 binomial p-values against published means are STRICTLY EXCLUDED. "
                "All Push-T & TwoRoom (primary Held-Out split_seed=1337 and diagnostic Dev split_seed=42) 4k comparisons use full "
                "3-seed vs. 3-seed episode-clustered (n=100) paired t-test, exact tie-aware DP Wilcoxon, exact sign, 3-seed paired t-test (df=2), and "
                "10,000-resample episode-level bootstrap 95% CIs. "
                "ShortHops True Exact Veto (`*_shorthops_trueveto_s*`, direct_cost_source='predicted_embed_0' on AntMaze/Cube/FourRoom, "
                "'solver_costs' on Push-T, veto OFF by sat>=0.5 on TwoRoom) is cleanly separated from "
                "NoVeto double-pass (`*_shorthops_exactveto_s*`) and proxy-veto diagnostic arms."
            ),
            "bibtex_entry_count": 38,
            "bibtex_disambiguation": {
                "Maes_et_al_2026a": "maes2026swm (stable-worldmodel, NeurIPS 2026 Evaluations & Datasets Track; Facury < Scieur)",
                "Maes_et_al_2026b": "maes2026lewm (LeWorldModel, NeurIPS 2026)",
                "Zhang_et_al_2026a": "zhang2026hjepa (H-JEPA, arXiv:2610.06805; Wancong Zhang, Terver, Rabbat)",
                "Zhang_et_al_2026b": "zhang2026hwm (Hierarchical Planning with Latent World Models, CoRL 2026, arXiv:2604.03208; Wancong Zhang, Terver, Zholus)",
                "Zhang_et_al_2026c": "zhang2026fastjepa (Fast-JEPA, arXiv:2611.25927; Yao Zhang, Bin Yu; Wancong < Yao)",
            },
            "source_directories_audited": [
                "results/zoom_jepa/",
                "results/zoom_jepa/encode_4k_manifest.json",
                "results/zoom_antmaze/",
                "results/zoom_cube/",
                "results/zoom_fourroom/",
                "results/gifs_v2/gif_manifest_v2.json",
                "docs/09_zoom_jepa_log.md",
                "docs/10_zoom_jepa_antmaze_log.md",
                "docs/11_zoom_jepa_cube_log.md",
                "docs/12_zoom_jepa_fourroom_log.md",
                "docs/13_zoom_jepa_paper_hardening_log.md",
                "src/zoom_jepa/models.py",
                "src/zoom_jepa/planners.py",
            ],
        },
        "model_architecture_and_params": build_param_counts(),
        "datasets_checkpoints_and_latent_diagnostics": datasets_and_diagnostics,
        "published_ami_labs_baselines": published,
        "benchmarks": {
            "pusht": {
                "arms": pusht_arms,
                "diagnostic_audit_arms": pusht_diagnostic_audit_arms,
                "statistical_tests": pusht_stats,
            },
            "tworoom": {
                "arms": tworoom_arms,
                "fresh_heldout_confirmation_split1337": tworoom_fresh_heldout,
                "statistical_tests": tworoom_stats,
            },
            "antmaze": {
                "arms": {
                    "Flat_ant_lewm": am_flat,
                    "H_JEPA_L3_repro": am_hj3,
                    "ShortHops_TrueExactVeto": am_sh_tv,
                    "ShortHops_NoVeto_DoublePass": am_sh_nv_dp,
                    "ShortHops_Adapt_k8_h4m2_1PassNoVeto": am_sh_k8_h4_nv,
                    "ShortHops_Adapt_k8_h5m2_1PassNoVeto": am_sh_k8_nv,
                    "ZoomJEPA_v2_NoStitch": am_v2,
                    "ZoomJEPA_v3_Stitched": am_v3,
                    "ZoomJEPA_v2_MSE": am_mse,
                    "ZoomJEPA_v2_QMCost": am_qm,
                },
                "diagnostic_audit_arms": {
                    "ShortHops_ProxyVeto_DIAGNOSTIC_BUG": am_sh_pr,
                    "ShortHops_NoVeto_SinglePass_s42": am_sh_nv_sp,
                    "H_JEPA_L3_Verbatim_bs1_s42_full50": am_verb50,
                    "H_JEPA_L3_Verbatim_bs1_s42_audit13": {
                        "n_episodes_audited": int(am_verb13_raw["n_episodes_audited"]),
                        "n_success": int(am_verb13_raw["n_success"]),
                        "success_rate_pct": float(am_verb13_raw["success_rate_pct"]),
                        "mean_eval_s_per_task": float(am_verb13_raw["mean_eval_s_per_task"]),
                        "projected_50_task_min": float(am_verb13_raw["projected_50_task_min"]),
                        "mean_steps_to_success": float(am_verb13_raw["mean_steps_to_success"]),
                    },
                    "HJEPA_L3_plus_ZoomJEPA_v3_s42": am_l3z,
                },
                "statistical_tests": antmaze_stats,
            },
            "cube": {
                "arms": {
                    "Flat_cube_lewm_RH2": cb_flat,
                    "Flat_cube_lewm_RH1": cb_flat_rh1,
                    "H_JEPA_L3_repro_RH2": cb_hj3,
                    "H_JEPA_L4_repro_RH2": cb_hj4,
                    "H_JEPA_L4_repro_RH1": cb_hj4_rh1,
                    "ShortHops_TrueExactVeto_RH2": cb_sh_tv,
                    "ShortHops_NoVeto_DoublePass_RH2": cb_sh_nv_dp,
                    "ShortHops_Adapt_h5m2_k8_H4_ExactVeto": cb_sh_h5m2_k8,
                    "ShortHops_Adapt_k8_NoVeto": cb_sh_ad_k8_nv,
                    "ShortHops_Adapt_k8_NoVeto_RH1": cb_sh_ad_k8_nv_rh1,
                    "ShortHops_Adapt_k8_TrueVeto": cb_sh_ad_k8_tv,
                    "ZoomJEPA_v2_H2_RH2": cb_rh2,
                    "ZoomJEPA_v2_Adaptive_RH1": cb_rh1,
                    "ZoomJEPA_v2_H2_RH2_MSE": cb_mse,
                    "ZoomJEPA_v2_H2_RH2_QMCost": cb_rh2_qm,
                    "ZoomJEPA_v2_Adaptive_RH1_QMCost": cb_rh1_qm,
                },
                "diagnostic_audit_arms": {
                    "ShortHops_ProxyVeto_DIAGNOSTIC_BUG": cb_sh_pr,
                    "H_JEPA_L4_Verbatim_chunk1_s42": cb_verb,
                },
                "statistical_tests": cube_stats,
            },
            "fourroom": {
                "arms": {
                    "Flat_fourroom_lewm_L2Cost": fr_flat,
                    "Flat_fourroom_lewm_QMCost": fr_flat_qm,
                    "H_JEPA_L3_repro": fr_hj3,
                    "HWM_L3_repro": fr_hwm3,
                    "ShortHops_TrueExactVeto": fr_sh_tv,
                    "ShortHops_NoVeto_DoublePass": fr_sh_nv_dp,
                    "ShortHops_Adapt_k8_h5m2_TrueVeto": fr_sh_k8_tv,
                    "ZoomJEPA_v2_L2Cost": fr_l2,
                    "ZoomJEPA_v2_QMCost": fr_qm,
                    "ZoomJEPA_v2_QMCost_MSE": fr_mse,
                },
                "diagnostic_audit_arms": {
                    "ShortHops_ProxyVeto_DIAGNOSTIC_BUG": fr_sh_pr,
                },
                "statistical_tests": fourroom_stats,
            },
        },
        "summary_tables": summary_tables,
        "qualitative_rollout_gifs_v2": qualitative_rollout_gifs_v2,
        "compute_spend_audit": compute_spend_audit,
        "concurrent_2026_literature_context": {
            "audit_note": (
                "All 9 concurrent H2-2026 arXiv papers live-verified against arxiv.org/abs/<id> and full arXiv HTML tables "
                "(Dec 16, 2026). External numbers are landscape context under their authors' reported protocols and error-bar "
                "conventions (SE vs SD explicitly noted per paper); never pool or run significance tests across unmatched protocols."
            ),
            "plainnat_disambiguation": {
                "Maes_et_al_2026a": "maes2026swm",
                "Maes_et_al_2026b": "maes2026lewm",
                "Zhang_et_al_2026a": "zhang2026hjepa",
                "Zhang_et_al_2026b": "zhang2026hwm",
                "Zhang_et_al_2026c": "zhang2026fastjepa",
            },
            "papers": {
                "yu2026t2g": {
                    "bibtex_key": "yu2026t2g",
                    "short_name": "T2G (Time-to-Goal)",
                    "title": "Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models",
                    "authors": ["Ruilong Yu", "Fei Ye"],
                    "arxiv_id": "2611.05847",
                    "latest_version": "v1",
                    "submitted_date": "2026-11-04",
                    "primary_class": "cs.RO",
                    "venue_note": "arXiv preprint (10 pages, 6 figures)",
                    "regime": "frozen_flat_lewm_learned_cost_no_subgoals",
                    "action_free_addon": True,
                    "new_params_m": 0.18,
                    "error_bar_type": "SE (across seeds 42, 43, 44; 50 official H-JEPA tasks/seed)",
                    "benchmarks_table2": {
                        "protocol": "Official H-JEPA/LeWM frozen flat checkpoints (AntMaze H=23, FourRoom H=23, Push-T H=15/budget=90, Cube constant H=2 vs flat baseline decreasing H=4)",
                        "antmaze": {"flat_lewm": [18.0, 3.5], "t2g_dense": [48.3, 2.4], "t2g_lastn": [58.7, 2.4], "hjepa_l3_ref": [73.3, 3.5]},
                        "cube": {"flat_lewm": [32.0, 6.1], "t2g_dense": [4.0, 1.2], "t2g_lastn": [63.3, 0.7], "hjepa_l3_ref": [60.0, 5.0], "hjepa_l4_ref": [55.3, 4.4]},
                        "fourroom": {"flat_lewm": [40.7, 6.8], "t2g_dense": [81.3, 2.9], "t2g_lastn": [78.7, 2.9], "hjepa_l3_ref": [96.0, 1.1]},
                        "pusht_hjepa_protocol": {"flat_lewm": [40.0, 2.3], "t2g_dense": [42.0, 1.2], "t2g_lastn": [51.3, 5.9], "hjepa_l2_ref": [45.3, 1.3]},
                        "unweighted_4env_avg_pct": {"flat_lewm": 32.7, "t2g_lastn": 63.0},
                    },
                    "contrast_with_zoom_jepa": (
                        "Closest flat-frozen-LeWM cost-replacement peer (0.18M MLP margin-ranking temporal cost, uncalibrated ordering). "
                        "Retains flat long-horizon rollouts (H=23 on AntMaze/FourRoom) without recursive subgoal bisection, capping AntMaze at 58.7% "
                        "(vs Zoom-JEPA 86.0%) and FourRoom at 78.7% (vs Zoom-JEPA 100.0% / Flat+QMCost 98.0%); Cube T2G (63.3%) also changes horizon from H=4 to constant H=2 (vs Zoom-JEPA 73.3% RH2 / 80.0% RH1)."
                    ),
                },
                "li2026warp": {
                    "bibtex_key": "li2026warp",
                    "short_name": "WARP-JEPA",
                    "title": "WARP-JEPA: World-Model-in-the-Loop Amortized Rollout Planning for Frozen Hierarchical Joint-Embedding Predictive Architectures",
                    "authors": ["Junjie Li", "Zhaojiacheng Zhou", "Kaixiang Wang", "Zihan Wang", "QingSong Zhao", "Jiong Lou", "Jie Li"],
                    "arxiv_id": "2611.10806",
                    "latest_version": "v1",
                    "submitted_date": "2026-11-07",
                    "primary_class": "cs.AI",
                    "venue_note": "arXiv preprint",
                    "regime": "frozen_multilevel_hjepa_amortized_proposer",
                    "action_free_addon": False,
                    "error_bar_type": "SE (across 3 seeds; 50 tasks/seed on AntMaze/Cube/FourRoom, 250/seed on Push-T)",
                    "benchmarks_table1": {
                        "protocol": "30 frozen pretrained multi-level H-JEPA checkpoints (L2, L3, L4); replaces online GD with learned multi-candidate proposers (MM, TT, TM)",
                        "antmaze": {
                            "L2": {"online_gd": [45.3, 2.9], "MM": [78.7, 3.3], "TT": [78.0, 8.0], "TM": [78.7, 3.5], "ep_s_gd": 78.9, "ep_s_tm": 5.69},
                            "L3": {"online_gd": [58.7, 2.9], "MM": [80.7, 5.7], "TT": [80.7, 2.7], "TM": [80.7, 4.8], "ep_s_gd": 84.3, "ep_s_tm": 6.23},
                            "L4": {"online_gd": [62.0, 4.2], "MM": [83.3, 4.7], "TT": [88.7, 0.7], "TM": [84.0, 4.2], "ep_s_gd": 92.5, "ep_s_tm": 7.15},
                        },
                        "cube": {
                            "L2": {"online_gd": [48.0, 4.2], "MM": [80.7, 2.9], "TT": [75.3, 2.4], "TM": [74.0, 2.3], "ep_s_gd": 3.4, "ep_s_mm": 1.18},
                        },
                        "fourroom": {
                            "L2": {"online_gd": [83.3, 4.1], "MM": [92.0, 1.2], "TT": [100.0, 0.0], "TM": [100.0, 0.0], "ep_s_gd": 45.1, "ep_s_tm": 2.93},
                            "L3": {"online_gd": [92.0, 3.1], "MM": [99.3, 0.7], "TT": [100.0, 0.0], "TM": [100.0, 0.0], "ep_s_gd": 36.6, "ep_s_tm": 3.10},
                            "L4": {"online_gd": [91.3, 2.9], "MM": [94.0, 2.0], "TT": [86.7, 5.3], "TM": [92.0, 1.2], "ep_s_gd": 46.2, "ep_s_tm": 4.29},
                        },
                        "pusht_hjepa_250tasks": {
                            "L2": {"online_gd": [40.8, 2.1], "MM": [55.9, 1.9], "TT": [63.2, 1.7], "TM": [64.7, 1.9], "ep_s_gd": 25.3, "ep_s_tm": 1.34, "speedup_range": "17.7-18.8x"},
                            "L3": {"online_gd": [15.2, 1.1], "MM": [16.4, 2.8], "TT": [18.3, 1.0], "TM": [17.9, 1.5]},
                            "L4": {"online_gd": [0.1, 0.1], "MM": [0.5, 0.5], "TT": [0.0, 0.0], "TM": [1.2, 1.2]},
                        },
                    },
                    "contrast_with_zoom_jepa": (
                        "Requires pretrained multi-level H-JEPA backbones (L2-L4) and action-labeled best-of-K BC training to amortize online GD "
                        "(achieving 9.6-18.8x speedup on long-horizon tasks, 88.7% AntMaze L4, 80.7% Cube L2, 100.0% FourRoom L2/L3). "
                        "Zoom-JEPA builds hierarchy post-hoc on a single frozen flat Level-1 LeWM with zero action supervision; the two are directly composable."
                    ),
                },
                "zhao2026ekr": {
                    "bibtex_key": "zhao2026ekr",
                    "short_name": "EKR (Episodic Kernel Repulsion)",
                    "title": "Escaping Latent Traps by Remembering: Training-Free Episodic Kernel Repulsion for World-Model Planning",
                    "authors": ["Yican Zhao", "Bolin Yang", "Ruizhe Wang", "Haiyang Guo", "Fuji Yang", "Bingo Wing-Kuen Ling", "Zelin Zang"],
                    "arxiv_id": "2611.22470",
                    "latest_version": "v2",
                    "submitted_date": "2026-11-17",
                    "revised_date": "2026-11-25",
                    "primary_class": "cs.LG",
                    "venue_note": "arXiv preprint (29 pages)",
                    "regime": "training_free_test_time_episodic_repulsion",
                    "action_free_addon": True,
                    "error_bar_type": "SD (mean +/- std over 3 seeds x 50 tasks; NOT SE)",
                    "benchmarks_table1_official": {
                        "frozen_flat_lewm": {
                            "antmaze": {"baseline": [19.3, 6.1], "ekr": [30.0, 9.2], "unified": 26.0},
                            "fourroom": {"baseline": [41.3, 14.7], "ekr": [62.7, 5.8], "unified": 66.7},
                            "pusht_hjepa_protocol": {"baseline": [40.0, 3.5], "ekr": [54.7, 4.6], "unified": 47.3},
                            "cube": {"baseline": [26.7, 1.2], "ekr": [39.3, 7.6], "unified": 34.7},
                        },
                        "frozen_hjepa": {
                            "antmaze": {"baseline": [66.0, 4.0], "ekr": [73.3, 9.5], "unified": 75.3},
                            "fourroom": {"baseline": [92.7, 4.2], "ekr": [97.3, 2.3], "unified": 97.3},
                            "pusht_hjepa_protocol": {"baseline": [10.0, 3.5], "ekr": [21.3, 5.0], "unified": 18.7},
                            "cube": {"baseline": [50.0, 9.2], "ekr": [64.0, 12.0], "unified": 48.7},
                        },
                        "dinowm_transfer_table3": {
                            "wall_long_150": {"baseline": [75.3, 4.2], "ekr": [94.7, 2.3]},
                            "pointmaze_long_150": {"baseline": [44.7, 4.2], "ekr": [100.0, 0.0]},
                            "pusht_long_150": {"baseline": [22.0, 3.5], "ekr": [33.3, 4.6]},
                        },
                    },
                    "contrast_with_zoom_jepa": (
                        "Training-free test-time episodic memory repulsion (~25 ms/replan) that escapes local latent traps; "
                        "lifts flat LeWM only to 30.0% AntMaze / 39.3% Cube / 62.7% FourRoom (vs Zoom-JEPA 86.0% / 73.3%-80.0% / 100.0%), "
                        "and is completely orthogonal/composable with recursive subgoal planning."
                    ),
                },
                "cheng2026sage": {
                    "bibtex_key": "cheng2026sage",
                    "short_name": "SAGE",
                    "title": "SAGE: Subgoal-Conditioned Action Generation for Latent World Model Planning",
                    "authors": ["Letian Cheng", "Qi Zhang", "Yisen Wang"],
                    "arxiv_id": "2607.17973",
                    "latest_version": "v2",
                    "submitted_date": "2026-07-20",
                    "revised_date": "2026-09-28",
                    "primary_class": "cs.AI",
                    "venue_note": "arXiv preprint",
                    "regime": "frozen_lewm_or_dinowm_deterministic_subgoal_plus_action_prior",
                    "action_free_addon": False,
                    "addon_params_m": {"subgoal_generator": 20.71, "action_option_prior": 13.61, "total": 34.32},
                    "error_bar_type": "SD (mean +/- sample SD over three fixed 50-query manifests, seeds {32,42,52}, on a single LeWM checkpoint)",
                    "benchmarks_table1_and_2": {
                        "protocol": "14,948 Push-T train eps, 8,000 Cube train eps; frozen LeWM (and DINO-WM in Table 4); does not evaluate AntMaze or FourRoom",
                        "pusht_lewm": {
                            "H50": {"base_lewm": [56.0, 8.0], "subgoal_scoring_gaussian": [75.3, 9.5], "sage": [81.3, 3.1]},
                            "H100": {"base_lewm": [8.7, 3.1], "subgoal_scoring_gaussian": [72.7, 7.6], "sage": [72.7, 9.0]},
                            "H150": {"base_lewm": [4.7, 4.6], "subgoal_scoring_gaussian": [58.7, 7.6], "sage": [64.7, 9.5]},
                            "H75_seed42_n50_table2": {"25x3_R3": 76.0, "15x5_R5": 86.0, "coarse_to_fine_25_20_15_15": 84.0, "fine_to_coarse_15_15_20_25": 70.0},
                        },
                        "cube_lewm": {
                            "H50": {"base_lewm": [56.0, 8.7], "sage": [76.0, 5.3]},
                            "H100": {"base_lewm": [58.7, 9.5], "sage": [85.3, 1.2]},
                            "H150": {"base_lewm": [20.7, 5.8], "sage": [67.3, 3.1]},
                        },
                        "libero_abstract": {"vanilla_lewm": 0.0, "sage_scene2": 48.7, "sage_caddy": 58.0},
                        "dinowm_table4_H75": {"pusht_base": 8.0, "pusht_sage": 27.3, "cube_base": 74.0, "cube_sage": 94.0},
                    },
                    "contrast_with_zoom_jepa": (
                        "Pairs a 20.71M deterministic SmoothL1+cosine Transformer subgoal generator (conditioned on explicit duration schedules) "
                        "with a 13.61M action-supervised GMM option prior (34.32M total params, trained on 14,948 Push-T eps). "
                        "Zoom-JEPA is 100% action-free (12.15M params, ~2.8x smaller), uses generative Conditional Flow Matching for multimodal midpoints, "
                        "learns an explicit quasimetric governing adaptive zoom depth & distractor-invariant QM-Cost, and is validated across 5 benchmarks including AntMaze & FourRoom."
                    ),
                },
                "zhang2026fastjepa": {
                    "bibtex_key": "zhang2026fastjepa",
                    "short_name": "Fast-JEPA",
                    "title": "Fast-JEPA: Advancing the Success--Latency Frontier for Latent World Models",
                    "authors": ["Yao Zhang", "Bin Yu", "Shijie Lian", "Haishan Liu", "Changti Wu", "Yu Wu", "Kai Chen"],
                    "arxiv_id": "2611.25927",
                    "latest_version": "v2",
                    "submitted_date": "2026-11-19",
                    "revised_date": "2026-11-22",
                    "primary_class": "cs.RO",
                    "venue_note": "arXiv preprint",
                    "regime": "retrained_e2e_world_model_fast_short_horizon",
                    "action_free_addon": False,
                    "error_bar_type": "SD (sample SD across 3 training seeds {0,42,3072}, ddof=1)",
                    "benchmarks_tables1_to_3": {
                        "protocol": "Standard short-horizon LeWM protocol (goal_offset_steps=25, budget=50, 90/10 clip-level split; NOT long-horizon h=75 or episode-disjoint H-JEPA benchmarks)",
                        "standard_4task_H25": {
                            "pusht": [90.00, 3.00], "reacher": [96.33, 1.15], "cube": [100.00, 0.00], "tworoom": [99.67, 0.58],
                            "avg_sr": [96.50, 0.66], "latency_ms": [10.88, 0.04],
                            "lewm_ref_avg_sr": [82.42, 0.14], "lewm_ref_latency_ms": [729.94, 1.61],
                            "intact_ref_avg_sr": [95.58, 0.58], "intact_ref_latency_ms": [26.19, 0.22],
                        },
                        "dynagoal_shift": {"avg_sr": [73.83, 4.16], "latency_ms": [13.42, 0.11], "lewm_ref": [1.75, 0.66], "intact_ref": [56.25, 1.64]},
                        "dynagoal_deadline": {"avg_sr": [87.67, 0.38], "latency_ms": [13.75, 0.03], "lewm_ref": [12.25, 0.43], "intact_ref": [75.33, 1.18]},
                        "training_gpu_hours_4tasks": [5.95, 0.30],
                    },
                    "contrast_with_zoom_jepa": (
                        "Retrains the JEPA world model end-to-end with a goal-directed proposal + non-recursive direct outcome scorer targeting "
                        "short-horizon (goal_offset=25) real-time latency (10.88 ms, 2.41x faster than INTACT). Orthogonal to frozen-backbone long-horizon decomposition."
                    ),
                },
                "sun2026intact": {
                    "bibtex_key": "sun2026intact",
                    "short_name": "INTACT",
                    "title": "INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models",
                    "authors": [
                        "Junhan Sun", "Qizhao Geng", "Jiawei Du", "Haoyan Xu", "Yuchen Wang", "Mingzhe Liu",
                        "Qiaozhi Wang", "Guangxin Yang", "Zengxiang Huang", "Haoyang Luo", "Jianjie Chen",
                        "Haifeng Zhang", "Zhengdong Hong", "Jingjing Wang", "Yuke Zhu", "Yigui Feng",
                        "Zhexiong Wang", "Fanrong Dong", "Hao Zhao", "Guofeng Zhang",
                    ],
                    "arxiv_id": "2607.26056",
                    "latest_version": "v2",
                    "submitted_date": "2026-07-28",
                    "revised_date": "2026-12-03",
                    "primary_class": "cs.RO",
                    "venue_note": "arXiv preprint (15 pages, 8 figures)",
                    "regime": "retrained_e2e_world_model_search_free_actor",
                    "action_free_addon": False,
                    "error_bar_type": "SD (sample SD over 3 training seeds, each evaluated on seeds 0, 1, 42 x 100 eps)",
                    "benchmarks_tables1_to_3": {
                        "protocol": "Standard short-horizon LeWM protocol (1 epoch task-specific / 5 epochs shared encoder; Table 23 audits official LeWM Cube as 38.38% initially solved & 49.00% random SR)",
                        "task_specific_1ep_direct_0cand": {
                            "pusht": [87.44, 1.26], "cube": [100.00, 0.00], "reacher": [97.33, 0.00], "tworoom": [97.67, 1.20],
                            "macro": [95.61, 0.59], "latency_ms": "3.9-4.8",
                        },
                        "task_specific_1ep_guardedA_384cand": {
                            "pusht": [91.56, 0.69], "cube": [99.67, 0.33], "reacher": [97.56, 0.51], "tworoom": [97.56, 1.26],
                            "macro": [96.58, 0.44], "latency_ms": 203,
                        },
                        "shared_encoder_5ep_direct": {"macro": [91.22, 0.51], "lewm_cem_ref": [66.17, 2.67]},
                        "clear_audit_table23_cube": {"initially_solved_pct": 38.38, "official_random_pct": 49.00, "lewm_moderate_pct": 50.33, "lewm_strict_pct": 22.00},
                    },
                    "contrast_with_zoom_jepa": (
                        "Retrains the JEPA encoder and shared intent-to-action operator end-to-end for search-free short-horizon control "
                        "(3.9-4.8 ms Direct). Orthogonal to frozen-backbone long-horizon planning; its Table 23 audit also clarifies why official short-horizon LeWM Cube "
                        "differs sharply from H-JEPA's pickup-val Cube suite."
                    ),
                },
                "huo2026flowjepa": {
                    "bibtex_key": "huo2026flowjepa",
                    "short_name": "Flow-JEPA (F-JEPA)",
                    "title": "Flow-JEPA: Robust Latent Dynamics for JEPA World Models via Flow Matching",
                    "authors": ["Yanchen Huo", "Ziying Song", "Yadan Luo"],
                    "arxiv_id": "2608.29029",
                    "latest_version": "v3",
                    "submitted_date": "2026-08-29",
                    "revised_date": "2026-09-29",
                    "primary_class": "cs.LG",
                    "venue_note": "arXiv preprint",
                    "regime": "retrained_e2e_flow_dynamics_predictor",
                    "action_free_addon": False,
                    "error_bar_type": "point estimates (Tables 1-2 report integer % across 4 LeWM environments)",
                    "benchmarks_tables1_and_2": {
                        "protocol": "Retrains LeWM latent dynamics predictor with Flow Matching trajectory vector fields (8 Euler steps) under standard flat CEM",
                        "clean_table1": {
                            "f_jepa": {"tworoom": 100, "reacher": 90, "pusht": 96, "cube": 82, "mean": 92},
                            "lewm": {"tworoom": 87, "reacher": 86, "pusht": 96, "cube": 74, "mean": 86},
                        },
                        "noisy_table2": {
                            "f_jepa": {"tworoom": 96, "reacher": 90, "pusht": 90, "cube": 66, "mean": 86},
                            "lewm": {"tworoom": 76, "reacher": 74, "pusht": 58, "cube": 58, "mean": 67},
                            "mean_gain_pp": 19,
                        },
                    },
                    "contrast_with_zoom_jepa": (
                        "Uses Conditional Flow Matching to replace the JEPA world model's action-conditioned forward dynamics predictor during pretraining "
                        "(improving robustness to visual noise under flat CEM). Zoom-JEPA instead leaves the JEPA predictor 100% frozen and applies Conditional Flow Matching "
                        "to recursive goal-conditioned midpoint bisection for long-horizon planning."
                    ),
                },
                "yin2026driftjepa": {
                    "bibtex_key": "yin2026driftjepa",
                    "short_name": "Drift-JEPA",
                    "title": "Drift-JEPA: Drift-Aware Joint-Embedding Predictive World Models for Long-Horizon Visual Planning",
                    "authors": ["Menghao Yin", "Jiaju Yin", "Ke Zhang", "Kangye Ji", "Zhenhui Zhang", "Taoguang Dai", "Xiyue Dong", "Renjing Xu"],
                    "arxiv_id": "2612.22331",
                    "latest_version": "v1",
                    "submitted_date": "2026-12-14",
                    "primary_class": "cs.RO",
                    "venue_note": "Accepted at AAAI 2027 (arXiv comment: 'Accepted by 2027 AAAI')",
                    "regime": "post_trained_world_model_predictor_weights",
                    "action_free_addon": False,
                    "error_bar_type": "SD (mean +/- SD across 3 evaluation seeds)",
                    "benchmarks_table1": {
                        "protocol": "Post-trains JEPA predictor via Drift Experience Pool + Drift Risk Estimator recovery training (same planner, zero inference module added); 6 tasks across MetaWorld, Push-T, Wall",
                        "reach": {"dino_wm": [44.8, 8.9], "jepa_wm": [58.2, 9.3], "drift_jepa": [90.7, 0.9]},
                        "reach_wall": {"dino_wm": [35.1, 9.4], "jepa_wm": [41.6, 10.0], "drift_jepa": [69.7, 1.2]},
                        "button_press_wall": {"dino_wm": [30.2, 4.9], "jepa_wm": [23.5, 6.7], "drift_jepa": [44.7, 1.7]},
                        "door_close": {"dino_wm": [4.3, 2.2], "jepa_wm": [14.3, 4.7], "drift_jepa": [55.7, 4.2]},
                        "pusht": {"dino_wm": [66.0, 4.7], "jepa_wm": [70.1, 2.8], "drift_jepa": [73.7, 2.9]},
                        "wall": {"dino_wm": [64.1, 4.6], "jepa_wm": [78.8, 3.9], "drift_jepa": [85.0, 2.2]},
                    },
                    "contrast_with_zoom_jepa": (
                        "Reduces cumulative rollout drift by post-training the world-model predictor weights on self-conditioned drifted rollouts. "
                        "Zoom-JEPA keeps the predictor strictly frozen and avoids long rollouts altogether via recursive coarse-to-fine latent bisection; the two are directly complementary."
                    ),
                },
                "masip2026ffjepa": {
                    "bibtex_key": "masip2026ffjepa",
                    "short_name": "FF-JEPA (Forward-Forward JEPA)",
                    "title": "FF-JEPA: Action-Free Task-Conditioned Subgoal Learning for Long-Horizon Planning with Latent World Models",
                    "authors": ["Sergi Masip", "Jonathan Swinnen", "Yurui Du", "Renaud Detry", "Tinne Tuytelaars"],
                    "arxiv_id": "2606.09311",
                    "latest_version": "v2",
                    "submitted_date": "2026-06-08",
                    "revised_date": "2026-11-30",
                    "primary_class": "cs.AI",
                    "venue_note": "Extended version; v1 appeared at RSS Workshop on Robot World Models",
                    "regime": "frozen_wm_action_free_task_conditioned_subgoal_predictor",
                    "action_free_addon": True,
                    "error_bar_type": "SD (mean +/- SD across 2 model seeds)",
                    "benchmarks_tables2_and_6": {
                        "protocol": "Action-free task-conditioned forward subgoal predictor trained on task demonstrations (no goal images at test time; requires task descriptors/demos)",
                        "pusht_tac_256starts_b300": {"diffusion_policy": [0.86, 0.01], "wm_only": [0.15, 0.03], "hwm": [0.41, 0.01], "ffjepa_det": [0.82, 0.01], "ffjepa_diff": [0.76, 0.01]},
                        "libero_goal_200starts_b300": {"diffusion_policy": [94.50, 1.41], "wm_only": [4.26, 3.01], "hwm": [5.32, 1.50], "ffjepa_det": [89.00, 0.71], "ffjepa_diff": [82.50, 2.83]},
                        "basement_300starts_b600": {"diffusion_policy": [65.17, 2.12], "wm_only": [5.33, 2.36], "hwm": [29.33, 0.47], "ffjepa_det": [82.00, 2.36], "ffjepa_diff": [90.67, 0.00]},
                        "basement_stuck_escape_table6": {"det_frees_itself_pct": [46.5, 13.5], "diff_frees_itself_pct": [77.5, 0.8]},
                    },
                    "contrast_with_zoom_jepa": (
                        "Shares the action-free subgoal-on-frozen-WM insight, and its Table 6 finding that generative diffusion subgoals free a stuck robot "
                        "77.5% vs 46.5% for deterministic subgoals independently corroborates Zoom-JEPA's Flow vs MSE ablation. "
                        "Unlike FF-JEPA (which is task-conditioned and requires task-labeled demonstrations to predict sequential forward subgoals), "
                        "Zoom-JEPA is goal-conditioned (reaches arbitrary unseen goal images from reward-free, task-free offline trajectories via quasimetric-guided recursive bisection)."
                    ),
                },
            },
        },
    }

    out_path = ROOT / "paper" / "verified_facts.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(verified_facts, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size:,} bytes)")

    # Strict integrity assertions
    assert verb_am_usd == 3.98, f"Expected $3.98, got {verb_am_usd}"
    assert tv_usd == 3.92, f"Expected $3.92, got {tv_usd}"
    assert k8_init20_usd == 4.40, f"Expected $4.40, got {k8_init20_usd}"
    assert k8_ctrl6_usd == 1.74, f"Expected $1.74, got {k8_ctrl6_usd}"
    assert k8_all_usd == 6.14, f"Expected $6.14, got {k8_all_usd}"
    assert k8_init20_tot_s == 7537.08, f"Expected 7537.08s, got {k8_init20_tot_s}"
    assert k8_ctrl6_tot_s == 2979.40, f"Expected 2979.40s, got {k8_ctrl6_tot_s}"
    assert enc_4k_tot_s == 1095.02 and enc_4k_usd == 0.64
    assert eval_4k_tot_s == 3802.83 and eval_4k_usd == 2.22
    assert gifs_v2_initial_tot_s == 888.64 and gifs_v2_initial_usd == 0.52
    assert parity_4k_all_tot_s == 5786.49 and parity_4k_all_usd == 3.38
    assert ms_sh4k_s4344_tot_s == 1589.12 and ms_sh4k_s4344_usd == 0.93
    assert ms_consistent_gifs_tot_s == 1538.87 and ms_consistent_gifs_usd == 0.90
    assert ms_phase_tot_s == 3127.99 and ms_phase_usd == 1.82
    assert compute_spend_audit["subtotal_main_plus_hardening_usd"] == 57.28
    assert compute_spend_audit["subtotal_pre_k8_parity_usd"] == 61.20
    assert compute_spend_audit["subtotal_pre_4k_parity_usd"] == 67.34
    assert compute_spend_audit["subtotal_pre_multiseed_4k_usd"] == 70.72
    assert compute_spend_audit["grand_total_usd"] == 72.54
    assert am_sh_tv["mean_success_pct"] == 79.33 and am_sh_tv["se_success_pct"] == 3.71
    assert cb_sh_tv["mean_success_pct"] == 5.33 and cb_sh_tv["se_success_pct"] == 2.67
    assert fr_sh_tv["mean_success_pct"] == 98.67 and fr_sh_tv["se_success_pct"] == 1.33
    assert am_sh_nv_dp["mean_success_pct"] == 87.33
    assert cb_sh_nv_dp["mean_success_pct"] == 26.67
    assert fr_sh_nv_dp["mean_success_pct"] == 96.0
    # k=8 parity & matched controls integrity assertions
    assert float(pt_sh_k8["results"]["h75"]["success_rate_pct"]) == 57.0
    assert float(tr_sh_k8["results"]["h75"]["success_rate_pct"]) == 65.0
    assert round(tr_fresh_zm_m, 2) == 83.33 and round(tr_fresh_zm_se, 2) == 1.20 and tr_fresh_zm_pooled == 250
    assert tworoom_fresh_heldout["arms"]["ZoomJEPA_v2_Unified_3seed_ZeroRetrain"]["mean_cem_solves_per_ep"] == 4.41
    assert cb_sh_h5m2_k8["mean_success_pct"] == 18.0 and cb_sh_h5m2_k8["se_success_pct"] == 3.06
    assert cb_sh_ad_k8_nv["mean_success_pct"] == 53.33 and cb_sh_ad_k8_nv["se_success_pct"] == 4.06
    assert cb_sh_ad_k8_nv_rh1["mean_success_pct"] == 62.67 and cb_sh_ad_k8_nv_rh1["se_success_pct"] == 4.06
    assert cb_sh_ad_k8_nv_rh1["mean_eval_wall_s"] == 307.77
    assert cb_sh_ad_k8_tv["mean_success_pct"] == 5.33 and cb_sh_ad_k8_tv["se_success_pct"] == 2.67
    assert am_sh_k8_h4_nv["mean_success_pct"] == 83.33 and am_sh_k8_h4_nv["se_success_pct"] == 3.71
    assert am_sh_k8_h4_nv["mean_eval_wall_s"] == 648.75
    assert am_sh_k8_nv["mean_success_pct"] == 68.0 and am_sh_k8_nv["se_success_pct"] == 4.0
    assert fr_sh_k8_tv["mean_success_pct"] == 100.0 and fr_sh_k8_tv["se_success_pct"] == 0.0
    # 4k parity & multi-seed ShortHops integrity assertions (18 runs across Push-T, TwoRoom Dev, TwoRoom Held-Out)
    assert pt_sh_k8_4k_3s["mean_success_pct"] == 61.67 and pt_sh_k8_4k_3s["se_success_pct"] == 0.88 and pt_sh_k8_4k_3s["pooled_str"] == "185/300"
    assert pt_zm_4k["mean_success_pct"] == 70.33 and pt_zm_4k["se_success_pct"] == 1.45 and pt_zm_4k["pooled_str"] == "211/300"
    assert pt_zm_4k["mean_eval_wall_s"] == 252.84 and pt_zm_4k["sum_job_wall_s"] == 1242.09
    assert tr_sh_k8_4k_3s["mean_success_pct"] == 67.67 and tr_sh_k8_4k_3s["se_success_pct"] == 1.76 and tr_sh_k8_4k_3s["pooled_str"] == "203/300"
    assert tr_zm_4k["mean_success_pct"] == 81.67 and tr_zm_4k["se_success_pct"] == 0.88 and tr_zm_4k["pooled_str"] == "245/300"
    assert tr_zm_4k["mean_eval_wall_s"] == 220.26 and tr_zm_4k["sum_job_wall_s"] == 1083.43
    assert tr_sh_k8_4k_fresh_3s["mean_success_pct"] == 64.33 and tr_sh_k8_4k_fresh_3s["se_success_pct"] == 1.86 and tr_sh_k8_4k_fresh_3s["pooled_str"] == "193/300"
    assert tr_zm_4k_fresh["mean_success_pct"] == 89.0 and tr_zm_4k_fresh["se_success_pct"] == 1.15 and tr_zm_4k_fresh["pooled_str"] == "267/300"
    assert tr_zm_4k_fresh["mean_eval_wall_s"] == 223.66 and tr_zm_4k_fresh["sum_job_wall_s"] == 706.05
    # 3-seed vs 3-seed 4k bootstrap CI assertions (all 3 splits strictly exclude 0!)
    assert summary_tables["episode_bootstrap_95ci"]["suites"]["pusht_4k"]["paired_gains"]["Zoom4k_vs_SH4k_3seed"]["excludes_zero"] is True
    assert summary_tables["episode_bootstrap_95ci"]["suites"]["tworoom_heldout_s1337_4k"]["paired_gains"]["Zoom4k_vs_SH4k_3seed"]["excludes_zero"] is True
    assert summary_tables["episode_bootstrap_95ci"]["suites"]["tworoom_dev_s42_4k"]["paired_gains"]["Zoom4k_vs_SH4k_3seed"]["excludes_zero"] is True
    assert summary_tables["episode_bootstrap_95ci"]["suites"]["cube"]["paired_gains"]["ZoomRH2_vs_SH_Adapt_k8_NV_RH2"]["excludes_zero"] is True
    assert summary_tables["episode_bootstrap_95ci"]["suites"]["cube"]["paired_gains"]["ZoomRH1_vs_SH_Adapt_k8_NV_RH1"]["excludes_zero"] is True
    # Qualitative rollout GIFs v2 assertions (seed-consistent canonical GIFs!)
    assert qualitative_rollout_gifs_v2["n_gifs"] == 5 and qualitative_rollout_gifs_v2["programmatic_logged_parity_verified"] is True
    assert qualitative_rollout_gifs_v2["benchmarks"]["pusht"]["ep_id"] == 3151 and qualitative_rollout_gifs_v2["benchmarks"]["pusht"]["steps_used"]["Zoom-JEPA v2 (4k)"] == 47
    assert qualitative_rollout_gifs_v2["benchmarks"]["tworoom"]["ep_id"] == 2030 and qualitative_rollout_gifs_v2["benchmarks"]["tworoom"]["steps_used"]["Zoom-JEPA v2 (4k)"] == 76
    assert qualitative_rollout_gifs_v2["benchmarks"]["antmaze"]["task_idx"] == 10 and qualitative_rollout_gifs_v2["benchmarks"]["antmaze"]["outcomes"]["Zoom-JEPA v3 (0-Graph)"]["solved_step"] == 195
    assert qualitative_rollout_gifs_v2["benchmarks"]["cube"]["task_idx"] == 46 and qualitative_rollout_gifs_v2["benchmarks"]["cube"]["outcomes"]["Zoom-JEPA v2 (0-Graph)"]["solved_step"] == 14
    assert qualitative_rollout_gifs_v2["benchmarks"]["fourroom"]["task_idx"] == 16 and qualitative_rollout_gifs_v2["benchmarks"]["fourroom"]["outcomes"]["Zoom-JEPA v2 QM (0-Graph)"]["solved_step"] == 127
    # Exact FourRoom 3-seed mean step assertions (zero double-rounding)
    assert fr_hj3["mean_steps_to_success_seed_avg_exact"] == 173.2467 and fr_hj3["mean_steps_to_success_seed_avg_1dp"] == 173.2
    assert fr_hwm3["mean_steps_to_success_seed_avg_exact"] == 167.0467 and fr_hwm3["mean_steps_to_success_seed_avg_1dp"] == 167.0
    assert summary_tables["fourroom_exact_3seed_step_diffs"]["ZoomQM_minus_HWM3_repro_1dp"] == -40.2
    assert summary_tables["fourroom_exact_3seed_step_diffs"]["ZoomQM_minus_HJEPA3_1dp"] == -46.4
    assert abs(cube_stats["ZoomRH2_vs_Published_HJEPA4_welch3"]["p"] - 0.041966) < 1e-4
    assert abs(antmaze_stats["ZoomV2_vs_Published_HJEPA3_welch3"]["p"] - 0.08175) < 1e-4
    # Exact tie-aware big-int DP Wilcoxon integrity assertions (zero normal approximation!)
    assert abs(cube_stats["ZoomRH1_vs_ZoomRH2"]["task_clustered_wilcoxon"]["p"] - 0.06327629089355469) < 1e-12
    assert abs(summary_tables["episode_bootstrap_95ci"]["suites"]["cube"]["paired_gains"]["ZoomRH1_vs_ZoomRH2"]["wilcoxon_p"] - 0.06327629089355469) < 1e-12
    assert abs(fourroom_stats["ZoomQMCost_vs_HWM3_repro"]["task_clustered_wilcoxon"]["p"] - 0.125) < 1e-12
    assert abs(summary_tables["episode_bootstrap_95ci"]["suites"]["fourroom"]["paired_gains"]["ZoomQM_vs_HWM3_repro"]["wilcoxon_p"] - 0.125) < 1e-12
    assert ("stats." + "wilcoxon") not in Path(__file__).read_text(encoding="utf-8"), "Found forbidden scipy Wilcoxon fallback!"
    assert cb_rh2["mean_eval_wall_s"] == 210.35 and cb_rh2["mean_eval_wall_s_1dp"] == 210.3
    assert tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["wins"] == 17
    assert tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["losses"] == 9
    assert abs(tworoom_stats["h75_ZoomV2Fresh_vs_ZoomV2MSE_unconfounded_paired"]["mcnemar_exact_p"] - 0.1686) < 1e-3
    assert fr_mse["gd_batch_size"] == 5 and fr_qm["gd_batch_size"] == 5 and fr_l2["gd_batch_size"] == 5
    # Schema and naming integrity assertions
    raw_out = out_path.read_text(encoding="utf-8")
    assert "shorthops_k8_official" not in raw_out.lower()
    assert "shorthops_official" not in raw_out.lower()
    assert "shorthopsk8official" not in raw_out.lower()
    assert "shorthopsofficial" not in raw_out.lower()
    print("ALL INTEGRITY ASSERTIONS PASSED!")


if __name__ == "__main__":
    main()
