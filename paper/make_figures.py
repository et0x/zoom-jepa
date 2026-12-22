"""Publication-grade figure generator following Zhuang Liu Lab's Figure & Table Guide:
"Think Coarse, Act Fine: Graph-Free Recursive Quasimetric Flow Planning
in Frozen JEPA World Models" (Zoom-JEPA), Michael Jon Scott.

Generates 6 vector-PDF + 300-DPI PNG figures in paper/figures/:
  1. fig1_method_overview.{png,pdf}
  2. fig2_five_benchmark_sweep.{png,pdf}
  3. fig3_causal_mechanisms.{png,pdf}
  4. fig4_qmcost_regime_law.{png,pdf}
  5. fig5_methodology_lessons.{png,pdf}
  6. fig6_qualitative_rollouts.{png,pdf}

DESIGN PRINCIPLES (Zhuang Liu Lab Figure Guide):
- Arial/Helvetica sans-serif throughout; large caption-matched font sizes (10-12.5 pt
  at ~10.4 in canvas width, zero microscopic footnotes inside images).
- Pure black (#000000) primary text, spines, ticks, thin box borders, and sharp arrows.
- Sharp rectangular bars & heatmap tiles ONLY (zero rounded webpage cards/pills).
- Round integer axis ticks + faint dashed horizontal/vertical grids.
- Cohesive academic ZLab color palette (#2b8a6e emerald, #483e8c indigo, #dc8969
  terracotta, #8c96a0 slate, #1b76d2 blue; WorldBench red-yellow-green heatmap &
  soft colored background blocks).
- Strict data integrity: all 48 verified metrics programmatically read from raw
  results/**/summary.json & asserted <= 0.02 pp against paper/verified_facts.json (v2.4-multiseed-bootstrap).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"
RESULTS_DIR = ROOT / "results"
VERIFIED_FACTS_PATH = PAPER_DIR / "verified_facts.json"

# =============================================================================
# Zhuang Liu Lab Academic Palette (Pure Black Primary Chrome)
# =============================================================================
C = {
    "black": "#000000",
    "white": "#FFFFFF",
    "grid": "#B8BDC2",          # Subtle dashed gridlines (secondary to pure black)
    "muted": "#555555",         # Only for secondary subtle hints

    # Method colors (ZLab inspired)
    "zoom": "#2b8a6e",          # Deep academic emerald (Zoom-JEPA primary)
    "zoom_dark": "#1b614c",     # Darker emerald (Zoom-JEPA RH=1)
    "zoom_light": "#7ac2aa",    # Lighter emerald (RH=2 contrast)
    "zoom_bg": "#eaf6f0",       # Soft mint background block

    "hjepa": "#483e8c",         # ZLab indigo (H-JEPA)
    "hjepa_light": "#9b94c7",   # Lighter indigo (RH=2 contrast)

    "shorthops": "#dc8969",     # ZLab terracotta (ShortHops)
    "shorthops_light": "#f0c2ae",  # Lighter terracotta (NoVeto / secondary)
    "shorthops_bg": "#fdf6e7",  # Soft warm cream background block

    "flat": "#8c96a0",          # Neutral slate (Flat LeWM)
    "flat_dark": "#56606b",     # Darker slate (RH=1)
    "flat_light": "#c2c8ce",    # Lighter slate (RH=2 contrast)
    "flat_bg": "#f3f4f6",       # Soft neutral background block

    "blue": "#1b76d2",          # ZLab blue (distractor / 25% data)
    "red": "#c94a4a",           # Academic crimson (collapse / negative / failure)
    "red_light": "#e88c8c",     # Soft crimson (proxy veto)
    "red_bg": "#fdeeee",        # Soft blush background block

    "dark_box": "#1e293b",      # DyT-style dark box background (with white text)
    "gold": "#e6a817",          # Goal star accent

    # WorldBench Fig 8-inspired Red-Yellow-Green Heatmap palette
    "hm_red": "#e89288",        # 38.7% low performance
    "hm_green_lt": "#b7e1a1",   # 98.0% / 98.7% near-ceiling
    "hm_green_dk": "#4ea864",   # 100.0% ceiling
}


def setup_mpl_style() -> None:
    """Configure crisp Arial/Helvetica academic typography and pure-black vector PDF output."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.edgecolor": C["black"],
        "axes.linewidth": 0.9,
        "axes.labelcolor": C["black"],
        "xtick.color": C["black"],
        "ytick.color": C["black"],
        "xtick.major.width": 0.85,
        "ytick.major.width": 0.85,
        "text.color": C["black"],
        "figure.facecolor": C["white"],
        "axes.facecolor": C["white"],
        "savefig.facecolor": C["white"],
        "savefig.edgecolor": "none",
    })


def save_figure(fig: plt.Figure, stem: str) -> None:
    """Save figure as BOTH 300 DPI PNG and true vector PDF with tight cropping."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[saved] {png_path.relative_to(ROOT)} ({png_path.stat().st_size // 1024} KB) & {pdf_path.name}")


def _despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C["black"])
    ax.spines["bottom"].set_color(C["black"])
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"p={mant:.1f}e{exp}"
    if p < 0.01:
        return f"p={p:.4f}"
    if p < 0.1:
        return f"p={p:.3f}"
    return f"p={p:.2f}"


# =============================================================================
# Programmatic Data Loader & Strict Cross-Verification vs. verified_facts.json
# =============================================================================
def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_3seed(folder: str, prefix: str, seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    js = [_load_json(RESULTS_DIR / folder / f"{prefix}_s{s}/summary.json") for s in seeds]
    rates = np.asarray([float(j["success_rate_pct"]) for j in js], dtype=float)
    steps = np.asarray(
        [float(j["mean_steps_to_success"]) if j.get("mean_steps_to_success") is not None else np.nan for j in js],
        dtype=float,
    )
    walls = np.asarray([float(j.get("eval_wall_s", j.get("wall_s", np.nan))) for j in js], dtype=float)
    eps = np.asarray([j["episode_successes"] for j in js], dtype=float)
    n_succ = int(sum(int(j.get("n_success", int(np.sum(j["episode_successes"])))) for j in js))
    n_tot = int(sum(int(j.get("n_episodes", len(j["episode_successes"]))) for j in js))
    return {
        "mean": float(rates.mean()),
        "se": float(rates.std(ddof=1) / np.sqrt(len(rates))) if len(rates) > 1 else 0.0,
        "per_seed": rates.tolist(),
        "n_success": n_succ,
        "n_total": n_tot,
        "mean_steps": float(np.nanmean(steps)),
        "eval_wall_s": float(np.nanmean(walls)),
        "eps": eps,
    }


def _t50_p(a: dict[str, Any], b: dict[str, Any]) -> float:
    _, p = stats.ttest_rel(a["eps"].mean(axis=0), b["eps"].mean(axis=0))
    return float(p)


def _exact_mcnemar_p(a_eps: list[int], b_eps: list[int]) -> float:
    a = np.asarray(a_eps, dtype=int)
    b = np.asarray(b_eps, dtype=int)
    w = int(((a == 1) & (b == 0)).sum())
    l = int(((a == 0) & (b == 1)).sum())
    if (w + l) == 0:
        return 1.0
    return float(stats.binomtest(min(w, l), w + l, 0.5).pvalue)


def _assert_close(name: str, a: float, b: float, tol: float = 0.02) -> None:
    if abs(a - b) > tol:
        raise AssertionError(f"Metric mismatch for {name}: raw={a:.4f} vs verified_facts={b:.4f} (tol={tol})")


def load_all_metrics() -> dict[str, Any]:
    """Load 100% of metrics programmatically from raw summary JSONs and verified_facts.json (v2.4-multiseed-bootstrap)."""
    vf = _load_json(VERIFIED_FACTS_PATH)

    pt_v1 = _load_json(RESULTS_DIR / "zoom_jepa/zoom_jepa_pusht_v1/summary.json")
    pt_v2 = _load_json(RESULTS_DIR / "zoom_jepa/zoom_jepa_pusht_v2_audit/summary.json")
    pt_sh5 = _load_json(RESULTS_DIR / "zoom_jepa/harden_pusht_shorthops_exactveto_rh5/summary.json")
    pt_sh_k8 = _load_json(RESULTS_DIR / "zoom_jepa/pusht_shorthops_k8_h75/summary.json")
    pt_sh_k8_4k = _load_json(RESULTS_DIR / "zoom_jepa/pusht_shorthops_k8_4k_h75/summary.json")
    pt_sh_k8_4k_all = [
        pt_sh_k8_4k,
        _load_json(RESULTS_DIR / "zoom_jepa/pusht_shorthops_k8_4k_h75_s43/summary.json"),
        _load_json(RESULTS_DIR / "zoom_jepa/pusht_shorthops_k8_4k_h75_s44/summary.json"),
    ]
    pt_sh_4k_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in pt_sh_k8_4k_all], dtype=float)
    pt_z_u = [_load_json(RESULTS_DIR / f"zoom_jepa/harden_pusht_zoom_v2_unified_s{s}/summary.json") for s in (42, 43, 44)]
    pt_u_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in pt_z_u], dtype=float)
    pt_z_4k = [_load_json(RESULTS_DIR / f"zoom_jepa/pusht_zoom_v2_4k_h75_s{s}/summary.json") for s in (42, 43, 44)]
    pt_4k_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in pt_z_4k], dtype=float)

    tr_v1 = _load_json(RESULTS_DIR / "zoom_jepa/zoom_jepa_tworoom_v1/summary.json")
    tr_v2 = _load_json(RESULTS_DIR / "zoom_jepa/zoom_jepa_tworoom_v2_audit/summary.json")
    tr_sh_k8 = _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_h75/summary.json")
    tr_sh_k8_4k = _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_4k_h75/summary.json")
    tr_sh_k8_4k_all = [
        tr_sh_k8_4k,
        _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_4k_h75_s43/summary.json"),
        _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_4k_h75_s44/summary.json"),
    ]
    tr_sh_4k_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in tr_sh_k8_4k_all], dtype=float)
    tr_z_u = [_load_json(RESULTS_DIR / f"zoom_jepa/harden_tworoom_zoom_v2_unified_s{s}/summary.json") for s in (42, 43, 44)]
    tr_u_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in tr_z_u], dtype=float)
    tr_z_4k = [_load_json(RESULTS_DIR / f"zoom_jepa/tworoom_zoom_v2_4k_h75_s{s}/summary.json") for s in (42, 43, 44)]
    tr_4k_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in tr_z_4k], dtype=float)

    tr_fr_42 = _load_json(RESULTS_DIR / "zoom_jepa/tworoom_fresh_heldout_h75/summary.json")
    tr_fr_43 = _load_json(RESULTS_DIR / "zoom_jepa/tworoom_fresh_heldout_h75_s43/summary.json")
    tr_fr_44 = _load_json(RESULTS_DIR / "zoom_jepa/tworoom_fresh_heldout_h75_s44/summary.json")
    tr_fr_zoom = np.asarray([
        float(tr_fr_42["results"]["ZoomJEPA_v2_Unified_s42"]["h75"]["success_rate_pct"]),
        float(tr_fr_43["results"]["ZoomJEPA_v2_Unified_s43"]["h75"]["success_rate_pct"]),
        float(tr_fr_44["results"]["ZoomJEPA_v2_Unified_s44"]["h75"]["success_rate_pct"]),
    ], dtype=float)
    tr_sh_k8_4k_fr = _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75/summary.json")
    tr_sh_k8_4k_fr_all = [
        tr_sh_k8_4k_fr,
        _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75_s43/summary.json"),
        _load_json(RESULTS_DIR / "zoom_jepa/tworoom_shorthops_k8_4k_fresh_h75_s44/summary.json"),
    ]
    tr_sh_4k_fr_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in tr_sh_k8_4k_fr_all], dtype=float)
    tr_z_4k_fr = [_load_json(RESULTS_DIR / f"zoom_jepa/tworoom_zoom_v2_4k_fresh_h75_s{s}/summary.json") for s in (42, 43, 44)]
    tr_4k_fr_rates = np.asarray([float(x["results"]["h75"]["success_rate_pct"]) for x in tr_z_4k_fr], dtype=float)

    pusht = {
        "flat_h75": float(pt_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["success_rate_pct"]),
        "sh_proxy_h25": float(pt_v1["results_100pct"]["ShortHops_PAT006"]["h25"]["success_rate_pct"]),
        "sh_proxy_h75": float(pt_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["success_rate_pct"]),
        "sh_noveto_h25": float(pt_v2["results"]["ShortHops_NoVeto"]["h25"]["success_rate_pct"]),
        "sh_noveto_h75": float(pt_v2["results"]["ShortHops_NoVeto"]["h75"]["success_rate_pct"]),
        "sh_trueveto_h25": float(pt_sh5["results"]["h25"]["success_rate_pct"]),
        "sh_trueveto_h75": float(pt_sh5["results"]["h75"]["success_rate_pct"]),
        "sh_k8_h75": float(pt_sh_k8["results"]["h75"]["success_rate_pct"]),
        "sh_k8_4k_h75": float(pt_sh_k8_4k["results"]["h75"]["success_rate_pct"]),
        "sh_k8_4k_3seed_mean": float(pt_sh_4k_rates.mean()),
        "sh_k8_4k_3seed_se": float(pt_sh_4k_rates.std(ddof=1) / np.sqrt(len(pt_sh_4k_rates))),
        "zoom_u_h75_mean": float(pt_u_rates.mean()),
        "zoom_u_h75_se": float(pt_u_rates.std(ddof=1) / np.sqrt(len(pt_u_rates))),
        "zoom_4k_h75_mean": float(pt_4k_rates.mean()),
        "zoom_4k_h75_se": float(pt_4k_rates.std(ddof=1) / np.sqrt(len(pt_4k_rates))),
        "flow_h75": float(pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["success_rate_pct"]),
        "mse_h75": float(pt_v1["results_100pct"]["ZoomJEPA_MSE_Ablation"]["h75"]["success_rate_pct"]),
        "flow_vs_mse_p": _exact_mcnemar_p(
            pt_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["episode_successes"],
            pt_v1["results_100pct"]["ZoomJEPA_MSE_Ablation"]["h75"]["episode_successes"],
        ),
    }

    qm_d_rand_100 = float(tr_v1["train_logs_100"]["qm"]["qm/d_rand_mean"])
    tworoom = {
        "flat_h75": float(tr_v1["results_100pct"]["Flat_LeWM_CEM"]["h75"]["success_rate_pct"]),
        "sh_trueveto_h75": float(tr_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["success_rate_pct"]),
        "sh_noveto_h75": float(tr_v1["results_100pct"]["ShortHops_PAT006"]["h75"]["success_rate_pct"]),
        "sh_k8_h75": float(tr_sh_k8["results"]["h75"]["success_rate_pct"]),
        "sh_k8_4k_h75": float(tr_sh_k8_4k["results"]["h75"]["success_rate_pct"]),
        "sh_k8_4k_3seed_mean": float(tr_sh_4k_rates.mean()),
        "sh_k8_4k_3seed_se": float(tr_sh_4k_rates.std(ddof=1) / np.sqrt(len(tr_sh_4k_rates))),
        "fresh_flat_h75": float(tr_fr_42["results"]["Flat_LeWM_CEM"]["h75"]["success_rate_pct"]),
        "fresh_sh_k8_h75": float(tr_fr_42["results"]["ShortHops_k8_Official"]["h75"]["success_rate_pct"]),
        "fresh_sh_k8_4k_h75": float(tr_sh_k8_4k_fr["results"]["h75"]["success_rate_pct"]),
        "fresh_sh_k8_4k_3seed_mean": float(tr_sh_4k_fr_rates.mean()),
        "fresh_sh_k8_4k_3seed_se": float(tr_sh_4k_fr_rates.std(ddof=1) / np.sqrt(len(tr_sh_4k_fr_rates))),
        "fresh_zoom_mean": float(tr_fr_zoom.mean()),
        "fresh_zoom_se": float(tr_fr_zoom.std(ddof=1) / np.sqrt(len(tr_fr_zoom))),
        "fresh_zoom_4k_mean": float(tr_4k_fr_rates.mean()),
        "fresh_zoom_4k_se": float(tr_4k_fr_rates.std(ddof=1) / np.sqrt(len(tr_4k_fr_rates))),
        "zoom_u_h75_mean": float(tr_u_rates.mean()),
        "zoom_u_h75_se": float(tr_u_rates.std(ddof=1) / np.sqrt(len(tr_u_rates))),
        "zoom_4k_h75_mean": float(tr_4k_rates.mean()),
        "zoom_4k_h75_se": float(tr_4k_rates.std(ddof=1) / np.sqrt(len(tr_4k_rates))),
        "v1_25pct_h75": float(tr_v1["results_low_cov_25pct"]["ZoomJEPA_Flow_Adaptive_25pct"]["success_rate_pct"]),
        "v1_100pct_h75": float(tr_v1["results_100pct"]["ZoomJEPA_Flow_Adaptive"]["h75"]["success_rate_pct"]),
        "v2_100pct_h75": float(tr_v2["results"]["ZoomJEPA_v2_Stack"]["h75"]["success_rate_pct"]),
        "qm_d_rand_25": float(tr_v1["results_low_cov_25pct"]["meta"]["qm_25_logs"]["qm/d_rand_mean"]),
        "qm_d_rand_100": qm_d_rand_100,
        "d_rand_euclid": float(tr_v2["diagnostics"]["d_rand_ref"]),
        "h_max_eff_v2": round(0.55 * qm_d_rand_100, 2),
        "flow_h75": float(tr_v2["results"]["ZoomJEPA_v2_Fresh"]["h75"]["success_rate_pct"]),
        "mse_h75": float(tr_v2["results"]["ZoomJEPA_v2_MSE"]["h75"]["success_rate_pct"]),
        "flow_vs_mse_p": _exact_mcnemar_p(
            tr_v2["results"]["ZoomJEPA_v2_Fresh"]["h75"]["episode_successes"],
            tr_v2["results"]["ZoomJEPA_v2_MSE"]["h75"]["episode_successes"],
        ),
    }

    ant_sh_nv_s42 = _load_json(RESULTS_DIR / "zoom_antmaze/antmaze_shorthops_noveto_s42/summary.json")
    antmaze = {
        "flat": _load_3seed("zoom_antmaze", "antmaze_flat_lewm"),
        "sh_proxy": _load_3seed("zoom_antmaze", "antmaze_shorthops_pat006_on_lewm"),
        "sh_noveto": _load_3seed("zoom_antmaze", "antmaze_shorthops_exactveto"),
        "sh_noveto_s42": float(ant_sh_nv_s42["success_rate_pct"]),
        "sh_noveto_s42_wall_s": float(ant_sh_nv_s42.get("eval_wall_s", ant_sh_nv_s42["wall_s"])),
        "sh_trueveto": _load_3seed("zoom_antmaze", "antmaze_shorthops_trueveto"),
        "sh_k8_noveto": _load_3seed("zoom_antmaze", "antmaze_shorthops_adapt_k8_noveto"),
        "sh_k8_h4_noveto": _load_3seed("zoom_antmaze", "antmaze_shorthops_adapt_k8_h4_noveto"),
        "hjepa3": _load_3seed("zoom_antmaze", "antmaze_hjepa_l3"),
        "zoom_v2": _load_3seed("zoom_antmaze", "antmaze_zoom_v2_nostitch_on_lewm"),
        "zoom_v3": _load_3seed("zoom_antmaze", "antmaze_zoom_v3_on_lewm"),
        "zoom_mse": _load_3seed("zoom_antmaze", "antmaze_zoom_v2_mse"),
        "zoom_qm": _load_3seed("zoom_antmaze", "antmaze_zoom_v2_qmcost"),
        "published_hjepa3": {
            "mean": float(vf["published_ami_labs_baselines"]["antmaze"]["H_JEPA_3"]["mean_pct"]),
            "se": float(vf["published_ami_labs_baselines"]["antmaze"]["H_JEPA_3"]["se_pct"]),
        },
    }
    antmaze["flow_vs_mse_p"] = _t50_p(antmaze["zoom_v2"], antmaze["zoom_mse"])
    antmaze["qm_vs_l2_p"] = _t50_p(antmaze["zoom_qm"], antmaze["zoom_v2"])

    cube = {
        "flat_rh2": _load_3seed("zoom_cube", "cube_flat_lewm"),
        "flat_rh1": _load_3seed("zoom_cube", "cube_flat_lewm_rh1"),
        "sh_proxy": _load_3seed("zoom_cube", "cube_shorthops_pat006"),
        "sh_noveto": _load_3seed("zoom_cube", "cube_shorthops_exactveto"),
        "sh_trueveto": _load_3seed("zoom_cube", "cube_shorthops_trueveto"),
        "sh_k8_noveto": _load_3seed("zoom_cube", "cube_shorthops_adapt_k8_noveto"),
        "sh_k8_noveto_rh1": _load_3seed("zoom_cube", "cube_shorthops_adapt_k8_noveto_rh1"),
        "sh_k8_trueveto": _load_3seed("zoom_cube", "cube_shorthops_adapt_k8_trueveto"),
        "sh_k8_h5m2": _load_3seed("zoom_cube", "cube_shorthops_official_h5m2_k8"),
        "hjepa4_rh2": _load_3seed("zoom_cube", "cube_hjepa_l4"),
        "hjepa4_rh1": _load_3seed("zoom_cube", "cube_hjepa_l4_rh1"),
        "zoom_rh2": _load_3seed("zoom_cube", "cube_zoom_v2_h2_rh2"),
        "zoom_rh1": _load_3seed("zoom_cube", "cube_zoom_v2_adaptive_rh1"),
        "zoom_mse": _load_3seed("zoom_cube", "cube_zoom_v2_h2_rh2_mse"),
        "zoom_qm_rh2": _load_3seed("zoom_cube", "cube_zoom_v2_h2_rh2_qmcost"),
        "zoom_qm_rh1": _load_3seed("zoom_cube", "cube_zoom_v2_adaptive_rh1_qmcost"),
        "published_hjepa4": {
            "mean": float(vf["published_ami_labs_baselines"]["cube"]["H_JEPA_4"]["mean_pct"]),
            "se": float(vf["published_ami_labs_baselines"]["cube"]["H_JEPA_4"]["se_pct"]),
        },
        "knn_mm": float(vf["datasets_checkpoints_and_latent_diagnostics"]["cube"]["latent_diagnostics"]["3seed_mean"]["knn_cube_xyz_median_mm"]),
    }
    cube["flow_vs_mse_p"] = _t50_p(cube["zoom_rh2"], cube["zoom_mse"])
    cube["qm_vs_l2_rh2_p"] = _t50_p(cube["zoom_qm_rh2"], cube["zoom_rh2"])
    cube["qm_vs_l2_rh1_p"] = _t50_p(cube["zoom_qm_rh1"], cube["zoom_rh1"])

    fourroom = {
        "flat_l2": _load_3seed("zoom_fourroom", "fourroom_flat_lewm"),
        "flat_qm": _load_3seed("zoom_fourroom", "fourroom_flat_lewm_qmcost"),
        "sh_proxy": _load_3seed("zoom_fourroom", "fourroom_shorthops_pat006"),
        "sh_noveto": _load_3seed("zoom_fourroom", "fourroom_shorthops_exactveto"),
        "sh_trueveto": _load_3seed("zoom_fourroom", "fourroom_shorthops_trueveto"),
        "sh_k8_trueveto": _load_3seed("zoom_fourroom", "fourroom_shorthops_adapt_k8_trueveto"),
        "hjepa3": _load_3seed("zoom_fourroom", "fourroom_hjepa_l3"),
        "hwm3": _load_3seed("zoom_fourroom", "fourroom_hwm_l3"),
        "zoom_l2": _load_3seed("zoom_fourroom", "fourroom_zoom_v2_l2cost"),
        "zoom_qm": _load_3seed("zoom_fourroom", "fourroom_zoom_v2_qmcost"),
        "zoom_mse": _load_3seed("zoom_fourroom", "fourroom_zoom_v2_qmcost_mse"),
        "published_hjepa3": {
            "mean": float(vf["published_ami_labs_baselines"]["fourroom"]["H_JEPA_3"]["mean_pct"]),
            "se": float(vf["published_ami_labs_baselines"]["fourroom"]["H_JEPA_3"]["se_pct"]),
        },
        "published_hwm3": {
            "mean": float(vf["published_ami_labs_baselines"]["fourroom"]["HWM_3"]["mean_pct"]),
            "se": float(vf["published_ami_labs_baselines"]["fourroom"]["HWM_3"]["se_pct"]),
        },
    }
    fourroom["flat_qm_vs_l2_p"] = _t50_p(fourroom["flat_qm"], fourroom["flat_l2"])
    fourroom["flow_vs_mse_p"] = _t50_p(fourroom["zoom_qm"], fourroom["zoom_mse"])

    # Core 20-metric verification against paper/verified_facts.json (v2.4-multiseed-bootstrap; 48 total assertions below)
    m_tbl = {row["key"]: row for row in vf["summary_tables"]["master_five_benchmark_table"]}
    _assert_close("pusht.zoom", pusht["zoom_u_h75_mean"], m_tbl["pusht"]["zoom_primary_mean"])
    _assert_close("pusht.sh_true", pusht["sh_trueveto_h75"], m_tbl["pusht"]["shorthops_true_exact_veto_mean"])
    _assert_close("pusht.sh_nv", pusht["sh_noveto_h75"], m_tbl["pusht"]["shorthops_noveto_mean"])
    _assert_close("tworoom.zoom", tworoom["zoom_u_h75_mean"], m_tbl["tworoom"]["zoom_primary_mean"])
    _assert_close("tworoom.sh", tworoom["sh_trueveto_h75"], m_tbl["tworoom"]["shorthops_true_exact_veto_mean"])
    _assert_close("antmaze.zoom", antmaze["zoom_v2"]["mean"], m_tbl["antmaze"]["zoom_primary_mean"])
    _assert_close("antmaze.sh_true", antmaze["sh_trueveto"]["mean"], m_tbl["antmaze"]["shorthops_true_exact_veto_mean"])
    _assert_close("antmaze.sh_nv", antmaze["sh_noveto"]["mean"], m_tbl["antmaze"]["shorthops_noveto_mean"])
    _assert_close("antmaze.hjepa", antmaze["hjepa3"]["mean"], m_tbl["antmaze"]["hjepa_repro_mean"])
    _assert_close("cube.zoom_rh2", cube["zoom_rh2"]["mean"], m_tbl["cube"]["zoom_primary_mean"])
    _assert_close("cube.zoom_rh1", cube["zoom_rh1"]["mean"], m_tbl["cube"]["zoom_secondary_mean"])
    _assert_close("cube.sh_true", cube["sh_trueveto"]["mean"], m_tbl["cube"]["shorthops_true_exact_veto_mean"])
    _assert_close("cube.sh_nv", cube["sh_noveto"]["mean"], m_tbl["cube"]["shorthops_noveto_mean"])
    _assert_close("cube.hjepa", cube["hjepa4_rh2"]["mean"], m_tbl["cube"]["hjepa_repro_mean"])
    _assert_close("fourroom.zoom", fourroom["zoom_qm"]["mean"], m_tbl["fourroom"]["zoom_primary_mean"])
    _assert_close("fourroom.sh_true", fourroom["sh_trueveto"]["mean"], m_tbl["fourroom"]["shorthops_true_exact_veto_mean"])
    _assert_close("fourroom.sh_nv", fourroom["sh_noveto"]["mean"], m_tbl["fourroom"]["shorthops_noveto_mean"])
    _assert_close("fourroom.flat", fourroom["flat_l2"]["mean"], m_tbl["fourroom"]["flat_mean"])
    _assert_close("tworoom.h_max_eff", tworoom["h_max_eff_v2"],
                  vf["summary_tables"]["methodological_audit_geodesic_scale_compression_tworoom"]["v2_100pct_zero_retraining_calibrated"]["h_max_eff"])
    tr_f_row = vf["summary_tables"]["flow_vs_mse_ablation_table"][1]
    _assert_close("tworoom.flow_mse_p", tworoom["flow_vs_mse_p"], tr_f_row["p_value"], tol=1e-4)

    # Verbatim k=8 & 4,000-episode multi-seed parity assertions against paper/verified_facts.json (v2.4-multiseed-bootstrap)
    assert vf["meta"]["schema_version"] == "2.4-multiseed-bootstrap", f"Unexpected schema: {vf['meta']['schema_version']}"
    p_rows = vf["summary_tables"]["k8_and_4k_parity_table"]["rows"]
    def _find_p_row(arm_name: str, bench_substr: str = "") -> dict[str, Any]:
        return next(r for r in p_rows if r["arm"] == arm_name and bench_substr in r["benchmark"])

    _assert_close("k8.pusht_2k", pusht["sh_k8_h75"], _find_p_row("ShortHops_Reimpl_k8_2k_RH5")["sr_mean_pct"])
    _assert_close("k8.pusht_4k", pusht["sh_k8_4k_h75"], _find_p_row("ShortHops_Reimpl_k8_4k_RH5")["sr_mean_pct"])
    _assert_close("k8.pusht_zoom_4k", pusht["zoom_4k_h75_mean"], _find_p_row("ZoomJEPA_v2_4k_3seed", "Push-T")["sr_mean_pct"])
    _assert_close("k8.tworoom_2k", tworoom["sh_k8_h75"], _find_p_row("ShortHops_Reimpl_k8_2k_OrigSplit_RH5")["sr_mean_pct"])
    _assert_close("k8.tworoom_4k", tworoom["sh_k8_4k_h75"], _find_p_row("ShortHops_Reimpl_k8_4k_OrigSplit_RH5")["sr_mean_pct"])
    _assert_close("k8.tworoom_zoom_4k", tworoom["zoom_4k_h75_mean"], _find_p_row("ZoomJEPA_v2_4k_3seed", "TwoRoom")["sr_mean_pct"])
    _assert_close("k8.cube_h5m2", cube["sh_k8_h5m2"]["mean"], _find_p_row("ShortHops_Adapt_h5m2_k8_H4_ExactVeto")["sr_mean_pct"])
    _assert_close("k8.cube_noveto", cube["sh_k8_noveto"]["mean"], _find_p_row("ShortHops_Adapt_k8_NoVeto")["sr_mean_pct"])
    _assert_close("k8.cube_trueveto", cube["sh_k8_trueveto"]["mean"], _find_p_row("ShortHops_Adapt_k8_TrueVeto")["sr_mean_pct"])
    _assert_close("k8.antmaze_h5_noveto", antmaze["sh_k8_noveto"]["mean"], _find_p_row("ShortHops_Adapt_k8_h5m2_1PassNoVeto")["sr_mean_pct"])
    _assert_close("k8.fourroom_trueveto", fourroom["sh_k8_trueveto"]["mean"], _find_p_row("ShortHops_Adapt_k8_h5m2_TrueVeto")["sr_mean_pct"])
    fr_2k = _find_p_row("TwoRoom_Fresh_2k_Summary")
    _assert_close("k8.tworoom_fresh_flat", tworoom["fresh_flat_h75"], fr_2k["flat_sr_pct"])
    _assert_close("k8.tworoom_fresh_sh_2k", tworoom["fresh_sh_k8_h75"], fr_2k["shorthops_k8_sr_pct"])
    _assert_close("k8.tworoom_fresh_zoom_2k", tworoom["fresh_zoom_mean"], fr_2k["zoom_3seed_mean_pct"])
    _assert_close("k8.tworoom_fresh_sh_4k", tworoom["fresh_sh_k8_4k_h75"], _find_p_row("ShortHops_Reimpl_k8_4k_FreshSplit_RH5")["sr_mean_pct"])
    _assert_close("k8.tworoom_fresh_zoom_4k", tworoom["fresh_zoom_4k_mean"], _find_p_row("ZoomJEPA_v2_4k_3seed_FreshZeroRetrain")["sr_mean_pct"])
    # Matched 3-seed vs 3-seed 4k table cross-checks (lookup by role) + Cube RH=1 & AntMaze h4 assertions
    p4k_by_role = {r["role"]: r for r in vf["summary_tables"]["parity_4k_pusht_tworoom_table"]["rows"]}
    _assert_close("p4k.pusht_sh_3s_mean", pusht["sh_k8_4k_3seed_mean"], p4k_by_role["primary_pusht"]["sh_reimpl_k8_4k_3seed_mean_pct"])
    _assert_close("p4k.pusht_sh_3s_se", pusht["sh_k8_4k_3seed_se"], p4k_by_role["primary_pusht"]["sh_reimpl_k8_4k_3seed_se_pct"])
    _assert_close("p4k.pusht_zoom_se", pusht["zoom_4k_h75_se"], p4k_by_role["primary_pusht"]["zoom_v2_4k_se_pct"])
    _assert_close("p4k.tworoom_heldout_sh_3s_mean", tworoom["fresh_sh_k8_4k_3seed_mean"], p4k_by_role["primary_tworoom"]["sh_reimpl_k8_4k_3seed_mean_pct"])
    _assert_close("p4k.tworoom_heldout_sh_3s_se", tworoom["fresh_sh_k8_4k_3seed_se"], p4k_by_role["primary_tworoom"]["sh_reimpl_k8_4k_3seed_se_pct"])
    _assert_close("p4k.tworoom_heldout_zoom_se", tworoom["fresh_zoom_4k_se"], p4k_by_role["primary_tworoom"]["zoom_v2_4k_se_pct"])
    _assert_close("p4k.tworoom_dev_sh_3s_mean", tworoom["sh_k8_4k_3seed_mean"], p4k_by_role["diagnostic_tworoom_dev"]["sh_reimpl_k8_4k_3seed_mean_pct"])
    _assert_close("p4k.tworoom_dev_sh_3s_se", tworoom["sh_k8_4k_3seed_se"], p4k_by_role["diagnostic_tworoom_dev"]["sh_reimpl_k8_4k_3seed_se_pct"])
    _assert_close("p4k.tworoom_dev_zoom_se", tworoom["zoom_4k_h75_se"], p4k_by_role["diagnostic_tworoom_dev"]["zoom_v2_4k_se_pct"])
    _assert_close("optA.cube_k8_noveto_rh1", cube["sh_k8_noveto_rh1"]["mean"],
                  vf["benchmarks"]["cube"]["arms"]["ShortHops_Adapt_k8_NoVeto_RH1"]["mean_success_pct"])
    _assert_close("optA.cube_parity_sh_rh1", cube["sh_k8_noveto_rh1"]["mean"],
                  vf["summary_tables"]["cube_replan_parity_table"]["ShortHops_Adapt_k8_NoVeto"]["RH1"]["mean"])
    _assert_close("optA.antmaze_k8_h4_noveto", antmaze["sh_k8_h4_noveto"]["mean"],
                  vf["benchmarks"]["antmaze"]["arms"]["ShortHops_Adapt_k8_h4m2_1PassNoVeto"]["mean_success_pct"])
    print("[audit] ALL 48 key metrics verified against paper/verified_facts.json v2.4-multiseed-bootstrap (max diff <= 0.02 pp)!")

    return {
        "pusht": pusht,
        "tworoom": tworoom,
        "antmaze": antmaze,
        "cube": cube,
        "fourroom": fourroom,
    }


# =============================================================================
# FIGURE 1: Method Overview (DyT / ZLab Pure-Black Academic Diagram)
# =============================================================================
def build_fig1(M: dict[str, Any]) -> None:
    """3-panel academic diagram following ZLab style: thin pure-black borders,
    sharp black arrows, DyT dark-bg/white-text accent boxes, normal weight text,
    zero webpage cards, zero ALL-CAPS."""
    flat_l2 = M["fourroom"]["flat_l2"]["mean"]
    flat_qm = M["fourroom"]["flat_qm"]["mean"]
    zoom_qm = M["fourroom"]["zoom_qm"]["mean"]
    delta_flat = flat_qm - flat_l2

    flow_deltas = [
        M["pusht"]["flow_h75"] - M["pusht"]["mse_h75"],
        M["tworoom"]["flow_h75"] - M["tworoom"]["mse_h75"],
        M["antmaze"]["zoom_v2"]["mean"] - M["antmaze"]["zoom_mse"]["mean"],
        M["cube"]["zoom_rh2"]["mean"] - M["cube"]["zoom_mse"]["mean"],
    ]
    min_fd, max_fd = min(flow_deltas), max(flow_deltas)

    fig = plt.figure(figsize=(11.2, 4.35))
    fig.patch.set_facecolor(C["white"])

    # Three symmetrically spaced panels with clean whitespace between them (zero outer gray cards!)
    ax_a = fig.add_axes([0.005, 0.01, 0.316, 0.96])
    ax_b = fig.add_axes([0.343, 0.01, 0.314, 0.96])
    ax_c = fig.add_axes([0.679, 0.01, 0.316, 0.96])

    for ax in (ax_a, ax_b, ax_c):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    # -------------------------------------------------------------------------
    # PANEL (a): Lazy recursive bisection stack
    # -------------------------------------------------------------------------
    ax_a.text(5.0, 9.72, "(a) Lazy recursive bisection", fontsize=11.5, color=C["black"], ha="center", va="top")

    # Crisp pure-black bordered arena (sharp rectangle!)
    ax_a.add_patch(Rectangle((0.15, 2.75), 9.70, 6.25, facecolor="#FAFAFA", edgecolor=C["black"], lw=0.95, zorder=1))

    # Central dark wall (DyT-style dark box + white text)
    ax_a.add_patch(Rectangle((4.62, 2.85), 0.76, 3.80, facecolor=C["dark_box"], edgecolor=C["black"], lw=0.9, zorder=3))
    ax_a.text(5.00, 4.75, "Wall", fontsize=9.8, color=C["white"], ha="center", va="center", rotation=90, zorder=4)
    ax_a.text(5.00, 6.95, "Doorway", fontsize=9.2, color=C["black"], ha="center", va="center", zorder=4)

    z_cur = (1.28, 4.65)
    z_goal = (8.68, 4.65)
    z_mid1 = (6.88, 7.66)
    z_mid2 = (4.35, 7.70)

    # Flat MPC failure (dashed red arrow into wall + red X)
    ax_a.annotate(
        "", xy=(4.56, 4.65), xytext=(1.70, 4.65),
        arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=1.6, ls="--", mutation_scale=12),
        zorder=4,
    )
    ax_a.scatter([4.56], [4.65], marker="X", s=105, color=C["red"], edgecolor=C["black"], lw=0.7, zorder=6)
    ax_a.text(
        3.08, 3.30, "Flat L2: wall trap", fontsize=9.1, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.18", facecolor=C["red_bg"], edgecolor=C["black"], lw=0.75),
        zorder=7,
    )

    # Coarse far-future arc (dashed black/emerald)
    ax_a.add_patch(FancyArrowPatch(
        z_mid1, z_goal, connectionstyle="arc3,rad=-0.24",
        arrowstyle="-|>", mutation_scale=12,
        color=C["black"], lw=1.3, ls="--", zorder=4,
    ))
    ax_a.text(
        8.28, 6.65, "Coarse\n(unsplit)", fontsize=9.0, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.18", facecolor=C["white"], edgecolor=C["black"], lw=0.7),
        zorder=7,
    )

    # Intermediate link z_mid2 -> z_mid1
    ax_a.add_patch(FancyArrowPatch(
        z_mid2, z_mid1, connectionstyle="arc3,rad=-0.15",
        arrowstyle="-|>", mutation_scale=12,
        color=C["black"], lw=1.3, ls=":", zorder=4,
    ))

    # Immediate active segment z_cur -> z_mid2 (bold emerald)
    ax_a.add_patch(FancyArrowPatch(
        z_cur, z_mid2, connectionstyle="arc3,rad=-0.20",
        arrowstyle="-|>", mutation_scale=14,
        color=C["zoom"], lw=2.6, zorder=5,
    ))
    ax_a.text(
        2.05, 7.05, "Local MPC\n(H ≤ 5)", fontsize=9.2, color=C["white"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.22", facecolor=C["zoom"], edgecolor=C["black"], lw=0.8),
        zorder=7,
    )

    # Nodes with pure-black outlines & crisp labels
    node_specs = [
        (z_cur, C["dark_box"], C["black"], 0.30, r"$z_{\mathrm{cur}}$", (0.0, -0.68)),
        (z_goal, C["gold"], C["black"], 0.31, r"$z_{\mathrm{goal}}$", (0.0, -0.68)),
        (z_mid1, C["white"], C["black"], 0.27, r"$z_{\mathrm{mid},1}$ (split 1)", (0.48, 0.72)),
        (z_mid2, C["zoom"], C["black"], 0.30, r"$z_{\mathrm{mid},2}$ (split 2)", (-0.42, 0.72)),
    ]
    for pt, fc, ec, rad, lbl, (dx, dy) in node_specs:
        ax_a.add_patch(Circle(pt, rad, facecolor=fc, edgecolor=ec, lw=1.2, zorder=6))
        ax_a.text(pt[0] + dx, pt[1] + dy, lbl, fontsize=9.6, color=C["black"], ha="center", va="center", zorder=8)

    # Bottom persistent stack row (sharp DyT-style rectangles, text fitting boxes, thin pure-black arrows)
    chips = [
        (0.15, r"$z_{\mathrm{mid},2}$ (active)", C["zoom"], C["white"]),
        (3.65, r"$z_{\mathrm{mid},1}$ (coarse)", C["zoom_bg"], C["black"]),
        (7.15, r"$z_{\mathrm{goal}}$ (future)", C["shorthops_bg"], C["black"]),
    ]
    cw_chip, ch_chip = 2.70, 1.18
    for cx, txt, fc, tc in chips:
        ax_a.add_patch(Rectangle((cx, 0.96), cw_chip, ch_chip, facecolor=fc, edgecolor=C["black"], lw=0.95, zorder=3))
        ax_a.text(cx + cw_chip / 2, 1.55, txt, fontsize=9.3, color=tc, ha="center", va="center", zorder=4)

    # Short crisp pure-black arrows filling the exact gap between stack boxes
    for x0, x1 in [(2.87, 3.63), (6.37, 7.13)]:
        ax_a.annotate("", xy=(x1, 1.55), xytext=(x0, 1.55),
                      arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=1.2, mutation_scale=11), zorder=5)

    ax_a.text(
        5.0, 0.35,
        r"Split if $d_\theta(z_{\mathrm{cur}}, z_{\mathrm{top}}) > h_{\max}$; pop when close (0 graph)",
        fontsize=9.1, color=C["black"], ha="center", va="center", zorder=4,
    )

    # -------------------------------------------------------------------------
    # PANEL (b): Multimodal flow vs. deterministic MSE
    # -------------------------------------------------------------------------
    ax_b.text(5.0, 9.72, "(b) Multimodal flow vs. MSE", fontsize=11.5, color=C["black"], ha="center", va="top")

    ax_b.add_patch(Rectangle((0.15, 2.75), 9.70, 6.25, facecolor="#FAFAFA", edgecolor=C["black"], lw=0.95, zorder=1))

    # Symmetric upper & lower valid corridors
    xs = np.linspace(1.3, 8.7, 80)
    y_upper = 5.88 + 1.95 * np.sin(np.pi * (xs - 1.3) / 7.4)
    y_lower = 5.88 - 1.95 * np.sin(np.pi * (xs - 1.3) / 7.4)
    ax_b.plot(xs, y_upper, color="#b8e3d3", lw=14, solid_capstyle="round", zorder=2)
    ax_b.plot(xs, y_lower, color="#b8e3d3", lw=14, solid_capstyle="round", zorder=2)
    ax_b.plot(xs, y_upper, color=C["zoom"], lw=1.1, ls="--", zorder=3)
    ax_b.plot(xs, y_lower, color=C["zoom"], lw=1.0, ls=":", zorder=3)

    # Central dark obstacle box (DyT dark bg + white text + crisp red MSE X)
    ax_b.add_patch(Rectangle((2.82, 4.62), 4.36, 2.52, facecolor=C["dark_box"], edgecolor=C["black"], lw=0.95, zorder=4))
    ax_b.text(5.0, 6.74, "Infeasible obstacle", fontsize=9.2, color=C["white"], ha="center", va="center", zorder=5)
    ax_b.scatter([5.0], [6.00], marker="X", s=165, color=C["red"], edgecolor=C["white"], lw=1.0, zorder=7)
    ax_b.text(
        5.0, 5.10, "MSE averages into wall", fontsize=9.0, color=C["white"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.16", facecolor=C["red"], edgecolor=C["white"], lw=0.7),
        zorder=7,
    )

    # K = 8 Flow samples on valid upper & lower routes
    flow_upper = [(4.28, 7.72), (4.85, 7.83), (5.42, 7.76), (5.88, 7.56)]
    flow_lower = [(4.25, 4.06), (4.85, 3.93), (5.40, 3.98), (5.86, 4.18)]
    for fx, fy in flow_upper + flow_lower:
        ax_b.scatter([fx], [fy], s=48, color=C["zoom"], edgecolor=C["black"], lw=0.8, zorder=6)

    # Selected best midpoint star
    ax_b.scatter([4.85], [7.83], marker="*", s=240, color=C["gold"], edgecolor=C["black"], lw=0.9, zorder=8)
    ax_b.text(
        5.0, 8.54, r"Flow samples ($K=8$), selected $z^*_{\mathrm{mid}}$",
        fontsize=9.4, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.18", facecolor=C["zoom_bg"], edgecolor=C["black"], lw=0.75),
        zorder=8,
    )
    ax_b.text(5.0, 3.22, "Valid lower corridor", fontsize=9.2, color=C["black"], ha="center", va="center", zorder=6)

    for pt, lbl in [((1.22, 5.88), r"$z_a$"), ((8.78, 5.88), r"$z_b$")]:
        ax_b.add_patch(Circle(pt, 0.30, facecolor=C["dark_box"], edgecolor=C["black"], lw=1.1, zorder=7))
        ax_b.text(pt[0], pt[1] - 0.72, lbl, fontsize=10.2, color=C["black"], ha="center", va="center", zorder=8)

    # Bottom crisp equation box (sharp pure-black border, clean padding on all 4 sides)
    ax_b.add_patch(Rectangle((0.15, 0.96), 9.70, 1.32, facecolor=C["white"], edgecolor=C["black"], lw=0.95, zorder=3))
    ax_b.text(
        5.0, 1.62,
        r"$z^*_{\mathrm{mid}}=\arg\min_z\,[d_\theta(z_a,z)+d_\theta(z,z_b)+\lambda|d_\theta(z_a,z)-d_\theta(z,z_b)|]$",
        fontsize=7.95, color=C["black"], ha="center", va="center", zorder=4,
    )
    ax_b.text(
        5.0, 0.35,
        f"Asymmetric $d_\\theta$: +{min_fd:.1f} to +{max_fd:.1f} pp over MSE on non-ceiling tasks",
        fontsize=9.1, color=C["black"], ha="center", va="center", zorder=4,
    )

    # -------------------------------------------------------------------------
    # PANEL (c): Zero-retraining QM-Cost distractor filter
    # -------------------------------------------------------------------------
    ax_c.text(5.0, 9.72, "(c) Zero-retraining QM-Cost", fontsize=11.5, color=C["black"], ha="center", va="top")

    def draw_mini_fourroom(ax: plt.Axes, x0: float, y0: float, size: float, qm_mode: bool) -> None:
        ax.add_patch(Rectangle((x0, y0), size, size, facecolor=C["white"], edgecolor=C["black"], lw=1.0, zorder=3))
        mx, my = x0 + size * 0.5, y0 + size * 0.5
        gap = size * 0.16
        ax.plot([mx, mx], [y0, my - gap], color=C["black"], lw=1.5, zorder=4)
        ax.plot([mx, mx], [my + gap, y0 + size], color=C["black"], lw=1.5, zorder=4)
        ax.plot([x0, mx - gap], [my, my], color=C["black"], lw=1.5, zorder=4)
        ax.plot([mx + gap, x0 + size], [my, my], color=C["black"], lw=1.5, zorder=4)

        ag = (x0 + size * 0.24, y0 + size * 0.24)
        gl = (x0 + size * 0.76, y0 + size * 0.76)
        ax.scatter([ag[0]], [ag[1]], s=48, color=C["red"], edgecolor=C["black"], lw=0.6, zorder=6)
        ax.scatter([gl[0]], [gl[1]], marker="*", s=90, color=C["gold"], edgecolor=C["black"], lw=0.5, zorder=6)

        d_prev = (x0 + size * 0.22, y0 + size * 0.78)
        d_now = (x0 + size * 0.78, y0 + size * 0.22)
        if not qm_mode:
            ax.scatter([d_prev[0]], [d_prev[1]], s=36, facecolor=C["white"], edgecolor=C["blue"], lw=1.0, ls="--", zorder=5)
            ax.scatter([d_now[0]], [d_now[1]], s=48, color=C["blue"], edgecolor=C["black"], lw=0.6, zorder=6)
            ax.annotate("", xy=(d_now[0] - 0.12, d_now[1] + 0.12), xytext=(d_prev[0] + 0.12, d_prev[1] - 0.12),
                        arrowprops=dict(arrowstyle="-|>", color=C["blue"], lw=0.9, ls=":", mutation_scale=8), zorder=5)
            ax.annotate("", xy=(d_now[0] - 0.18, d_now[1] + 0.02), xytext=(ag[0] + 0.14, ag[1]),
                        arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=1.9, mutation_scale=11), zorder=7)
        else:
            ax.scatter([d_now[0]], [d_now[1]], s=40, color=C["blue"], alpha=0.25, zorder=5)
            ax.scatter([d_now[0]], [d_now[1]], marker="x", s=34, color=C["black"], lw=1.1, zorder=6)
            ax.annotate("", xy=(gl[0] - 0.14, gl[1] - 0.12), xytext=(ag[0] + 0.10, ag[1] + 0.10),
                        arrowprops=dict(arrowstyle="-|>", color=C["zoom"], lw=2.1,
                                        connectionstyle="arc3,rad=-0.28", mutation_scale=12), zorder=7)

    # Top box: Standard L2 (sharp pure-black border, soft blush tint)
    ax_c.add_patch(Rectangle((0.15, 5.42), 9.70, 3.58, facecolor=C["red_bg"], edgecolor=C["black"], lw=0.95, zorder=1))
    ax_c.text(0.42, 8.64, r"Standard $L_2$: $\|z_{\mathrm{pred}}(a) - z_{\mathrm{sub}}\|_2^2$",
              fontsize=9.8, color=C["black"], va="center", zorder=3)
    draw_mini_fourroom(ax_c, 0.45, 5.72, 2.38, qm_mode=False)
    ax_c.text(3.25, 7.64, "• 1 distractor teleports", fontsize=9.3, color=C["black"], va="center", zorder=3)
    ax_c.text(3.25, 6.94, "• L2 pulls MPC off course", fontsize=9.3, color=C["black"], va="center", zorder=3)
    # DyT dark stat box
    ax_c.add_patch(Rectangle((3.25, 5.74), 6.25, 0.80, facecolor=C["red"], edgecolor=C["black"], lw=0.85, zorder=3))
    ax_c.text(6.375, 6.14, f"FourRoom Flat: {flat_l2:.1f}%", fontsize=9.8, color=C["white"], ha="center", va="center", zorder=4)

    # Pure-black sharp downward arrow filling exact gap between boxes (y=4.54..5.42)
    ax_c.annotate(
        "", xy=(5.0, 4.56), xytext=(5.0, 5.40),
        arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=1.4, mutation_scale=12), zorder=5,
    )
    ax_c.text(5.32, 4.98, "Swap loss only (0 retrain)", fontsize=9.2, color=C["black"], ha="left", va="center", zorder=5)

    # Bottom box: Differentiable QM-Cost (sharp pure-black border, soft mint tint)
    ax_c.add_patch(Rectangle((0.15, 0.96), 9.70, 3.58, facecolor=C["zoom_bg"], edgecolor=C["black"], lw=0.95, zorder=1))
    ax_c.text(0.42, 4.18, r"QM-Cost: $d_\theta(z_{\mathrm{pred}}(a),\, z_{\mathrm{sub}})^2$",
              fontsize=9.8, color=C["black"], va="center", zorder=3)
    draw_mini_fourroom(ax_c, 0.45, 1.26, 2.38, qm_mode=True)
    ax_c.text(3.25, 3.18, r"• $d_\theta$ tracks controllable steps", fontsize=9.3, color=C["black"], va="center", zorder=3)
    ax_c.text(3.25, 2.48, "• Teleports yield ≈ 0 gradient", fontsize=9.3, color=C["black"], va="center", zorder=3)
    ax_c.add_patch(Rectangle((3.25, 1.28), 6.25, 0.80, facecolor=C["zoom"], edgecolor=C["black"], lw=0.85, zorder=3))
    ax_c.text(6.375, 1.68, f"Flat: {flat_qm:.1f}% (+{delta_flat:.1f}) | Zoom: {zoom_qm:.0f}%",
              fontsize=9.4, color=C["white"], ha="center", va="center", zorder=4)

    ax_c.text(
        5.0, 0.35,
        "Regime law: QM-Cost with distractors; L2 for precision",
        fontsize=9.0, color=C["black"], ha="center", va="center", zorder=4,
    )

    save_figure(fig, "fig1_method_overview")


# =============================================================================
# FIGURE 2: Master 5-Benchmark Sweep (ZLab Sharp Bars, Pure Black, Zero Footnote)
# =============================================================================
def build_fig2(M: dict[str, Any]) -> None:
    """Master 5-benchmark sweep in clean ZLab academic style (strongest ShortHops variant per benchmark)."""
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    fig.subplots_adjust(top=0.83, bottom=0.14, left=0.075, right=0.995)

    groups = [
        {
            "name": "Push-T\n(h=75, 4k)",
            "bars": [
                ("flat", M["pusht"]["flat_h75"], None),
                ("sh", M["pusht"]["sh_k8_4k_3seed_mean"], M["pusht"]["sh_k8_4k_3seed_se"]),
                ("zoom", M["pusht"]["zoom_4k_h75_mean"], M["pusht"]["zoom_4k_h75_se"]),
            ],
            "pub_hjepa": None,
            "badge": f"+{M['pusht']['zoom_4k_h75_mean'] - M['pusht']['sh_k8_4k_3seed_mean']:.1f} pp",
        },
        {
            "name": "TwoRoom\n(held-out, 4k)",
            "bars": [
                ("flat", M["tworoom"]["fresh_flat_h75"], None),
                ("sh", M["tworoom"]["fresh_sh_k8_4k_3seed_mean"], M["tworoom"]["fresh_sh_k8_4k_3seed_se"]),
                ("zoom", M["tworoom"]["fresh_zoom_4k_mean"], M["tworoom"]["fresh_zoom_4k_se"]),
            ],
            "pub_hjepa": None,
            "badge": f"+{M['tworoom']['fresh_zoom_4k_mean'] - M['tworoom']['fresh_sh_k8_4k_3seed_mean']:.1f} pp",
        },
        {
            "name": "Visual\nAntMaze",
            "bars": [
                ("flat", M["antmaze"]["flat"]["mean"], M["antmaze"]["flat"]["se"]),
                ("sh", M["antmaze"]["sh_noveto"]["mean"], M["antmaze"]["sh_noveto"]["se"]),
                ("hjepa", M["antmaze"]["hjepa3"]["mean"], M["antmaze"]["hjepa3"]["se"]),
                ("zoom", M["antmaze"]["zoom_v2"]["mean"], M["antmaze"]["zoom_v2"]["se"]),
            ],
            "pub_hjepa": M["antmaze"]["published_hjepa3"]["mean"],
            "badge": "0-graph (tie)",
        },
        {
            "name": "OGBench-\nCube",
            "bars": [
                ("flat", M["cube"]["flat_rh2"]["mean"], M["cube"]["flat_rh2"]["se"]),
                ("sh", M["cube"]["sh_k8_noveto"]["mean"], M["cube"]["sh_k8_noveto"]["se"]),
                ("hjepa", M["cube"]["hjepa4_rh2"]["mean"], M["cube"]["hjepa4_rh2"]["se"]),
                ("zoom", M["cube"]["zoom_rh2"]["mean"], M["cube"]["zoom_rh2"]["se"]),
                ("zoom_rh1", M["cube"]["zoom_rh1"]["mean"], M["cube"]["zoom_rh1"]["se"]),
            ],
            "pub_hjepa": M["cube"]["published_hjepa4"]["mean"],
            "badge": f"+{M['cube']['zoom_rh2']['mean'] - M['cube']['sh_k8_noveto']['mean']:.1f} pp",
        },
        {
            "name": "FourRoom\n(1 distractor)",
            "bars": [
                ("flat", M["fourroom"]["flat_l2"]["mean"], M["fourroom"]["flat_l2"]["se"]),
                ("sh", M["fourroom"]["sh_k8_trueveto"]["mean"], M["fourroom"]["sh_k8_trueveto"]["se"]),
                ("hjepa", M["fourroom"]["hjepa3"]["mean"], M["fourroom"]["hjepa3"]["se"]),
                ("zoom", M["fourroom"]["zoom_qm"]["mean"], M["fourroom"]["zoom_qm"]["se"]),
            ],
            "pub_hjepa": M["fourroom"]["published_hjepa3"]["mean"],
            "badge": "150/150 (0-graph)",
        },
    ]

    color_map = {
        "flat": C["flat"],
        "sh": C["shorthops"],
        "hjepa": C["hjepa"],
        "zoom": C["zoom"],
        "zoom_rh1": C["zoom_dark"],
    }

    centers = [0.0, 0.96, 2.08, 3.38, 4.64]
    bar_w = 0.195
    band_edges = [-0.46, 0.48, 1.44, 2.68, 4.04, 5.20]
    for i in range(5):
        if i % 2 == 1:
            ax.axvspan(band_edges[i], band_edges[i + 1], color="#F5F6F8", zorder=0)

    ax.yaxis.grid(True, color=C["grid"], linestyle="--", linewidth=0.75, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)

    for g_idx, g in enumerate(groups):
        cx = centers[g_idx]
        n_b = len(g["bars"])
        offsets = (np.arange(n_b) - (n_b - 1) / 2.0) * (bar_w + 0.022)

        for b_idx, (mkey, val, se) in enumerate(g["bars"]):
            bx = cx + offsets[b_idx]
            ax.bar(
                bx, val, width=bar_w,
                color=color_map[mkey], edgecolor=C["black"], linewidth=0.7, zorder=3,
            )

            if se is not None and se > 0.0:
                ax.errorbar(
                    bx, val, yerr=se, fmt="none",
                    ecolor=C["black"], elinewidth=1.05, capsize=2.8, capthick=1.0, zorder=5,
                )

            is_hjepa_with_pub = (mkey == "hjepa" and g["pub_hjepa"] is not None)
            if is_hjepa_with_pub:
                ax.text(bx, val - 8.0, f"{val:.1f}", fontsize=9.2, color=C["white"],
                        ha="center", va="center", zorder=6)
                pub_v = g["pub_hjepa"]
                ax.scatter([bx], [pub_v], marker="D", s=54,
                           facecolor=C["white"], edgecolor=C["hjepa"], linewidth=1.8, zorder=8)
                if g_idx in (2, 3):
                    ax.text(bx, pub_v + 3.5, f"{pub_v:.1f}", fontsize=8.8, color=C["hjepa"],
                            ha="center", va="bottom", zorder=9)
                else:
                    ax.text(bx, max(val + (se or 0), pub_v) + 2.4, f"{pub_v:.1f}", fontsize=8.8,
                            color=C["hjepa"], ha="center", va="bottom", zorder=9)
            else:
                y_lbl = val + (se if se is not None else 0.0) + 2.0
                ax.text(bx, y_lbl, f"{val:.1f}", fontsize=9.4,
                        fontweight="bold" if mkey in ("zoom", "zoom_rh1") else "normal",
                        color=C["black"], ha="center", va="bottom", zorder=6)

            # Crisp white inside-bar tags for Cube RH=2/RH=1 (SH-Adapt + Zoom) and FourRoom QM-Cost
            if g_idx == 3 and mkey in ("sh", "zoom"):
                ax.text(bx, 10.0, "RH=2", fontsize=8.8, color=C["white"],
                        ha="center", va="bottom", rotation=90, zorder=7)
            elif g_idx == 3 and mkey == "zoom_rh1":
                ax.text(bx, 10.0, "RH=1", fontsize=8.8, color=C["white"],
                        ha="center", va="bottom", rotation=90, zorder=7)
            elif g_idx == 4 and mkey == "zoom":
                ax.text(bx, 10.0, "QM", fontsize=8.8, color=C["white"],
                        ha="center", va="bottom", rotation=90, zorder=7)

        # Crisp sharp-bordered summary badge at top of each benchmark group
        ax.text(
            cx, 114.0, g["badge"],
            fontsize=9.6, color=C["black"], ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.25", facecolor=C["zoom_bg"], edgecolor=C["black"], lw=0.8),
            zorder=9,
        )

    ax.set_xlim(band_edges[0], band_edges[-1])
    ax.set_ylim(0, 124)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Task Success Rate (%)", fontsize=11.5)
    ax.set_xticks(centers)
    ax.set_xticklabels([g["name"] for g in groups], fontsize=10.5)
    ax.tick_params(axis="x", length=0, pad=6)
    _despine(ax)

    # Clean 2-row pure-black legend directly above plot (zero title banner, zero bottom footnote!)
    legend_handles = [
        mpatches.Patch(facecolor=C["flat"], edgecolor=C["black"], lw=0.7, label="Flat LeWM"),
        mpatches.Patch(facecolor=C["shorthops"], edgecolor=C["black"], lw=0.7, label="ShortHops re-impl. / Adapt (76k–500k graph)"),
        mpatches.Patch(facecolor=C["hjepa"], edgecolor=C["black"], lw=0.7, label="H-JEPA (repro)"),
        mpl.lines.Line2D([0], [0], marker="D", color="none", markerfacecolor=C["white"],
                         markeredgecolor=C["hjepa"], markeredgewidth=1.8, markersize=6.8,
                         label="H-JEPA (published)"),
        mpatches.Patch(facecolor=C["zoom"], edgecolor=C["black"], lw=0.7, label="Zoom-JEPA (ours, 0-graph)"),
        mpatches.Patch(facecolor=C["zoom_dark"], edgecolor=C["black"], lw=0.7, label="Zoom-JEPA Adaptive (Cube RH=1)"),
    ]
    ax.legend(
        handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 1.02),
        ncol=3, frameon=False, fontsize=10.0, handlelength=1.4, columnspacing=1.5, handletextpad=0.5,
    )

    save_figure(fig, "fig2_five_benchmark_sweep")


# =============================================================================
# FIGURE 3: Causal Mechanisms (Vertically Aligned 2-Panel, Pure Black, No Footnote)
# =============================================================================
def build_fig3(M: dict[str, Any]) -> None:
    """2-panel causal ablation: (a) Cube RH=2 vs RH=1 parity, (b) 5-benchmark Flow vs MSE."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.0, 4.35), gridspec_kw={"width_ratios": [1.0, 1.12]})
    fig.subplots_adjust(top=0.90, bottom=0.18, left=0.068, right=0.992, wspace=0.34)

    # -------------------------------------------------------------------------
    # PANEL (a): Cube Replanning-Frequency Parity (RH=2 vs. RH=1)
    # -------------------------------------------------------------------------
    ax_a.set_title("(a) Cube replanning parity (RH=2 vs. RH=1)", fontsize=11.5, color=C["black"], pad=10)
    ax_a.yaxis.grid(True, color=C["grid"], ls="--", lw=0.75, alpha=0.65, zorder=0)
    ax_a.set_axisbelow(True)

    c = M["cube"]
    groups_a = [
        ("Flat\nLeWM", (c["flat_rh2"], "RH=2", C["flat_light"], C["black"]),
         (c["flat_rh1"], "RH=1", C["flat_dark"], C["white"])),
        ("SH-Adapt\n(k=8 NV)", (c["sh_k8_noveto"], "RH=2", C["shorthops_light"], C["black"]),
         (c["sh_k8_noveto_rh1"], "RH=1", C["shorthops"], C["white"])),
        ("H-JEPA-4\n(4-level)", (c["hjepa4_rh2"], "RH=2", C["hjepa_light"], C["black"]),
         (c["hjepa4_rh1"], "RH=1", C["hjepa"], C["white"])),
        ("Zoom-JEPA\n(0-graph)", (c["zoom_rh2"], "RH=2", C["zoom_light"], C["black"]),
         (c["zoom_rh1"], "RH=1", C["zoom"], C["white"])),
    ]

    xs = np.arange(len(groups_a))
    w = 0.37

    pub_c = c["published_hjepa4"]["mean"]
    ax_a.axhline(pub_c, color=C["hjepa"], lw=1.15, ls="--", zorder=2)
    ax_a.text(-0.46, pub_c + 1.8, f"Pub. H-JEPA-4 ({pub_c:.1f}%)",
              fontsize=9.0, color=C["hjepa"], ha="left", va="bottom")

    for i, (lbl, b_left, b_right) in enumerate(groups_a):
        for side, (m, tag, col, in_tc) in enumerate((b_left, b_right)):
            bx = i + (-w / 2 - 0.015 if side == 0 else w / 2 + 0.015)
            ax_a.bar(bx, m["mean"], width=w, color=col, edgecolor=C["black"], lw=0.75, zorder=3)
            ax_a.errorbar(bx, m["mean"], yerr=m["se"], fmt="none", ecolor=C["black"],
                          elinewidth=1.05, capsize=2.6, capthick=1.0, zorder=5)
            if i == 1 and side == 0:
                # Keep 53.3 cleanly inside light-terracotta bar, well clear of the 62.7% dashed line
                ax_a.text(bx, m["mean"] - 7.5, f"{m['mean']:.1f}", fontsize=9.4,
                          color=C["black"], ha="center", va="center", zorder=6)
            else:
                ax_a.text(bx, m["mean"] + m["se"] + 1.8, f"{m['mean']:.1f}",
                          fontsize=9.4, fontweight="bold" if (i == 3 and side == 1) else "normal",
                          color=C["black"], ha="center", va="bottom", zorder=6)
            ax_a.text(bx, 4.0, tag, fontsize=8.8, color=in_tc, ha="center", va="bottom", zorder=6)

    # Subtle upward gain callout on SH-Adapt RH=2 -> RH=1 (+9.3 pp)
    sh_delta = c["sh_k8_noveto_rh1"]["mean"] - c["sh_k8_noveto"]["mean"]
    ax_a.text(
        1.00, 81.5, f"+{sh_delta:.1f} pp",
        fontsize=9.2, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.20", facecolor=C["shorthops_bg"], edgecolor=C["black"], lw=0.8),
        zorder=9,
    )

    # Pure-black sharp collapse arrow on H-JEPA-4
    h_delta = c["hjepa4_rh1"]["mean"] - c["hjepa4_rh2"]["mean"]
    ax_a.annotate(
        "", xy=(2.20, c["hjepa4_rh1"]["mean"] + 10.5),
        xytext=(2.05, 64.0),
        arrowprops=dict(arrowstyle="-|>", color=C["red"], lw=1.8, connectionstyle="arc3,rad=-0.20", mutation_scale=12),
        zorder=8,
    )
    ax_a.text(
        2.10, 78.5, f"−{abs(h_delta):.1f} pp",
        fontsize=9.5, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.22", facecolor=C["red_bg"], edgecolor=C["black"], lw=0.8),
        zorder=9,
    )

    # Zoom-JEPA upward callout
    z_delta = c["zoom_rh1"]["mean"] - c["zoom_rh2"]["mean"]
    ax_a.text(
        2.95, 97.0, f"+{z_delta:.1f} pp → {c['zoom_rh1']['mean']:.1f}%",
        fontsize=9.5, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.22", facecolor=C["zoom_bg"], edgecolor=C["black"], lw=0.8),
        zorder=9,
    )

    ax_a.set_xlim(-0.55, 3.60)
    ax_a.set_ylim(0, 108)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.tick_params(axis="y", labelsize=10.5)
    ax_a.set_ylabel("Task Success Rate (%)", fontsize=11.5)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([g[0] for g in groups_a], fontsize=10.2)
    ax_a.tick_params(axis="x", length=0, pad=6)
    _despine(ax_a)

    # -------------------------------------------------------------------------
    # PANEL (b): 5-Benchmark Flow vs. Deterministic MSE Midpoint Ablation
    # -------------------------------------------------------------------------
    ax_b.set_title("(b) Flow vs. deterministic MSE midpoints", fontsize=11.5, color=C["black"], pad=10)
    ax_b.xaxis.grid(True, color=C["grid"], ls="--", lw=0.75, alpha=0.65, zorder=0)
    ax_b.set_axisbelow(True)

    rows_b = [
        ("Push-T\n(h=75, s42)", M["pusht"]["mse_h75"], 0.0, M["pusht"]["flow_h75"], 0.0,
         f"{_fmt_p(M['pusht']['flow_vs_mse_p'])}*"),
        ("TwoRoom\n(h=75, s42)", M["tworoom"]["mse_h75"], 0.0, M["tworoom"]["flow_h75"], 0.0,
         f"{_fmt_p(M['tworoom']['flow_vs_mse_p'])}"),
        ("Visual\nAntMaze", M["antmaze"]["zoom_mse"]["mean"], M["antmaze"]["zoom_mse"]["se"],
         M["antmaze"]["zoom_v2"]["mean"], M["antmaze"]["zoom_v2"]["se"],
         f"{_fmt_p(M['antmaze']['flow_vs_mse_p'])}*"),
        ("OGBench-\nCube (RH=2)", M["cube"]["zoom_mse"]["mean"], M["cube"]["zoom_mse"]["se"],
         M["cube"]["zoom_rh2"]["mean"], M["cube"]["zoom_rh2"]["se"],
         f"{_fmt_p(M['cube']['flow_vs_mse_p'])}**"),
        ("FourRoom\n(QM-Cost)", M["fourroom"]["zoom_mse"]["mean"], M["fourroom"]["zoom_mse"]["se"],
         M["fourroom"]["zoom_qm"]["mean"], M["fourroom"]["zoom_qm"]["se"],
         "ceiling"),
    ]

    ys = np.arange(len(rows_b))[::-1]
    ax_b.axvspan(104.0, 146.0, color="#F5F6F8", zorder=0)
    ax_b.axvline(104.0, color=C["black"], lw=0.85, zorder=2)
    ax_b.text(125.0, 4.50, "Gain (paired test)", fontsize=9.8, color=C["black"], ha="center", va="bottom")

    for idx, (lbl, v_mse, se_mse, v_flow, se_flow, p_str) in enumerate(rows_b):
        y = ys[idx]
        delta = v_flow - v_mse

        if se_mse > 0:
            ax_b.errorbar(v_mse, y - 0.16, xerr=se_mse, fmt="none", ecolor=C["flat_dark"],
                          elinewidth=1.0, capsize=2.4, zorder=3)
        if se_flow > 0:
            ax_b.errorbar(v_flow, y + 0.16, xerr=se_flow, fmt="none", ecolor=C["zoom"],
                          elinewidth=1.0, capsize=2.4, zorder=3)

        if delta > 2.0:
            ax_b.annotate(
                "", xy=(v_flow - 1.6, y), xytext=(v_mse + 1.6, y),
                arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=1.6, mutation_scale=12),
                zorder=4,
            )

        ax_b.scatter([v_mse], [y], s=74, color=C["flat"], edgecolor=C["black"], lw=0.9, zorder=6)
        ax_b.scatter([v_flow], [y], s=84, color=C["zoom"], edgecolor=C["black"], lw=0.9, zorder=7)

        if idx < 4:
            ax_b.text(v_mse - 2.0, y, f"{v_mse:.1f}", fontsize=9.3, color=C["black"], ha="right", va="center", zorder=8)
            ax_b.text(v_flow + 2.0, y, f"{v_flow:.1f}", fontsize=9.5, fontweight="bold", color=C["black"], ha="left", va="center", zorder=8)
        else:
            ax_b.text(v_mse - 2.2, y, f"{v_mse:.1f}", fontsize=9.2, color=C["black"], ha="right", va="center", zorder=8)
            ax_b.text(v_flow - 0.8, y + 0.28, f"{v_flow:.1f}", fontsize=9.4, fontweight="bold", color=C["black"], ha="center", va="bottom", zorder=8)

        # Clean right-hand gain & p-value readout
        ax_b.text(
            113.5, y, f"+{delta:.1f} pp", fontsize=9.4,
            fontweight="bold" if delta >= 5.0 else "normal",
            color=C["zoom_dark"] if delta >= 5.0 else C["black"],
            ha="center", va="center", zorder=8,
        )
        ax_b.text(134.5, y, p_str, fontsize=9.2, color=C["black"], ha="center", va="center", zorder=8)

    leg_b = [
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=C["flat"],
                         markeredgecolor=C["black"], markeredgewidth=0.9, markersize=7.5, label="Deterministic MSE"),
        mpl.lines.Line2D([0], [0], marker="o", color="none", markerfacecolor=C["zoom"],
                         markeredgecolor=C["black"], markeredgewidth=0.9, markersize=7.8, label="Multimodal Flow (ours)"),
    ]
    ax_b.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.35, -0.17),
                ncol=2, frameon=False, fontsize=10.0, handletextpad=0.4, columnspacing=1.2)

    ax_b.set_xlim(48, 146)
    ax_b.set_ylim(-0.60, 4.82)
    ax_b.set_xticks([50, 60, 70, 80, 90, 100])
    ax_b.tick_params(axis="x", labelsize=10.5)
    ax_b.set_xlabel("Task Success Rate (%)", fontsize=11.5, labelpad=4)
    ax_b.set_yticks(ys)
    ax_b.set_yticklabels([r[0] for r in rows_b], fontsize=10.0)
    ax_b.tick_params(axis="y", length=0, pad=6)
    _despine(ax_b)

    save_figure(fig, "fig3_causal_mechanisms")


# =============================================================================
# FIGURE 4: Differentiable QM-Cost Regime Law (WorldBench Heatmap + Diverging Bars)
# =============================================================================
def build_fig4(M: dict[str, Any]) -> None:
    """2-panel QM-Cost discovery: (a) WorldBench red-yellow-green 2x2 heatmap, (b) diverging regime boundary."""
    fig = plt.figure(figsize=(11.0, 4.25))
    fig.patch.set_facecolor(C["white"])

    # Symmetrically aligned panels: BOTH top edges sit at y=0.90 so titles align to the sub-pixel!
    ax_a = fig.add_axes([0.005, 0.08, 0.440, 0.82])
    ax_b = fig.add_axes([0.585, 0.14, 0.408, 0.76])

    # -------------------------------------------------------------------------
    # PANEL (a): FourRoom 2x2 Factorial Heatmap (WorldBench Fig 8 red-yellow-green)
    # -------------------------------------------------------------------------
    ax_a.set_xlim(0, 10.4)
    ax_a.set_ylim(0, 10.0)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.set_title("(a) FourRoom 2×2 factorial (0 retraining)", fontsize=11.5, color=C["black"], pad=10)

    fr = M["fourroom"]
    ax_a.text(3.92, 9.45, "Standard L2", fontsize=10.5, color=C["black"], ha="center", va="center")
    ax_a.text(8.38, 9.45, "QM-Cost", fontsize=10.5, color=C["black"], ha="center", va="center")
    ax_a.text(1.06, 7.10, "Flat LeWM\n(H=23)", fontsize=10.3, color=C["black"], ha="center", va="center")
    ax_a.text(1.06, 3.30, "Zoom-JEPA\n(H=4, ours)", fontsize=10.3, color=C["black"], ha="center", va="center")

    cw, ch = 3.12, 3.25
    cells = [
        (2.36, 5.48, fr["flat_l2"], C["hm_red"], C["black"]),
        (6.82, 5.48, fr["flat_qm"], C["hm_green_lt"], C["black"]),
        (2.36, 1.68, fr["zoom_l2"], C["hm_green_lt"], C["black"]),
        (6.82, 1.68, fr["zoom_qm"], C["hm_green_dk"], C["white"]),
    ]
    for x0, y0, d, fc, tc in cells:
        ax_a.add_patch(Rectangle((x0, y0), cw, ch, facecolor=fc, edgecolor=C["black"], lw=1.0, zorder=2))
        ax_a.text(x0 + cw / 2, y0 + 2.34, f"{d['mean']:.1f} ± {d['se']:.1f}%",
                  fontsize=12.0, fontweight="bold", color=tc, ha="center", va="center", zorder=4)
        ax_a.text(x0 + cw / 2, y0 + 1.44, f"{d['n_success']}/{d['n_total']} solved",
                  fontsize=9.6, color=tc, ha="center", va="center", zorder=4)
        ax_a.text(x0 + cw / 2, y0 + 0.66, f"{d['mean_steps']:.1f} st · {d['eval_wall_s']:.0f} s",
                  fontsize=9.1, color=tc, ha="center", va="center", zorder=4)

    # Pure-black sharp bridge arrow & centered callout in wide gutter (x=5.48..6.82)
    flat_delta = fr["flat_qm"]["mean"] - fr["flat_l2"]["mean"]
    ax_a.annotate(
        "", xy=(6.78, 7.10), xytext=(5.52, 7.10),
        arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=1.5, mutation_scale=12), zorder=6,
    )
    ax_a.text(
        6.15, 7.98, f"+{flat_delta:.1f} pp",
        fontsize=9.2, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.18", facecolor=C["white"], edgecolor=C["black"], lw=0.8),
        zorder=7,
    )

    speedup = fr["flat_qm"]["eval_wall_s"] / fr["zoom_qm"]["eval_wall_s"]
    step_diff = fr["flat_qm"]["mean_steps"] - fr["zoom_qm"]["mean_steps"]
    ax_a.add_patch(Rectangle((2.36, 0.25), 7.58, 0.92, facecolor=C["zoom_bg"], edgecolor=C["black"], lw=0.85, zorder=3))
    ax_a.text(
        6.15, 0.71,
        f"Zoom+QM vs. Flat+QM: {speedup:.2f}× faster, −{step_diff:.1f} steps",
        fontsize=9.6, color=C["black"], ha="center", va="center", zorder=5,
    )

    # -------------------------------------------------------------------------
    # PANEL (b): Cross-Benchmark QM-Cost minus L2Cost Delta
    # -------------------------------------------------------------------------
    ax_b.set_title("(b) QM-Cost minus L2Cost across benchmarks", fontsize=11.5, color=C["black"], pad=10)

    knn_mm = M["cube"]["knn_mm"]
    bars_b = [
        ("FourRoom Flat\n(1 distractor)", fr["flat_qm"]["mean"] - fr["flat_l2"]["mean"],
         f"{_fmt_p(fr['flat_qm_vs_l2_p'])}"),
        ("FourRoom Zoom\n(1 distractor)", fr["zoom_qm"]["mean"] - fr["zoom_l2"]["mean"],
         f"−{fr['zoom_l2']['mean_steps'] - fr['zoom_qm']['mean_steps']:.1f} steps"),
        ("Visual AntMaze\n(0 distractors)", M["antmaze"]["zoom_qm"]["mean"] - M["antmaze"]["zoom_v2"]["mean"],
         f"{_fmt_p(M['antmaze']['qm_vs_l2_p'])}"),
        (f"Cube RH=1\n({knn_mm:.1f} mm)", M["cube"]["zoom_qm_rh1"]["mean"] - M["cube"]["zoom_rh1"]["mean"],
         f"{_fmt_p(M['cube']['qm_vs_l2_rh1_p'])}"),
        (f"Cube RH=2\n({knn_mm:.1f} mm)", M["cube"]["zoom_qm_rh2"]["mean"] - M["cube"]["zoom_rh2"]["mean"],
         f"{_fmt_p(M['cube']['qm_vs_l2_rh2_p'])}"),
    ]

    yb = np.arange(len(bars_b))[::-1]
    ax_b.axvspan(-44, 0, color=C["red_bg"], zorder=0)
    ax_b.axvspan(0, 104, color=C["zoom_bg"], zorder=0)
    ax_b.axvline(0, color=C["black"], lw=1.1, zorder=3)
    ax_b.xaxis.grid(True, color=C["grid"], ls="--", lw=0.75, alpha=0.65, zorder=1)
    ax_b.set_axisbelow(True)

    ax_b.text(-22.0, 4.66, "Fine precision\n" + r"($d_\theta$ blurs pose)",
              fontsize=9.3, color=C["black"], ha="center", va="center", zorder=6)
    ax_b.text(52.0, 4.66, "Distractor regime\n" + r"($d_\theta$ strips noise)",
              fontsize=9.3, color=C["black"], ha="center", va="center", zorder=6)

    for idx, (lbl, delta, stat_s) in enumerate(bars_b):
        y = yb[idx]
        is_pos = delta >= 0
        col = C["zoom"] if is_pos else C["red"]
        ax_b.barh(y, delta, height=0.58, color=col, edgecolor=C["black"], lw=0.75, zorder=4)

        if is_pos:
            ax_b.text(delta + 2.2, y + 0.13, f"+{delta:.1f} pp", fontsize=9.8, fontweight="bold",
                      color=C["black"], ha="left", va="center", zorder=6)
            ax_b.text(delta + 2.2, y - 0.18, f"({stat_s})", fontsize=9.0,
                      color=C["black"], ha="left", va="center", zorder=6)
        else:
            ax_b.text(delta - 2.0, y, f"−{abs(delta):.1f}", fontsize=9.6, fontweight="bold",
                      color=C["black"], ha="right", va="center", zorder=6)
            ax_b.text(3.0, y, f"({stat_s})", fontsize=9.2,
                      color=C["black"], ha="left", va="center", zorder=6)

    ax_b.set_xlim(-44, 104)
    ax_b.set_ylim(-0.65, 5.18)
    ax_b.set_xticks([-40, -20, 0, 20, 40, 60, 80, 100])
    ax_b.tick_params(axis="x", labelsize=10.5)
    ax_b.set_xlabel("QM-Cost minus L2Cost (pp)", fontsize=11.5)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([b[0] for b in bars_b], fontsize=10.0)
    ax_b.tick_params(axis="y", length=0, pad=6)
    _despine(ax_b)

    save_figure(fig, "fig4_qmcost_regime_law")


# =============================================================================
# FIGURE 5: Scientific Rigor & Methodological Lessons (Vertically Aligned 2-Panel)
# =============================================================================
def build_fig5(M: dict[str, Any]) -> None:
    """2-panel methodological audit: (a) Geodesic scale compression + fresh held-out, (b) 3-way ShortHops veto audit."""
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.4, 4.5), gridspec_kw={"width_ratios": [1.08, 1.18]})
    fig.subplots_adjust(top=0.90, bottom=0.22, left=0.065, right=0.992, wspace=0.23)

    # -------------------------------------------------------------------------
    # PANEL (a): Geodesic Scale Compression, Cure & Fresh Held-Out (TwoRoom h=75)
    # -------------------------------------------------------------------------
    tr = M["tworoom"]
    ax_a.set_title("(a) Scale compression (TwoRoom Dev, 2k) & Held-Out", fontsize=10.7, color=C["black"], pad=10)
    ax_a.yaxis.grid(True, color=C["grid"], ls="--", lw=0.75, alpha=0.65, zorder=0)
    ax_a.set_axisbelow(True)

    # Soft mint background column for strictly disjoint fresh held-out confirmation (split_seed=1337)
    ax_a.axvspan(2.58, 3.72, color=C["zoom_bg"], zorder=0)
    ax_a.axvline(2.58, color=C["black"], lw=0.8, ls=":", zorder=2)

    # Re-implemented ShortHops k=8 (2k, 65%) reference line across original 2k split (zero arrow touch!)
    ax_a.plot([-0.52, 2.58], [tr["sh_k8_h75"], tr["sh_k8_h75"]], color=C["shorthops"], lw=1.35, ls="--", zorder=2)
    ax_a.annotate(
        f"ShortHops\nre-impl. 2k ({tr['sh_k8_h75']:.0f}%)",
        xy=(0.86, tr["sh_k8_h75"]), xytext=(0.86, 80.5),
        fontsize=8.3, color=C["black"], ha="center", va="center", linespacing=1.1,
        bbox=dict(boxstyle="square,pad=0.15", facecolor=C["white"], edgecolor=C["shorthops"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=C["shorthops"], lw=1.1, mutation_scale=9),
        zorder=8,
    )

    # Flat reference line (30%) cleanly labeled in open gap between Bar 1 & Bar 2
    ax_a.plot([-0.52, 2.58], [tr["flat_h75"], tr["flat_h75"]], color=C["flat_dark"], lw=1.05, ls=":", zorder=2)
    ax_a.text(1.50, tr["flat_h75"], f"Flat {tr['flat_h75']:.0f}%",
              fontsize=8.3, color=C["black"], ha="center", va="center",
              bbox=dict(boxstyle="square,pad=0.12", facecolor=C["white"], edgecolor=C["black"], lw=0.7), zorder=8)

    xa = [0.0, 1.0, 2.0, 3.15]
    vals_a = [tr["v1_25pct_h75"], tr["v1_100pct_h75"], tr["v2_100pct_h75"], tr["fresh_zoom_mean"]]
    ses_a = [None, None, None, tr["fresh_zoom_se"]]
    cols_a = [C["blue"], C["red"], C["zoom"], C["zoom_dark"]]
    lbls_a = [
        f"v1 (25%)\n$h_{{\\max}}=5.5$\n($\\bar{{d}}_\\theta={tr['qm_d_rand_25']:.2f}$)",
        f"v1 (100%)\n$h_{{\\max}}=5.5$\n($\\bar{{d}}_\\theta={tr['qm_d_rand_100']:.2f}$)",
        f"v2 (100%)\n$h_{{\\max}}={tr['h_max_eff_v2']:.2f}$\n(same weights)",
        "v2 (held-out)\nnew 100 eps\n(2k, 3-seed)",
    ]

    ax_a.bar(xa, vals_a, width=0.43, color=cols_a, edgecolor=C["black"], lw=0.8, zorder=3)
    for x, v, se in zip(xa, vals_a, ses_a):
        if se is not None and se > 0:
            ax_a.errorbar(x, v, yerr=se, fmt="none", ecolor=C["black"], elinewidth=1.05, capsize=2.8, capthick=1.0, zorder=5)
        y_t = v + (se if se is not None else 0.0) + 2.0
        ax_a.text(x, y_t, f"{v:.1f}%", fontsize=9.8,
                  fontweight="bold" if x >= 2.0 else "normal",
                  color=C["black"], ha="center", va="bottom", zorder=6)

    ax_a.text(0.0, 34, "Splits\nnormally", fontsize=8.8, color=C["white"], ha="center", va="center", zorder=6)
    ax_a.text(1.0, 16, "Under-\nsplit", fontsize=8.8, color=C["white"], ha="center", va="center", zorder=6)
    ax_a.text(2.0, 46, "0\nretrain", fontsize=8.8, color=C["white"], ha="center", va="center", zorder=6)
    ax_a.text(3.15, 46, "New\nsplit", fontsize=9.0, color=C["white"], ha="center", va="center", zorder=6)

    # Inverted scaling arrow (0 -> 1)
    inv_d = vals_a[1] - vals_a[0]
    ax_a.annotate(
        "", xy=(0.80, vals_a[1] + 9.5), xytext=(0.24, vals_a[0] - 6.0),
        arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=1.4, connectionstyle="arc3,rad=-0.22", mutation_scale=10),
        zorder=7,
    )
    ax_a.text(
        0.54, 52.5, f"−{abs(inv_d):.0f} pp", fontsize=9.0, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.18", facecolor=C["red_bg"], edgecolor=C["black"], lw=0.8), zorder=8,
    )

    # Calibration cure arrow (1 -> 2)
    cure_d = vals_a[2] - vals_a[1]
    ax_a.annotate(
        "", xy=(1.74, vals_a[2] + 3.0), xytext=(1.20, vals_a[1] + 10.0),
        arrowprops=dict(arrowstyle="-|>", color=C["black"], lw=1.5, connectionstyle="arc3,rad=-0.22", mutation_scale=11),
        zorder=7,
    )
    ax_a.text(
        1.48, 98.5, f"+{cure_d:.0f} pp (0 retrain)", fontsize=9.1, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.20", facecolor=C["zoom_bg"], edgecolor=C["black"], lw=0.8), zorder=8,
    )

    # Clean top tag for held-out confirmation
    ax_a.text(
        3.15, 98.5, "Held-out split", fontsize=9.0, color=C["black"], ha="center", va="center",
        bbox=dict(boxstyle="square,pad=0.18", facecolor=C["white"], edgecolor=C["black"], lw=0.8), zorder=8,
    )

    ax_a.set_xlim(-0.52, 3.72)
    ax_a.set_ylim(0, 110)
    ax_a.set_yticks([0, 20, 40, 60, 80, 100])
    ax_a.tick_params(axis="y", labelsize=10.5)
    ax_a.set_ylabel("Task Success Rate (%)", fontsize=11.5)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(lbls_a, fontsize=9.1)
    ax_a.tick_params(axis="x", length=0, pad=5)
    _despine(ax_a)

    # -------------------------------------------------------------------------
    # PANEL (b): Complete 3-Way ShortHops / Adapt Veto Audit Across 4 Benchmarks
    # -------------------------------------------------------------------------
    ax_b.set_title("(b) ShortHops / Adapt 3-way veto audit", fontsize=11.0, color=C["black"], pad=10)
    ax_b.yaxis.grid(True, color=C["grid"], ls="--", lw=0.75, alpha=0.65, zorder=0)
    ax_b.set_axisbelow(True)

    ant = M["antmaze"]
    cb = M["cube"]
    fr = M["fourroom"]
    pt = M["pusht"]

    # Clean matched triplets (zero k=1/k=8 mixing on FourRoom; Cube Proxy k=1 marked with '*')
    audit_groups = [
        {
            "name": "AntMaze\n(k=1, h4)",
            "proxy": (ant["sh_proxy"]["mean"], ant["sh_proxy"]["se"], False),
            "noveto": (ant["sh_noveto"]["mean"], ant["sh_noveto"]["se"]),
            "true": (ant["sh_trueveto"]["mean"], ant["sh_trueveto"]["se"]),
            "badge": "−8.0 pp",
            "bg": C["shorthops_bg"],
        },
        {
            "name": "Push-T\n(h=25, k=1)",
            "proxy": (pt["sh_proxy_h25"], None, False),
            "noveto": (pt["sh_noveto_h25"], None),
            "true": (pt["sh_trueveto_h25"], None),
            "badge": "+12.0 pp",
            "bg": C["zoom_bg"],
        },
        {
            "name": "FourRoom\n(k=1, h4)",
            "proxy": (fr["sh_proxy"]["mean"], fr["sh_proxy"]["se"], False),
            "noveto": (fr["sh_noveto"]["mean"], fr["sh_noveto"]["se"]),
            "true": (fr["sh_trueveto"]["mean"], fr["sh_trueveto"]["se"]),
            "badge": f"+{fr['sh_trueveto']['mean'] - fr['sh_noveto']['mean']:.1f} pp",
            "bg": C["zoom_bg"],
        },
        {
            "name": "OGBench-Cube\n(RH=2)",
            "proxy": (cb["sh_proxy"]["mean"], cb["sh_proxy"]["se"], True),
            "noveto": (cb["sh_k8_noveto"]["mean"], cb["sh_k8_noveto"]["se"]),
            "true": (cb["sh_k8_trueveto"]["mean"], cb["sh_k8_trueveto"]["se"]),
            "badge": f"−{abs(cb['sh_k8_trueveto']['mean'] - cb['sh_k8_noveto']['mean']):.1f} pp (91% veto)",
            "bg": C["red_bg"],
        },
    ]

    xb = [0.0, 1.10, 2.20, 3.30]
    bw = 0.275

    for idx, ag in enumerate(audit_groups):
        cx = xb[idx]
        pts = [
            (cx - bw - 0.015, ag["proxy"][0], ag["proxy"][1], C["red_light"], "///", ag["proxy"][2]),
            (cx, ag["noveto"][0], ag["noveto"][1], C["shorthops_light"], None, False),
            (cx + bw + 0.015, ag["true"][0], ag["true"][1], C["shorthops"], None, False),
        ]

        y_top_max = 0.0
        for px, val, se, fc, ht, star in pts:
            ax_b.bar(px, val, width=bw, color=fc, edgecolor=C["black"], hatch=ht, lw=0.75, zorder=3)
            if se is not None and se > 0:
                ax_b.errorbar(px, val, yerr=se, fmt="none", ecolor=C["black"],
                              elinewidth=1.0, capsize=2.5, capthick=0.95, zorder=5)
            top = val + (se if se is not None else 0.0)
            y_top_max = max(y_top_max, top)
            lbl_s = f"{val:.1f}*" if star else f"{val:.1f}"
            ax_b.text(px, top + 1.8, lbl_s, fontsize=8.9, color=C["black"], ha="center", va="bottom", zorder=6)

        badge_y = min(y_top_max + 14.0, 114.5)
        if idx == 2:
            badge_y = 114.5
        ax_b.text(
            cx, badge_y, ag["badge"],
            fontsize=9.1, color=C["black"], ha="center", va="center",
            bbox=dict(boxstyle="square,pad=0.22", facecolor=ag["bg"], edgecolor=C["black"], lw=0.8),
            zorder=8,
        )

    leg_b = [
        mpatches.Patch(facecolor=C["red_light"], edgecolor=C["black"], hatch="///", lw=0.75, label="Proxy L2 veto (bug)"),
        mpatches.Patch(facecolor=C["shorthops_light"], edgecolor=C["black"], lw=0.75, label="NoVeto"),
        mpatches.Patch(facecolor=C["shorthops"], edgecolor=C["black"], lw=0.75, label="True exact veto"),
    ]
    ax_b.legend(handles=leg_b, loc="upper center", bbox_to_anchor=(0.50, -0.18),
                ncol=3, frameon=False, fontsize=9.8, handlelength=1.4, columnspacing=1.1, handletextpad=0.45)

    ax_b.set_xlim(-0.56, 4.00)
    ax_b.set_ylim(0, 123)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.tick_params(axis="y", labelsize=10.5)
    ax_b.set_ylabel("ShortHops / Adapt Success Rate (%)", fontsize=11.0)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([ag["name"] for ag in audit_groups], fontsize=10.2)
    ax_b.tick_params(axis="x", length=0, pad=6)
    _despine(ax_b)

    save_figure(fig, "fig5_methodology_lessons")


# =============================================================================
# FIGURE 6: Qualitative Real Simulator Rollouts (WorldBench Fig 6 Soft Color Blocks)
# =============================================================================
def _extract_gif_frame0(gif_path: Path) -> np.ndarray:
    im = Image.open(gif_path)
    im.seek(0)
    return np.array(im.convert("RGB"))


def _load_rollout_start_and_end(
    results_gif_rel: str, results_final_rel: str, fallback_asset_gif: str
) -> tuple[np.ndarray, np.ndarray]:
    """Load frame 0 and final frame from results/gifs_v2/ if present, else fall back to assets/gifs/."""
    gif_p = RESULTS_DIR / results_gif_rel
    fin_p = RESULTS_DIR / results_final_rel
    if gif_p.exists() and fin_p.exists():
        return _extract_gif_frame0(gif_p), np.array(Image.open(fin_p).convert("RGB"))
    asset_p = ROOT / "assets" / "gifs" / fallback_asset_gif
    if not asset_p.exists():
        raise FileNotFoundError(f"Missing rollout media: neither {gif_p} nor {asset_p} exists.")
    im = Image.open(asset_p)
    im.seek(0)
    f0 = np.array(im.convert("RGB"))
    n_frames = getattr(im, "n_frames", 1)
    im.seek(max(0, n_frames - 1))
    fe = np.array(im.convert("RGB"))
    return f0, fe


def _overlay_inset(base_rgb: np.ndarray, inset_rgb: np.ndarray, frac: float = 0.35, border_rgb=(255, 255, 255)) -> np.ndarray:
    """Paste crisp small corner inset into bottom-right of a square RGB tile."""
    out = base_rgb.copy()
    H, W = out.shape[:2]
    ih = int(round(H * frac))
    iw = int(round(W * frac))
    small = np.array(Image.fromarray(inset_rgb).resize((iw, ih), Image.Resampling.NEAREST))
    pad = 4
    y1, x1 = H - pad, W - pad
    y0, x0 = y1 - ih, x1 - iw
    out[max(0, y0 - 2):min(H, y1 + 2), max(0, x0 - 2):min(W, x1 + 2)] = border_rgb
    out[y0:y1, x0:x1] = small
    return out


def build_fig6() -> None:
    """4x4 real simulator rollout grid from results/gifs_v2/ (with assets/gifs/ fallback),
    using WorldBench Fig 6 soft colored column blocks, thin pure-black image borders,
    pure-black Arial text, and zero webpage chrome."""
    manifest_v2_p = RESULTS_DIR / "gifs_v2/gif_manifest_v2.json"
    if manifest_v2_p.exists():
        gm = _load_json(manifest_v2_p)
    else:
        gm = _load_json(VERIFIED_FACTS_PATH)["qualitative_rollout_gifs_v2"]["benchmarks"]

    f0_pt, fe_pt = _load_rollout_start_and_end(
        "gifs_v2/pusht_rollout.gif",
        "gifs_v2/pusht_rollout_final.png",
        "pusht_rollout.gif",
    )
    pt_start = f0_pt[84:304, 246:466]
    pt_goal = fe_pt[84:304, 12:232]
    pt_flat = fe_pt[84:304, 246:466]
    pt_zoom = fe_pt[84:304, 714:934]
    pt_ep_id = int(gm["pusht"]["ep_id"])
    pt_zoom_steps = int(gm["pusht"]["steps_used"]["Zoom-JEPA v2 (4k)"])
    pt_flat_steps = int(gm["pusht"]["steps_used"]["Flat LeWM + CEM"])

    f0_ant, fe_ant = _load_rollout_start_and_end(
        "gifs_v2/antmaze_rollout.gif",
        "gifs_v2/antmaze_rollout_final.png",
        "antmaze_rollout.gif",
    )
    ant_start = _overlay_inset(f0_ant[92:348, 18:274], f0_ant[373:495, 19:141], frac=0.35)
    ant_goal_cam = fe_ant[373:495, 151:273]
    ant_flat = _overlay_inset(fe_ant[92:348, 18:274], fe_ant[373:495, 19:141], frac=0.35)
    ant_zoom = _overlay_inset(fe_ant[92:348, 858:1114], fe_ant[373:495, 859:981], frac=0.35)
    ant_task_idx = int(gm["antmaze"]["task_idx"])
    ant_flat_dist = float(gm["antmaze"]["flat_final_dist_m"])
    ant_zoom_steps = int(gm["antmaze"]["outcomes"]["Zoom-JEPA v3 (0-Graph)"]["solved_step"])

    f0_cb, fe_cb = _load_rollout_start_and_end(
        "gifs_v2/cube_rollout.gif",
        "gifs_v2/cube_rollout_final.png",
        "cube_rollout.gif",
    )
    cb_start = f0_cb[93:315, 23:245]
    cb_goal = fe_cb[341:451, 79:189]
    cb_flat = fe_cb[93:315, 23:245]
    cb_zoom = fe_cb[93:315, 791:1013]
    cb_task_idx = int(gm["cube"]["task_idx"])
    cb_zoom_steps = int(gm["cube"]["outcomes"]["Zoom-JEPA v2 (0-Graph)"]["solved_step"])

    f0_fr, fe_fr = _load_rollout_start_and_end(
        "gifs_v2/fourroom_rollout.gif",
        "gifs_v2/fourroom_rollout_final.png",
        "fourroom_rollout.gif",
    )
    fr_start = f0_fr[93:315, 23:245]
    fr_goal = fe_fr[341:451, 79:189]
    fr_flat = fe_fr[93:315, 23:245]
    fr_zoom = fe_fr[93:315, 791:1013]
    fr_task_idx = int(gm["fourroom"]["task_idx"])
    fr_zoom_steps = int(gm["fourroom"]["outcomes"]["Zoom-JEPA v2 QM (0-Graph)"]["solved_step"])

    rows = [
        {
            "title": "Push-T (2D)",
            "subtitle": f"Ep #{pt_ep_id}\nh=75 (4k)",
            "imgs": [pt_start, pt_goal, pt_flat, pt_zoom],
            "captions": [
                "Initial pose",
                "Target (t+75)",
                f"Fail · {pt_flat_steps} steps",
                f"Solved · {pt_zoom_steps} steps",
            ],
            "interp": ["bilinear", "bilinear", "bilinear", "bilinear"],
        },
        {
            "title": "Visual AntMaze",
            "subtitle": f"Task #{ant_task_idx:02d}\n350 steps",
            "imgs": [ant_start, ant_goal_cam, ant_flat, ant_zoom],
            "captions": [
                "Start + cam",
                "64×64 goal cam",
                f"Fail · 350 steps ({ant_flat_dist:.1f} m)",
                f"Solved · {ant_zoom_steps} steps",
            ],
            "interp": ["bilinear", "nearest", "bilinear", "bilinear"],
        },
        {
            "title": "OGBench-Cube",
            "subtitle": f"Task #{cb_task_idx:02d}\n30 steps",
            "imgs": [cb_start, cb_goal, cb_flat, cb_zoom],
            "captions": [
                "Initial arm",
                "Target grasp",
                "Fail · 30 steps",
                f"Solved · {cb_zoom_steps} steps",
            ],
            "interp": ["bilinear", "bicubic", "bilinear", "bilinear"],
        },
        {
            "title": "FourRoom",
            "subtitle": f"Task #{fr_task_idx:02d}\n1 distractor",
            "imgs": [fr_start, fr_goal, fr_flat, fr_zoom],
            "captions": [
                "Agent + blue dot",
                "Goal: top-left",
                "Fail · 210 steps",
                f"Solved · {fr_zoom_steps} steps",
            ],
            "interp": ["bilinear", "bicubic", "bilinear", "bilinear"],
        },
    ]

    col_specs = [
        ("Initial state (t=0)", C["flat_bg"]),
        ("Target goal", C["shorthops_bg"]),
        ("Flat LeWM (fail)", C["red_bg"]),
        ("Zoom-JEPA (solved)", C["zoom_bg"]),
    ]

    fig = plt.figure(figsize=(10.4, 9.5))
    fig.patch.set_facecolor(C["white"])

    # Full-canvas background axis for WorldBench-style soft colored column blocks
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg_ax.set_xlim(0, 1)
    bg_ax.set_ylim(0, 1)
    bg_ax.axis("off")

    grid_x0 = 0.168
    col_w = 0.194
    col_gap = 0.015
    block_pad_x = 0.006
    row_h = 0.214
    row_gap = 0.018
    top_y = 0.942

    # Soft colored background blocks per column (zero gray dividing lines!)
    block_y0 = top_y - 4 * row_h - 3 * row_gap - 0.008
    block_h = (top_y + 0.048) - block_y0
    for c_idx, (hdr_txt, bg_col) in enumerate(col_specs):
        bx = grid_x0 + c_idx * (col_w + col_gap) - block_pad_x
        bw_blk = col_w + 2 * block_pad_x
        bg_ax.add_patch(Rectangle((bx, block_y0), bw_blk, block_h, facecolor=bg_col, edgecolor="none", zorder=0))
        cx = grid_x0 + c_idx * (col_w + col_gap) + col_w / 2.0
        fig.text(cx, top_y + 0.024, hdr_txt, fontsize=11.0, fontweight="bold" if c_idx == 3 else "normal",
                 color=C["black"], ha="center", va="center")

    for r_idx, row in enumerate(rows):
        y_bot = top_y - (r_idx + 1) * row_h - r_idx * row_gap
        # Clean unboxed left row title (pure black, vertically centered with image)
        y_mid = y_bot + 0.028 + (row_h - 0.032) / 2.0
        fig.text(0.012, y_mid + 0.022, row["title"], fontsize=10.8, fontweight="bold",
                 color=C["black"], ha="left", va="center")
        fig.text(0.012, y_mid - 0.024, row["subtitle"], fontsize=9.8,
                 color=C["black"], ha="left", va="center", linespacing=1.3)

        for c_idx in range(4):
            x_left = grid_x0 + c_idx * (col_w + col_gap)
            img_ax = fig.add_axes([x_left, y_bot + 0.028, col_w, row_h - 0.032], zorder=2)
            img_ax.imshow(row["imgs"][c_idx], interpolation=row["interp"][c_idx])
            img_ax.set_xticks([])
            img_ax.set_yticks([])
            for sp in img_ax.spines.values():
                sp.set_edgecolor(C["black"])
                sp.set_linewidth(0.95)

            cap = row["captions"][c_idx]
            cx = x_left + col_w / 2.0
            fig.text(
                cx, y_bot + 0.011, cap,
                fontsize=9.8, fontweight="bold" if c_idx == 3 else "normal",
                color=C["black"], ha="center", va="center",
            )

    save_figure(fig, "fig6_qualitative_rollouts")


def main() -> None:
    setup_mpl_style()
    parser = argparse.ArgumentParser(description="Generate all 6 ZLab-styled publication figures for Zoom-JEPA.")
    parser.add_argument("--figs", nargs="*", default=["1", "2", "3", "4", "5", "6"],
                        help="Figure numbers to build (default: all 1..6)")
    args = parser.parse_args()
    M = load_all_metrics()
    builders = {
        "1": lambda: build_fig1(M),
        "2": lambda: build_fig2(M),
        "3": lambda: build_fig3(M),
        "4": lambda: build_fig4(M),
        "5": lambda: build_fig5(M),
        "6": build_fig6,
    }
    for num in args.figs:
        if num in builders:
            builders[num]()
        else:
            raise ValueError(f"Unknown figure number: {num}")


if __name__ == "__main__":
    main()
