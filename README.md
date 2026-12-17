<div align="center">

# Think Coarse, Act Fine

### Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models (**Zoom-JEPA**)

**Michael Jon Scott**  
*Independent Researcher*  
[Email](mailto:scomijo@gmail.com) · [X (`@neur0mancy`)](https://x.com/neur0mancy) · [Project Page](https://et0x.github.io/zoom-jepa/) · [Full Paper (PDF, 21 pp)](https://et0x.github.io/zoom-jepa/Zoom_JEPA_Michael_Jon_Scott.pdf)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(21%20pp)-0f766e?style=flat-square)](paper/Zoom_JEPA_Michael_Jon_Scott.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-1d4ed8?style=flat-square)](https://et0x.github.io/zoom-jepa/)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)
[![Verified Refs](https://img.shields.io/badge/References-38%20Verified-047857?style=flat-square)](paper/references.bib)
[![Cloud Spend](https://img.shields.io/badge/Total%20Cloud%20Spend-%2461.20-b45309?style=flat-square)](paper/verified_facts.json)

**One-line summary:** Frozen single-level JEPA encoders *already* see millimeter-to-decimeter physics—they only lack a directional travel-time compass and coarse-to-fine bisection. Adding **12.15M–12.74M** frozen-latent planning weights (trained in **2.2–3.8 min** on 1 GPU, **0 test-time graph**) lifts frozen flat LeWorldModel by **+50.0 to +69.3 percentage points** across five 2026 benchmarks, beats 3- and 4-level H-JEPA across all three multi-level simulated suites, and beats 402k-node replay graphs by **+46.7 to +68.0 pp** on combinatorial 3D manipulation.

</div>

---

## Real Simulator Rollouts (Zero Replay Graph, 100% Frozen Level-1 World Model)

Every panel below is a real closed-loop simulator rollout running on the **exact same frozen single-level LeWorldModel (LeWM)** checkpoint (and official H-JEPA checkpoints where shown):

<table>
  <tr>
    <td width="50%" align="center">
      <b>Push-T (2D Contact Pushing · 75-step Goal · Ep #1410)</b><br/>
      <img src="assets/gifs/pusht_rollout.gif" alt="Push-T 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat LeWM: FAIL (150 st) · ShortHops: SOLVED (75 st) · <b>Zoom-JEPA v2: SOLVED (31 st)</b></sub>
    </td>
    <td width="50%" align="center">
      <b>Visual AntMaze (3D 8-DOF · 350-step Budget · Task #15)</b><br/>
      <img src="assets/gifs/antmaze_rollout.gif" alt="Visual AntMaze 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat / ShortHops (500k graph) / H-JEPA-3: FAIL · <b>Zoom-JEPA v3: SOLVED (291 st)</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>OGBench-Cube (3D UR5e Manipulation · 30-step Budget · Task #04)</b><br/>
      <img src="assets/gifs/cube_rollout.gif" alt="OGBench-Cube 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat / ShortHops (402k graph): FAIL · H-JEPA-4: 14 st · <b>Zoom-JEPA v2: SOLVED (13 st)</b></sub>
    </td>
    <td width="50%" align="center">
      <b>FourRoom Distractors (Teleporting Distractor · 210-step · Task #16)</b><br/>
      <img src="assets/gifs/fourroom_rollout.gif" alt="FourRoom Distractors 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat / H-JEPA-3: FAIL · ShortHops: 208 st · <b>Zoom-JEPA v2 QM-Cost: SOLVED (98 st)</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <b>TwoRoom (2D Saturated Doorway · sat = 0.879 · 75-step Goal · Ep #446)</b><br/>
  <img src="assets/gifs/tworoom_rollout.gif" alt="TwoRoom 4-panel rollout comparison" width="66%"/><br/>
  <sub>Flat LeWM: FAIL (150 st) · ShortHops (38k graph): SOLVED (68 st) · <b>Zoom-JEPA v2 (0-Graph): SOLVED (82 st)</b></sub>
</p>

---

## Why Zoom-JEPA?

Flat single-level JEPA world models (such as **LeWorldModel**) score 79–82% on short 25-step tasks, then plunge to **16–39%** at 60–350 steps. The field has split between retraining multi-level visual hierarchies from raw pixels (**H-JEPA**) or searching 500k-node test-time replay graphs (**ShortHops**).

Before building a new planner, we measured how sharply frozen single-level LeWM checkpoints already encode physical geometry via simple nearest neighbors:
- **Visual AntMaze:** **13.6 cm** localization (vs. 9.32 m random; *sharper* than H-JEPA-3's Level-3 at 22.6 cm)
- **OGBench-Cube:** **7.3 mm** 3D cube precision (33× sharper than random)
- **FourRoom Distractors:** **3.0 px** agent localization amid a randomly teleporting distractor (33× sharper than random)

**The visual encoder isn't blind—Euclidean distance is just the wrong global compass.** **Zoom-JEPA** keeps the single-level JEPA encoder and dynamics predictor **100% frozen** and trains only two lightweight latent-space modules on cached offline trajectories (**12.15M–12.74M params**, **2.2–3.8 min** on a single A100-40GB, **$O(1)$ graph memory**):

1. **Directional Travel-Time Compass ($d_\theta$):** An asymmetric grouped max-mean ReLU quasimetric with subadditive reverse leak ($\epsilon_{\mathrm{rev}} = 0.05$) that guarantees exact triangle inequality $d_\theta(a,c) \le d_\theta(a,b) + d_\theta(b,c)$ everywhere while keeping gradients alive.
2. **Multimodal Midpoint Flow ($p_\psi$):** A Conditional Flow Matching AdaLN MLP that samples $K=8$ crisp, on-manifold detours in ~14–16 ms (eager PyTorch)—going *around* walls and grasp obstacles instead of averaging *into* them—and lets $d_\theta$ pick the shortest balanced split.
3. **Lazy Persistent Bisection Stack:** Remembers coarse future milestones, pops reached/bypassed waypoints, recovers from stalls, and recursively splits *only the immediate leg* down to the frozen local planner's short horizon—self-calibrated purely from offline random-pair statistics.
4. **Zero-Retraining QM-Cost:** Reuses the exact same frozen $d_\theta^2$ inside local gradient MPC when unpredictable visual distractors pollute Euclidean latent L2.

<p align="center">
  <img src="paper/figures/fig1_method_overview.png" alt="Zoom-JEPA Method Overview" width="96%"/><br/>
  <sub><i>Figure 1: Think Coarse, Act Fine — lazy persistent bisection stack (a), multimodal flow detours vs. deterministic MSE averaging into walls (b), and zero-retraining QM-Cost distractor filtering (c).</i></sub>
</p>

---

## Hardened 5-Benchmark Results

All numbers below match [`paper/verified_facts.json`](paper/verified_facts.json) (schema `2.0-post-W6b-forensic-audit`) and raw auditable summaries in [`results/`](results/). For complete fairness, **both** ShortHops True Exact-Veto and No-Veto arms are reported (stronger ShortHops arm **bolded** on every row), and all significance tests on 3-seed suites use strictly task-clustered ($n=50$) and 3-seed tests—never pseudo-i.i.d. pooled tests.

<p align="center">
  <img src="paper/figures/fig2_five_benchmark_sweep.png" alt="Master 5-Benchmark Evaluation Sweep" width="96%"/><br/>
  <sub><i>Figure 2: Master hardened 5-benchmark sweep comparing Flat LeWM, each domain's stronger valid ShortHops arm, reproduced & published multi-level H-JEPA/HWM, and zero-graph Zoom-JEPA.</i></sub>
</p>

| Benchmark *(Protocol)* | Flat LeWM *(Frozen 1-Lvl)* | ShortHops *(True Veto / No-Veto · Graph)* | H-JEPA / HWM *(Repro / Published)* | **Zoom-JEPA v2 *(Frozen 1-Lvl · 0-Graph)*** | Key Verified Comparisons |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Push-T** *(h=75, n=100)* | 16.0% | **58.0%** True Veto *(50k)* <br> *48.0% No-Veto* | — | **67.3 ± 1.9%** *(Unified 3-seed)* <br> *Strict RH=5 (s42): 61.0%* | **+51.3 pp** vs. Flat ($p=2.53\times10^{-16}$) <br> +9.3 pp vs. Best ShortHops ($p=0.0813$) |
| **TwoRoom** *(h=75, n=100)* | 30.0% | **76.0%** *(veto OFF, 38k)* | — | **82.0 ± 1.7%** *(Unified 3-seed)* <br> *Zero-Retrain v2 (s42): 83.0%* | **+52.0 pp** vs. Flat ($p=3.90\times10^{-19}$) <br> +6.0 pp vs. ShortHops ($p=0.174$) |
| **Visual AntMaze** *(3-seed, 350 st)* | 16.7 ± 1.8% | 79.3 ± 3.7% True Veto <br> **87.3 ± 3.5%** No-Veto *(500k)* | H-JEPA-3: 67.3 ± 5.7% <br> *Pub: 73.3 ± 3.5%* | **86.0 ± 4.2%** *(v2, 0-Graph)* <br> **84.7 ± 1.8%** *(v3, Offl. Stitched)* | **+18.7 pp** vs. H-JEPA-3 repro ($p=0.00114$) <br> +6.7 pp vs. True Veto; **tie** No-Veto ($p=0.719$) |
| **OGBench-Cube** *(3-seed, 30 st, `bs=1`)* | 23.3 ± 2.4% *(RH2)* <br> 26.7 ± 1.8% *(RH1)* | 5.3 ± 2.7% True Veto *(91% veto)* <br> **26.7 ± 3.5%** No-Veto *(402k)* | H-JEPA-4: 54.0 ± 7.6% *(RH2)* <br> 31.3 ± 2.7% *(RH1)* <br> *Pub: 62.7 ± 2.4%* | **73.3 ± 2.7%** *(Strict RH=2)* <br> **80.0 ± 3.1%** *(Adaptive RH=1)* | **+46.7 pp** vs. No-Veto / **+68.0 pp** vs. True Veto <br> **+10.6 pp** vs. Pub H-JEPA-4 (Welch $p=0.0420$) <br> **+48.7 pp** vs. H-JEPA-4 at matched RH=1 |
| **FourRoom Distractors** *(3-seed, 210 st)* | 38.7 ± 7.7% *(L2)* <br> 98.0 ± 1.2% *(QM)* | **98.7 ± 1.3%** True Veto *(304k)* <br> *96.0 ± 2.0% No-Veto* | H-JEPA-3: 95.3% / *Pub 96.0%* <br> HWM-3: 97.3% / *Pub 99.3%* | **98.7 ± 0.7%** *(L2Cost)* <br> **100.0 ± 0.0%** *(QM-Cost, 150/150)* | **+4.7 pp** & −46.4 st vs. H-JEPA-3 ($p=0.00683$) <br> **Ceiling tie** vs. True Veto ($p=0.159$) & HWM-3 |

---

## Three Core Scientific & Methodological Findings

### 1. Multimodal Flow Beats Deterministic MSE Across Every Non-Ceiling Task (5-for-5)
Replacing `ConditionalMidpointFlow` ($K=8$) with `DeterministicMSEMidpoint` drops success by **−8.0 to −13.3 pp** on every non-ceiling task: Push-T (`74.0% → 62.0%`, $p=0.0357$), TwoRoom (`83.0% → 75.0%`, $p=0.169$, unconfounded Fresh vs. MSE), Visual AntMaze (`86.0% → 75.3%`, $p=0.0279$), and OGBench-Cube (`73.3% → 60.0%`, $p=0.00363$, while cutting seed SE nearly in thirds from 7.2% to 2.7%).

### 2. The Differentiable QM-Cost Regime Law (`+59.3 pp` vs. `−23.3 pp`)
Reusing the exact same frozen $d_\theta^2$ as local MPC terminal cost (zero retraining) reveals a razor-sharp mechanistic boundary:
- **Distractor-dominated navigation (FourRoom):** Swapping L2 for QM-Cost inside *Flat* LeWM ($H=23$) lifts success by **+59.3 pp** (`38.7% → 98.0%`, 89W/0L, $p=1.04\times10^{-16}$), and with Zoom-JEPA reaches **100.0% (150/150)** while running 1.66× faster and 46.1 steps shorter than Flat+QM.
- **Distractor-free precision control (Cube & AntMaze):** That exact same block-quantized temporal invariance discards sub-block spatial gradients, **degrading** OGBench-Cube by **−23.3 pp** at $\mathrm{RH}=2$ (`73.3% → 50.0%`, $p=3.79\times10^{-5}$) and **−20.7 pp** at $\mathrm{RH}=1$, and AntMaze by **−7.3 pp** (`86.0% → 78.7%`).  
*Rule of thumb:* Always use $d_\theta$ for global subgoals; use QM-Cost inside local MPC when distractors pollute L2, and keep Euclidean L2 when clean encoders carry millimeter-scale geometry.

### 3. Two Hard-Won Methodological Audits (Geodesic Scale Compression & 3-Way ShortHops Veto Discovery)
- **Geodesic Scale Compression (`+50.0 pp`, zero retraining):** Denser offline data on TwoRoom shrunk our learned quasimetric diameter ($\bar{d}_{\theta,\mathrm{rand}}$: `6.12 → 4.28`), causing inverted data scaling (`33%` on 100% data < `69%` on 25% data) against a fixed $h_{\max}=5.5$. Calibrating thresholds to $0.55\,\bar{d}_{\theta,\mathrm{rand}}$ on the exact same saved checkpoint jumped TwoRoom from **33.0% → 83.0%** ($p=1.65\times10^{-13}$).
- **3-Way ShortHops Veto Audit (`Proxy-L2` vs. `No-Veto` vs. `True Exact Post-Solver Veto`):**
  1. Approximating ShortHops' post-solver cost veto with a pre-planner L2 distance proxy sabotaged AntMaze by **−36.7 pp** (`50.7%` Proxy vs. `87.3%` No-Veto).
  2. Implementing the *true* exact post-solver cost veto exposed an asymmetric vulnerability in unconstrained gradient shooting (`AdamW`, `lr=0.1`, no clipping): on 3D OGBench-Cube, `GradientSolver` adversarially exploits predictor blind spots, driving median direct cost 3× below threshold (`13.48` vs. `40.82`) and firing **91.3% false vetoes**—collapsing Cube ShortHops from **26.7% (No-Veto) → 5.3% (True Veto)** (`0/50` on Seed 43!), whereas True Veto genuinely *helps* on CEM Push-T (`48% → 58%` at $h=75$; `71% → 83%` at $h=25$) and wall-constrained FourRoom (`96.0% → 98.7%`).

---

## Late-2026 Landscape Context

External rows are published numbers under their authors' reported protocols and dispersion conventions (SE vs. SD explicitly noted) for landscape context alongside our 3-seed evaluations:

| Method *(Regime)* | Backbone | Graph Mem. | Visual AntMaze | OGBench-Cube | FourRoom Dist. |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Flat LeWM** *(our 3-seed repro)* | Frozen 1-Lvl | $O(1)$ | 16.7 ± 1.8% *(SE)* | 23.3 ± 2.4% *(SE)* | 38.7 ± 7.7% *(SE)* |
| **EKR on LeWM** *(Zhao et al., 2026; pub.)* | Frozen 1-Lvl *(0-train)* | $O(1)$ | 30.0 ± 9.2% *(SD)* | 39.3 ± 7.6% *(SD)* | 62.7 ± 5.8% *(SD)* |
| **T2G on LeWM** *(Yu & Ye, 2026; pub.)* | Frozen 1-Lvl *(0.18M)* | $O(1)$ | 58.7 ± 2.4% *(SE)* | 63.3 ± 0.7% *(SE)* | 78.7–81.3 ± 2.9% *(SE)* |
| **ShortHops** *(our 3-seed audit)* | Frozen 1-Lvl *(0-train)* | $O(N)$ *(304k–500k)* | **87.3 ± 3.5%** *(No-Veto)* <br> 79.3 ± 3.7% *(True Veto)* | 26.7 ± 3.5% *(No-Veto)* <br> 5.3 ± 2.7% *(True Veto)* | **98.7 ± 1.3%** *(True Veto)* |
| **H-JEPA** *(Zhang et al., 2026a; pub.)* | Retrained 3–4 Lvl | $O(1)$ | 73.3 ± 3.5% *(L3, SE)* | 62.7 ± 2.4% *(L4, SE)* | 96.0 ± 1.1% *(L3, SE)* |
| **WARP-JEPA** *(Li et al., 2026; pub.)* | Frozen **Multi-Lvl** H-JEPA | $O(1)$ | 80.7% *(L3)* / **88.7%** *(L4)* | **80.7 ± 2.9%** *(L2, SE)* | **100.0 ± 0.0%** *(L2/L3)* |
| **Zoom-JEPA (Ours)** *(3-seed)* | **Frozen 1-Lvl** *(12.2–12.7M)* | **$O(1)$** | **86.0 ± 4.2%** *(v2)* <br> **84.7 ± 1.8%** *(v3)* | **73.3 ± 2.7%** *(RH2)* <br> **80.0 ± 3.1%** *(RH1)* | **100.0 ± 0.0%** *(QM)* <br> **98.7 ± 0.7%** *(L2)* |

---

## Quickstart

### 1. Local Install & Standalone Unit Tests

```bash
git clone https://github.com/et0x/zoom-jepa.git
cd zoom-jepa
pip install -e ".[dev,paper]"

# Verify exact triangle inequality, Flow/MSE modules, offline stitching,
# QM-Cost gradients, and True Exact-Veto logic (16/16 unit tests)
pytest tests/ -v
```

### 2. Regenerate All 6 Publication Figures Locally from Audited JSON Summaries

Every metric and significance test in Figures 1–6 is computed programmatically from [`results/`](results/) and cross-checked against [`paper/verified_facts.json`](paper/verified_facts.json):

```bash
python paper/make_figures.py
```

### 3. Minimal Python Usage

```python
import torch
from zoom_jepa import QuasimetricStepDistance, ConditionalMidpointFlow, ZoomJEPAPlanner

# Wrap any frozen single-level JEPA latent space (e.g., D=192 or D=384)
dist_model = QuasimetricStepDistance(latent_dim=192, rev_leak=0.05)
flow_model = ConditionalMidpointFlow(latent_dim=192)

# Exact triangle inequality holds identically for ALL (z_a, z_b, z_c) in R^D:
# d(z_a, z_c) <= d(z_a, z_b) + d(z_b, z_c)
planner = ZoomJEPAPlanner(
    dist_model=dist_model,
    mid_model=flow_model,
    d1_ref=4.53,
    d_rand_ref=19.91,
    qm_d_rand=5.74,  # offline train-split self-calibration (zero test leakage)
)
planner.reset_episode(z_goal=torch.randn(1, 192))
proposal = planner.propose_subgoal(z_cur=torch.randn(1, 192))
print(proposal.target_emb.shape, proposal.horizon_eff, proposal.zoom_depth)
```

### 4. Full Cloud Benchmark Reproduction (Modal A100-40GB · `$61.20` Total Research Spend)

Install Modal (`pip install -e ".[modal]"` and `modal setup`), then run any benchmark end-to-end using the exact configs in [`configs/`](configs/):

```bash
# Push-T & TwoRoom (official quentinll/lewm-{pusht,tworooms})
python scripts/modal_zoom_jepa.py stage --envs pusht tworoom
python scripts/modal_zoom_jepa.py encode --envs pusht tworoom
python scripts/modal_zoom_jepa.py harden --jobs-file configs/harden_pusht_tworoom_all.json

# Visual AntMaze (official jepa-world-models/h-jepa)
python scripts/modal_zoom_antmaze.py stage --seeds 42 43 44
python scripts/modal_zoom_antmaze.py encode-multi --seeds 42 43 44
python scripts/modal_zoom_antmaze.py run --jobs-file configs/harden_antmaze_all.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/harden_antmaze_shorthops_trueveto.json

# OGBench-Cube (official jepa-world-models/h-jepa + quentinll/lewm-cube)
python scripts/modal_zoom_cube.py stage --seeds 42 43 44
python scripts/modal_zoom_cube.py encode --seeds 42 43 44
python scripts/modal_zoom_cube.py run --jobs-file configs/harden_cube_all.json
python scripts/modal_zoom_cube.py run --jobs-file configs/harden_cube_shorthops_trueveto.json

# FourRoom Distractors (official jepa-world-models/h-jepa)
python scripts/modal_zoom_fourroom.py stage --seeds 42 43 44
python scripts/modal_zoom_fourroom.py encode --seeds 42 43 44
python scripts/modal_zoom_fourroom.py run --jobs-file configs/harden_fourroom_all.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/harden_fourroom_shorthops_trueveto.json
```

*(Set `ZOOM_JEPA_MODAL_VOLUME` to customize the persistent Modal volume name; defaults to `zoom-jepa-vol`.)*

---

## Repository Structure

```text
zoom-jepa/
├── assets/gifs/           # 5 curated side-by-side closed-loop rollout GIFs
├── configs/               # Exact 32 benchmark & hardening JSON job manifests
├── docs/                  # Ready-to-enable GitHub Pages site (https://et0x.github.io/zoom-jepa/)
├── paper/                 # Full manuscript (PDF, HTML, MD, LaTeX, 38-ref BibTeX, figures, make_figures.py)
│   ├── figures/           # All 6 publication figures (PNG + vector PDF)
│   └── verified_facts.json# Single source of truth for every metric, CI, p-value, and spend audit
├── results/               # 123 compact auditable raw JSON evaluation summaries (< 320 KB total)
├── scripts/               # 4 standalone Modal A100-40GB runners (Push-T/TwoRoom, AntMaze, Cube, FourRoom)
├── src/zoom_jepa/         # Core package: models.py, planners.py, graph.py, stitching.py, benchmark runners
├── tests/                 # 16 standalone unit tests covering quasimetric axioms, flow, QM-Cost & exact veto
├── CITATION.cff           # Machine-readable citation metadata
├── LICENSE                # MIT License
└── pyproject.toml         # Clean standalone Python package definition
```

---

## Citation

If you find Zoom-JEPA, the QM-Cost Regime Law, or our 3-way ShortHops veto audit helpful in your work, please cite:

```bibtex
@article{scott2026zoomjepa,
  title   = {Think Coarse, Act Fine: Graph-Free Recursive Quasimetric Flow Planning in Frozen {JEPA} World Models},
  author  = {Scott, Michael Jon},
  year    = {2026},
  url     = {https://et0x.github.io/zoom-jepa/},
  note    = {Code and auditable results: https://github.com/et0x/zoom-jepa}
}
```

---

## Acknowledgments

This work builds directly on open checkpoints, simulators, and ideas from the JEPA world-model research community. We gratefully acknowledge the authors of [**LeWorldModel (LeWM)**](https://arxiv.org/abs/2603.19312) (Maes et al., 2026b), [**H-JEPA**](https://arxiv.org/abs/2610.06805) (Zhang et al., 2026a), [**HWM**](https://arxiv.org/abs/2604.03208) (Zhang et al., 2026b), [**Short Hops, Long Plans**](https://arxiv.org/abs/2612.11606) (Oved & Wolf, 2026), and [**`stable-worldmodel`**](https://arxiv.org/abs/2605.21800) (Maes et al., 2026a) for releasing clean checkpoints, datasets, and reproducible evaluation suites.

---

<p align="center">
  <sub>Released under the <a href="LICENSE">MIT License</a> · Michael Jon Scott (<a href="mailto:scomijo@gmail.com">scomijo@gmail.com</a> · <a href="https://x.com/neur0mancy">@neur0mancy</a>)</sub>
</p>
