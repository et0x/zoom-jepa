<div align="center">

# Think Coarse, Act Fine

### Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models (**Zoom-JEPA**)

**Michael Jon Scott**  
*Independent Researcher*  
[Email](mailto:scomijo@gmail.com) · [X (`@neur0mancy`)](https://x.com/neur0mancy) · [Project Page](https://et0x.github.io/zoom-jepa/) · [Full Paper (PDF, 25 pp)](https://et0x.github.io/zoom-jepa/Zoom_JEPA_Michael_Jon_Scott.pdf)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20%2825%20pp%29-0f766e?style=flat-square)](paper/Zoom_JEPA_Michael_Jon_Scott.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-1d4ed8?style=flat-square)](https://et0x.github.io/zoom-jepa/)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)
[![Verified Refs](https://img.shields.io/badge/References-38%20Verified-047857?style=flat-square)](paper/references.bib)
[![Cloud Spend](https://img.shields.io/badge/Total%20Cloud%20Spend-%2472.54-b45309?style=flat-square)](paper/verified_facts.json)

**One-line summary:** Frozen single-level JEPA encoders *already* see millimeter-to-decimeter physics—they only lack a directional travel-time compass and coarse-to-fine bisection. Adding **12.15M–12.74M** frozen-latent planning weights (trained in **2.2–3.8 min** on 1 GPU, **0 test-time graph**) lifts frozen flat LeWorldModel by **+50.0 to +69.3 percentage points** across five 2026 benchmarks, beats 3- and 4-level H-JEPA across all three multi-level simulated suites, exceeds our 3-seed 4,000-episode $k=8$ ShortHops re-implementation on primary TwoRoom Held-Out (**+24.7 pp**, 95% Boot CI `[+17.3, +32.0]`; Dev **+14.0 pp**) and Push-T (**+8.7 pp**, `[+1.0, +16.3]`), and beats matched $k=8$ adapted replay graphs on H-JEPA's 3D OGBench-Cube pickup suite by **+20.0 pp** (`[+9.3, +30.0]`) at strict $\mathrm{RH}=2$ parity and **+17.3 pp** (`[+8.7, +26.0]`) at matched $\mathrm{RH}=1$ cadence (`1.35×` faster).

</div>

---

## Real Simulator Rollouts (Zero Replay Graph, 100% Frozen Level-1 World Model)

Every panel below is a real closed-loop simulator rollout running on the **exact same frozen single-level LeWorldModel (LeWM)** checkpoint (and official H-JEPA checkpoints where shown), programmatically verified against our logged evaluations (AntMaze #10 and FourRoom #16 match 3/3 seeds across all 4 panels; Push-T #3151 and TwoRoom Held-Out #2030 match 3/3 seeds on ShortHops and Zoom with 1 logged Flat seed `s42`; Cube #46 matches 3/3 seeds on Flat, ShortHops-Adapt, and Zoom while H-JEPA-4 failed in 2/3 seeds and renders bit-exact `s42`):

<table>
  <tr>
    <td width="50%" align="center">
      <b>Push-T (2D Contact Pushing · 75-step Goal · 4k · Ep #3151, t<sub>0</sub>=50)</b><br/>
      <img src="assets/gifs/pusht_rollout.gif" alt="Push-T 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat LeWM: FAIL (150 st) · ShortHops (re-impl., k=8, 4k): SOLVED (50 st) · <b>Zoom-JEPA v2 (4k, 0-Graph): SOLVED (47 st)</b></sub>
    </td>
    <td width="50%" align="center">
      <b>Visual AntMaze (3D 8-DOF · 350-step Budget · Task #10)</b><br/>
      <img src="assets/gifs/antmaze_rollout.gif" alt="Visual AntMaze 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat: FAIL (8.5 m) · ShortHops-Adapt (k=8, 500k graph): SOLVED (131 st) · H-JEPA-3: SOLVED (219 st) · <b>Zoom-JEPA v3 (0-Graph): SOLVED (195 st)</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>OGBench-Cube (3D UR5e Manipulation · 30-step Budget · Task #46)</b><br/>
      <img src="assets/gifs/cube_rollout.gif" alt="OGBench-Cube 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat / ShortHops-Adapt (k=8, 402k graph) / H-JEPA-4: FAIL · <b>Zoom-JEPA v2 (0-Graph): SOLVED (14 st)</b></sub>
    </td>
    <td width="50%" align="center">
      <b>FourRoom Distractors (Teleporting Distractor · 210-step · Task #16)</b><br/>
      <img src="assets/gifs/fourroom_rollout.gif" alt="FourRoom Distractors 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat: FAIL · ShortHops-Adapt (k=8, 304k graph): SOLVED (79 st) · H-JEPA-3: SOLVED (150 st) · <b>Zoom-JEPA v2 QM-Cost (0-Graph): SOLVED (127 st)</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <b>TwoRoom Held-Out (split_seed=1337 · sat = 0.881 · 75-step Goal · 4k · Ep #2030)</b><br/>
  <img src="assets/gifs/tworoom_rollout.gif" alt="TwoRoom Held-Out 4-panel rollout comparison" width="66%"/><br/>
  <sub>Flat LeWM: FAIL (150 st) · ShortHops (re-impl., k=8, 4k, 76k graph): SOLVED (48 st) · <b>Zoom-JEPA v2 (4k, 0-Graph): SOLVED (76 st)</b></sub>
</p>

---

## Why Zoom-JEPA?

Flat single-level JEPA world models (such as **LeWorldModel**) score 79–82% on short 25-step tasks, then plunge to **16–39%** at 60–350 steps. Recent work addresses this horizon wall either by retraining multi-level visual hierarchies from raw pixels (**H-JEPA**) or by searching test-time topological replay graphs (**ShortHops**: ~76k–164k nodes from 4,000 episodes in Oved & Wolf, 2026; when adapted to H-JEPA's `GradientSolver` suites, we index the full offline splits on OGBench-Cube [402k nodes] and FourRoom [304k nodes] and an episode-capped 500k-node subsample [6,172/25,000 eps, 24.7% of 2.025M blocks] on Visual AntMaze due to $O(N)$ $k$-NN memory limits).

Before building a new planner, we measured how sharply frozen single-level LeWM checkpoints already encode physical geometry via simple nearest neighbors:
- **Visual AntMaze:** **13.6 cm** localization (vs. 9.32 m random; *sharper* than H-JEPA-3's Level-3 at 22.6 cm)
- **OGBench-Cube:** **7.3 mm** 3D cube precision (33× sharper than random)
- **FourRoom Distractors:** **3.0 px** agent localization amid a randomly teleporting distractor (33× sharper than random)

**The visual encoder is not blind—Euclidean distance is just the wrong global compass.** **Zoom-JEPA** keeps the single-level JEPA encoder and dynamics predictor **100% frozen** and trains only two lightweight latent-space modules on cached offline trajectories (**12.15M–12.74M params**, **2.2–3.8 min** on a single A100-40GB, **$O(1)$ graph memory**):

1. **Directional Travel-Time Compass ($d_\theta$):** An asymmetric grouped max-mean ReLU quasimetric with subadditive reverse leak ($\epsilon_{\mathrm{rev}} = 0.05$) that guarantees exact triangle inequality $d_\theta(a,c) \le d_\theta(a,b) + d_\theta(b,c)$ everywhere while keeping gradients alive.
2. **Multimodal Midpoint Flow ($p_\psi$):** A Conditional Flow Matching AdaLN MLP that samples $K=8$ crisp, on-manifold detours in ~14–16 ms (eager PyTorch)—going *around* walls and grasp obstacles instead of averaging *into* them—and lets $d_\theta$ pick the shortest balanced split.
3. **Lazy Persistent Bisection Stack:** Remembers coarse future milestones, pops reached/bypassed waypoints, recovers from stalls, and recursively splits *only the immediate leg* down to the frozen local planner's short horizon—self-calibrated purely from offline negative-pair statistics.
4. **Zero-Retraining QM-Cost:** Reuses the exact same frozen $d_\theta^2$ inside local gradient MPC when unpredictable visual distractors pollute Euclidean latent L2.

<p align="center">
  <img src="paper/figures/fig1_method_overview.png" alt="Zoom-JEPA Method Overview" width="96%"/><br/>
  <sub><i>Figure 1: Think Coarse, Act Fine — lazy persistent bisection stack (a), multimodal flow detours vs. deterministic MSE averaging into walls (b), and zero-retraining QM-Cost distractor filtering (c).</i></sub>
</p>

---

## Hardened 5-Benchmark Results

All numbers below match [`paper/verified_facts.json`](paper/verified_facts.json) (schema `2.5-exact-wilcoxon`) and raw auditable summaries in [`results/`](results/). `±` reports 3-seed Standard Error (SE), while bracketed `[lo, hi]` intervals report **10,000-resample paired episode/task bootstrap 95% CIs** (`seed=2026`). Push-T and TwoRoom compare matched **3-seed vs. 3-seed 4,000-episode** parity (101k Push-T / 76k TwoRoom blocks, strictly disjoint from all test splits) alongside 2,000-episode controls using our **`ShortHops (re-impl., k=8)`** implementation (`k=8` attachment + $d_g/d_1$ charging matching Oved & Wolf, 2026's open-source `short_hops/solver.py`), with strictly unseen **TwoRoom Held-Out (`split_seed=1337`, zero retraining)** as our primary TwoRoom benchmark and `TwoRoom Dev (split_seed=42)` shown transparently alongside. For external reference, Oved & Wolf (2026, Tables 4 and 11) report published 3-seed 75-step LeWM means of **73.7%** on Push-T (`68%` released; `75%, 78%` retrained) and **85.0%** on TwoRoom (`83%` released; `85%, 87%` retrained) under their own protocol and episode splits (and Table 17 half-data HamJEPA Push-T scaling `74.5% → 64.0%` at $h=50$ and `60.0% → 54.0%` at $h=75$). The three H-JEPA `GradientSolver` suites use **`ShortHops-Adapt`** over the full offline splits on OGBench-Cube (402k nodes) and FourRoom (304k nodes) and a 500k-node episode-capped subsample (6,172/25,000 eps, 24.7%) on Visual AntMaze, with **OGBench-Cube** explicitly using H-JEPA's `cube_lewm` 20-step single-cube pickup suite (distinct from the LeWM-Cube suite of Oved & Wolf, 2026). All significance tests use strictly task-/episode-clustered (`T`), **exact big-integer DP two-sided Wilcoxon signed-rank (`W`, over the full $2^m$ tie-aware sign-flip null, zero normal approximation)**, and 3-seed paired (`S3`) tests.

<p align="center">
  <img src="paper/figures/fig2_five_benchmark_sweep.png" alt="Master 5-Benchmark Evaluation Sweep" width="96%"/><br/>
  <sub><i>Figure 2: Master hardened 5-benchmark sweep comparing Flat LeWM, matched 3-seed 4,000-episode k=8 ShortHops re-implementation (Push-T and primary TwoRoom Held-Out) and strongest matched ShortHops-Adapt arms (AntMaze, Cube RH=2, FourRoom), reproduced & published multi-level H-JEPA/HWM, and zero-graph Zoom-JEPA.</i></sub>
</p>

| Benchmark *(Protocol)* | Flat LeWM *(Frozen 1-Lvl)* | ShortHops (re-impl.) / ShortHops-Adapt *(Graph)* | H-JEPA / HWM *(Repro / Published)* | **Zoom-JEPA v2 *(Frozen 1-Lvl · 0-Graph)*** | Key Verified Comparisons *(95% Boot CI)* |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Push-T** *(h=75, n=100, 4k 3v3 & 2k)* | 16.0% <br> `[9.0, 23.0]` | **61.7 ± 0.9%** re-impl. ($k=8$, **4k**, 3-seed, 101k) <br> `[54.0, 69.3]` · *57.0% (2k); 58.0% ($k=1$)* | — | **70.3 ± 1.5%** *(4k, 3-seed, adaptive)* <br> `[63.7, 76.7]` · *67.3% (2k); RH5 61.0%* | **+54.3 pp** `[+44.7, +63.7]` vs. Flat ($p=3.34\times10^{-19}$) <br> **+8.7 pp** `[+1.0, +16.3]` vs. 3-seed re-impl. 4k (`T100` $p=0.0261$, W $p=0.0286$, `S3` $p=0.0229$; lower CI near zero; strict RH=5 +4.0 pp NS) |
| **TwoRoom Held-Out** *(`s1337`, PRIMARY, 4k 3v3)* <br> *Dev (`s42`, 4k 3v3):* | 31.0% `[22.0, 40.0]` <br> *Dev:* 30.0% | **64.3 ± 1.9%** re-impl. ($k=8$, **4k**, 3-seed, 76k) <br> `[57.3, 71.3]` · *Dev 4k: 67.7 ± 1.8% `[60.7, 74.3]`* <br> *2k: 69.0% held-out / 65.0% dev* | — | **89.0 ± 1.2%** *(4k, 0-retrain)* `[84.3, 93.3]` <br> *Dev 4k:* **81.7 ± 0.9%** `[74.7, 88.0]` <br> *2k: 83.3% held-out / 82.0% dev* | **+24.7 pp** `[+17.3, +32.0]` vs. 3-seed re-impl. 4k (`T100` $p=2.88\times10^{-9}$, W $p=2.71\times10^{-9}$, `S3` $p=0.0141$) <br> *Dev 4k:* **+14.0 pp** `[+7.0, +21.0]` ($p=0.000171$, W $p=0.000327$, `S3` $p=0.0117$) |
| **Visual AntMaze** *(3-seed, 350 st)* | 16.7 ± 1.8% <br> `[10.0, 24.0]` | **87.3 ± 3.5%** Adapt ($k=1, h_4$ NV) `[81.3, 92.7]` <br> **83.3 ± 3.7%** Adapt ($k=8, h_4$ NV, 649 s) `[76.7, 90.0]` <br> *79.3% TV (500k = 24.7% cap)* | H-JEPA-3: 67.3 ± 5.7% `[58.7, 75.3]` <br> *Pub: 73.3 ± 3.5%* | **86.0 ± 4.2%** *(v2, 0-Graph)* `[80.7, 91.3]` <br> **84.7 ± 1.8%** *(v3, Offl. Stitched)* `[77.3, 91.3]` | **+18.7 pp** `[+8.0, +29.3]` vs. H-JEPA-3 repro (`T50` $p=0.00114$, W $p=0.000870$, `S3` $p=0.00881$) <br> **Clean tie** vs. $k=8, h_4$ (+2.7 pp `[−6.0, +11.3]`, $p=0.569$, W $p=0.623$) & $k=1, h_4$ ($p=0.719$) |
| **OGBench-Cube** *(H-JEPA 20-st pickup, 3-seed, `bs=1`)* | 23.3 ± 2.4% *(RH2)* <br> 26.7 ± 1.8% *(RH1)* | **53.3 ± 4.1%** Adapt ($k=8$ NV, RH2, 402k) `[44.0, 62.0]` <br> **62.7 ± 4.1%** Adapt ($k=8$ NV, RH1, 308 s) `[53.3, 71.3]` <br> *18.0% ($h_5/m_2, H=4$: 2.2% wp, flat); 5.3% TV* | H-JEPA-4: 54.0 ± 7.6% *(RH2)* <br> 31.3 ± 2.7% *(RH1)* <br> *Pub: 62.7 ± 2.4%* | **73.3 ± 2.7%** *(Strict RH=2, 210 s)* `[66.0, 80.7]` <br> **80.0 ± 3.1%** *(Matched RH=1, 228 s)* `[73.3, 86.0]` | **ShortHops-Adapt $k=8$ >2× Flat** (53.3% / 62.7%); Zoom adds **+20.0 pp** `[+9.3, +30.0]` at RH=2 ($p=0.000437$, W $p=0.000693$) & **+17.3 pp** `[+8.7, +26.0]` at RH=1 ($p=0.000333$, W $p=0.000402$, sign $p=0.000277$, `1.35×` faster); **+10.6 pp** vs. Pub H-JEPA-4 (Welch $p=0.0420$) |
| **FourRoom Distractors** *(3-seed, 210 st)* | 38.7 ± 7.7% *(L2)* <br> 98.0 ± 1.2% *(QM)* | **100.0 ± 0.0%** Adapt ($k=8, h_5$ TV, 84.3 st, 304k) <br> `[100.0, 100.0]` · *98.7% ($k=1, h_4$ TV); 96.0% NV* | H-JEPA-3: 95.3% / *Pub 96.0%* <br> HWM-3: 97.3% / *Pub 99.3%* | **98.7 ± 0.7%** *(L2Cost)* `[96.7, 100.0]` <br> **100.0 ± 0.0%** *(QM-Cost, 126.8 st)* `[100.0, 100.0]` | **+4.7 pp** `[+2.0, +8.0]` & −46.4 st vs. H-JEPA-3 ($p=0.00683$, W $p=0.0156$); −40.2 st vs. repro HWM-3 (accuracy tie on exact W $p=0.125$) <br> **Exact ceiling tie** `[0.0, 0.0]` vs. $k=8$ Adapt TV (+42.6 st, 0 graph vs. 304k nodes) |

---

## Three Core Scientific & Methodological Findings

### 1. Multimodal Flow Beats Deterministic MSE Across Every Non-Ceiling Task (4-for-4 Non-Ceiling)
Replacing `ConditionalMidpointFlow` ($K=8$) with `DeterministicMSEMidpoint` drops success by **−8.0 to −13.3 pp** on every non-ceiling task: Push-T (`74.0% → 62.0%`, $p=0.0357$), TwoRoom (`83.0% → 75.0%`, $p=0.1686$, paired s42 Flow vs. MSE, $\epsilon_{\mathrm{rev}}=0$), Visual AntMaze (`86.0% → 75.3%`, `[+2.0, +19.3]`, $p=0.0279$; note `bs=5` vs. `bs=10`), and OGBench-Cube (`73.3% → 60.0%`, `[+5.3, +22.0]`, $p=0.00363$, while cutting seed SE more than in half from 7.2% to 2.7%).

### 2. The Differentiable QM-Cost Regime Law (`+59.3 pp` vs. `−23.3 pp`)
Reusing the exact same frozen $d_\theta^2$ as local MPC terminal cost (zero retraining) reveals a razor-sharp mechanistic boundary:
- **Distractor-dominated navigation (FourRoom):** Swapping L2 for QM-Cost inside *Flat* LeWM ($H=23$) lifts success by **+59.3 pp** (`38.7% → 98.0%`, Boot95 `[+50.0, +68.7]`, 89W/0L, $p=1.04\times10^{-16}$), and with Zoom-JEPA reaches **100.0% (150/150)** while running 1.66× faster and 46.1 steps shorter than Flat+QM.
- **Distractor-free precision control (Cube & AntMaze):** That exact same block-quantized temporal invariance discards sub-block spatial gradients, **degrading** OGBench-Cube by **−23.3 pp** at $\mathrm{RH}=2$ (`73.3% → 50.0%`, $p=3.79\times10^{-5}$) and **−20.7 pp** at $\mathrm{RH}=1$, and AntMaze by **−7.3 pp** (`86.0% → 78.7%`).  
*Rule of thumb:* Always use $d_\theta$ for global subgoals; use QM-Cost inside local MPC when distractors pollute L2, and keep Euclidean L2 when clean encoders carry millimeter-scale geometry.

### 3. Two Hard-Won Methodological Diagnostics (Geodesic Scale Compression + Primary Held-Out TwoRoom & 3-Way Veto Audit)
- **Geodesic Scale Compression (`+50.0 pp`, zero retraining) + Primary Held-Out TwoRoom (`89.0%` vs. `64.3%` at 4k):** Denser offline data on TwoRoom Dev (`split_seed=42`) shrunk our learned quasimetric diameter ($\bar{d}_{\theta,\mathrm{rand}}$: `6.12 → 4.28`), causing inverted data scaling (`33.0%` on 100% data < `69.0%` on 25% data) against a fixed $h_{\max}=5.5$. Calibrating thresholds to $0.55\,\bar{d}_{\theta,\mathrm{rand}}$ on the exact same saved checkpoint jumped TwoRoom Dev from **33.0% → 83.0%** ($p=1.65\times10^{-13}$). To rule out dev-split overfitting, we promoted a brand-new, strictly disjoint 100-episode **TwoRoom Held-Out** split (`split_seed=1337`, zero retraining and zero retuning) as our primary TwoRoom benchmark: **Zoom-JEPA v2 reaches 89.0 ± 1.2%** `[84.3, 93.3]` (4k) vs. 3-seed `ShortHops (re-impl., k=8, 4k)` **64.3 ± 1.9%** `[57.3, 71.3]` (`+24.7 pp`, Boot95 `[+17.3, +32.0]`, $p=2.88\times10^{-9}$, W $p=2.71\times10^{-9}$, `S3` $p=0.0141$; at 2k: **83.3 ± 1.2%** vs. **69.0%**, `+14.3 pp`, $p=0.00432$) and **31.0%** Flat.
- **3-Way ShortHops / ShortHops-Adapt Veto & Attachment Audit (`k=8` & `4k` Parity):**
  1. Approximating ShortHops' post-solver cost veto with a pre-planner L2 distance proxy sabotaged AntMaze by **−36.7 pp** (`50.7%` Proxy vs. `87.3%` No-Veto).
  2. Upgrading `ShortHops-Adapt` to `k=8` attachment + `dg/d1` charging **more than doubled** Flat Cube planning (`23.3% → 53.3%` at `RH=2`; `26.7% → 62.7%` at `RH=1`, doubling `k=1` No-Veto `26.7% → 53.3%`, $p=5.26\times10^{-6}$), lifted FourRoom `ShortHops-Adapt` True-Veto to **100.0% (150/150)** in 84.3 steps, and reached **83.3%** on matched AntMaze (`hop=4 = H=4`, unbounded Dijkstra)—while zero-graph Zoom-JEPA adds a further **+20.0 pp** (RH=2) and **+17.3 pp** (RH=1, `1.35×` faster) via continuous latent subgoal synthesis. Under Oved & Wolf's published `hop=5, margin=2` trigger on 20-step Cube goals (`H=4`), waypoints fire on only `2.2%` (`10/450`) of steps so that arm effectively reduces to direct `H=4` flat planning (`18.0%` vs. `23.3%` Flat).
  3. Under our unregularized 2-step (`H=2`, `action_cost_weight=0`) 3D Cube `GradientSolver` configuration, `AdamW` adversarially exploits predictor blind spots, driving median direct cost ~3× below threshold (`12.3–15.2` vs. `38.8–44.8`) and firing **90.7% false vetoes**—collapsing that Cube True-Veto arm to **5.3%** (strictly scoped to this unregularized 3D `H=2` setup; contrast Table 7 of Oved & Wolf (2026), where their hop planner works cleanly with H-JEPA's `GradientSolver` on Push-T at 56.0% vs. 42.7% flat, plus our matched `k=1` CEM Push-T `+10.0 pp` at `h=75` / `+12.0 pp` at `h=25` and matched `k=1, h4` FourRoom `+2.7 pp` gains).

---

## Late-2026 Landscape Context

External rows are published numbers under their authors' reported protocols and dispersion conventions (SE vs. SD explicitly noted) for landscape context alongside our 3-seed evaluations:

| Method *(Regime)* | Backbone | Graph Mem. | Visual AntMaze | OGBench-Cube | FourRoom Dist. |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Flat LeWM** *(our 3-seed repro)* | Frozen 1-Lvl | $O(1)$ | 16.7 ± 1.8% *(SE)* | 23.3 ± 2.4% *(SE)* | 38.7 ± 7.7% *(SE)* |
| **EKR on LeWM** *(Zhao et al., 2026; pub.)* | Frozen 1-Lvl *(0-train)* | $O(1)$ | 30.0 ± 9.2% *(SD)* | 39.3 ± 7.6% *(SD)* | 62.7 ± 5.8% *(SD)* |
| **T2G on LeWM** *(Yu & Ye, 2026; pub.)* | Frozen 1-Lvl *(0.18M)* | $O(1)$ | 58.7 ± 2.4% *(SE)* | 63.3 ± 0.7% *(SE)* | 78.7–81.3 ± 2.9% *(SE)* |
| **ShortHops-Adapt** *(our 3-seed audit)* | Frozen 1-Lvl *(0-train)* | $O(N)$ *(304k–500k)* | **87.3 ± 3.5%** *($k=1, h_4$ NV)* <br> **83.3 ± 3.7%** *($k=8, h_4$ NV)* | 53.3 ± 4.1% *($k=8$ NV, RH2)* <br> **62.7 ± 4.1%** *($k=8$ NV, RH1)* | **100.0 ± 0.0%** *($k=8, h_5$ TV)* |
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
# QM-Cost gradients, k=8 ShortHops attachment + dg/d1 charging, unbounded Dijkstra,
# 2k & 4k zero-leakage episode disjointness, and True Exact-Veto logic (21/21 unit tests)
pytest tests/ -v
```

### 2. Regenerate `verified_facts.json` & All 6 Publication Figures Locally from Audited JSON Summaries

Every headline metric, 10,000-resample episode bootstrap 95% CI, exact big-integer DP Wilcoxon signed-rank p-value, and figure in the paper can be regenerated locally from [`results/`](results/) (174 auditable JSON summaries) and cross-checked against [`paper/verified_facts.json`](paper/verified_facts.json) (48 assertions):

```bash
# Recompute all statistics, bootstrap CIs & exact DP Wilcoxon p-values from results/ (bit-exact)
python paper/build_verified_facts.py

# Verify all 48 headline metrics (<= 0.02 pp) & regenerate Figures 1–6 (PNG + vector PDF)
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

### 4. Full Clean-Room Cloud Reproduction (Modal A100-40GB · `$72.54` Total Research Spend)

Install Modal (`pip install -e ".[modal]"` and `modal setup`), then run the topologically ordered **Core Headline Reproduction** below from a blank Modal volume (zero missing prerequisites and zero shared-weight write races; every subcommand, flag, and config path is verified directly against `scripts/modal_zoom_*.py` and [`configs/`](configs/)):

#### Core Headline Reproduction (Reproduces All Tables 1–7 & Figures 1–5)

```bash
# 1. Push-T & TwoRoom (quentinll/lewm-{pusht,tworooms} checkpoints & HDF5 — 2k, Held-Out s1337, matched 3-seed 4k)
python scripts/modal_zoom_jepa.py stage --envs pusht tworoom
python scripts/modal_zoom_jepa.py encode --envs pusht tworoom
python scripts/modal_zoom_jepa.py run --jobs-file configs/zoom_jepa_jobs.json
python scripts/modal_zoom_jepa.py harden --jobs-file configs/harden_pusht_tworoom_all.json
python scripts/modal_zoom_jepa.py harden --jobs-file configs/w7_pusht_tworoom_p1.json
python scripts/modal_zoom_jepa.py harden --jobs-file configs/w7_tworoom_fresh_s43_s44.json
python scripts/modal_zoom_jepa.py encode-4k --envs pusht tworoom
python scripts/modal_zoom_jepa.py harden --jobs-file configs/w8_pusht_tworoom_4k.json
python scripts/modal_zoom_jepa.py harden --jobs-file configs/w9_shorthops_4k_multiseed.json

# 2. Visual AntMaze (jepa-world-models/h-jepa checkpoints & HDF5; encode s42 produces both ant_lewm & ant_hjepa_l3 caches)
python scripts/modal_zoom_antmaze.py stage --seeds 42 43 44
python scripts/modal_zoom_antmaze.py encode --seed 42
python scripts/modal_zoom_antmaze.py encode-multi --seeds 43 44
python scripts/modal_zoom_antmaze.py run --jobs-file configs/zoom_antmaze_baselines.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/zoom_antmaze_s43_s44_baselines.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/zoom_antmaze_challengers.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/zoom_antmaze_s43_s44_challengers.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/w7_antmaze_k8_h4.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/harden_antmaze_all.json

# 3. OGBench-Cube (jepa-world-models/h-jepa checkpoints & eval tasks; encode-all streams quentinll/lewm-cube HDF5)
python scripts/modal_zoom_cube.py stage --seeds 42 43 44
python scripts/modal_zoom_cube.py encode-all --seeds 42 43 44
python scripts/modal_zoom_cube.py run --jobs-file configs/zoom_cube_s42_baselines.json
python scripts/modal_zoom_cube.py run --jobs-file configs/zoom_cube_s43_s44_baselines.json
python scripts/modal_zoom_cube.py run --jobs-file configs/zoom_cube_3seed_challengers.json
python scripts/modal_zoom_cube.py run --jobs-file configs/zoom_cube_3seed_adaptive_rh1.json
python scripts/modal_zoom_cube.py run --jobs-file configs/harden_cube_all.json
python scripts/modal_zoom_cube.py run --jobs-file configs/w7_cube_p1.json
python scripts/modal_zoom_cube.py run --jobs-file configs/w7_cube_k8_rh1.json

# 4. FourRoom Distractors (jepa-world-models/h-jepa checkpoints & HDF5; s42 -> s43/44 order avoids shared-weight races)
python scripts/modal_zoom_fourroom.py stage --seeds 42 43 44
python scripts/modal_zoom_fourroom.py encode-all --seeds 42 43 44
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s42_baselines.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s43_s44_flat.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s43_s44_hierarchical.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s42_challengers.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s43_s44_challengers_and_qm.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s43_s44_qmcost.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/harden_fourroom_all.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/w7_fourroom_p2.json
```

#### Optional Secondary Diagnostics, Veto Audits & Canonical Rollout GIFs (Run After Core)

```bash
# Scale-compression / Push-T No-Veto audit (Fig. 5a-b), k=8 h=5 AntMaze, verbatim bs=1 H-JEPA, k=1 True-Veto & FourRoom h=2
python scripts/modal_zoom_jepa.py v2-audit --envs tworoom pusht
python scripts/modal_zoom_antmaze.py run --jobs-file configs/w7_antmaze_p2.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/harden_antmaze_shorthops_trueveto.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/zoom_antmaze_hjepa_verbatim.json
python scripts/modal_zoom_cube.py run --jobs-file configs/harden_cube_shorthops_trueveto.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/harden_fourroom_shorthops_trueveto.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s42_qmcost.json

# Canonical 4-panel rollout GIFs (requires saved s42 weights from Core)
python scripts/modal_zoom_jepa.py render-gifs-v2 --envs pusht tworoom --out-dir results/gifs_v2
python scripts/modal_zoom_antmaze.py gifs --tasks 10 34 --seed 42 --eval-budget 350 --gif-subdir gifs_v2 --out-dir results/gifs_v2
python scripts/modal_zoom_cube.py gifs --tasks 40 41 42 43 44 45 46 47 48 49 --render-tasks 46 --seed 42 --eval-seed 82 --eval-budget 30 --zoom-rh 2 --gif-subdir gifs_v2 --out-dir results/gifs_v2
python scripts/modal_zoom_fourroom.py gifs --tasks 16 --seed 42 --eval-budget 210 --use-qm-cost --gif-subdir gifs_v2 --out-dir results/gifs_v2
```

*(Set `ZOOM_JEPA_MODAL_VOLUME` to customize the persistent Modal volume name; defaults to `zoom-jepa-vol`.)*

---

## Repository Structure

```text
zoom-jepa/
├── assets/gifs/           # 5 logged-matched closed-loop rollout comparison GIFs (k=8 / 4k runs)
├── configs/               # Exact 41 benchmark, hardening, k=8 parity, matched-control & 4k multi-seed JSON manifests
├── docs/                  # Ready-to-enable GitHub Pages site (https://et0x.github.io/zoom-jepa/)
├── paper/                 # Full manuscript (25-pp PDF, HTML, MD, LaTeX + main.bbl, 38-ref BibTeX, figures)
│   ├── figures/           # All 6 ZLab-styled publication figures (PNG + vector PDF)
│   ├── build_verified_facts.py  # Recomputes verified_facts.json (bootstrap 95% CIs + exact DP Wilcoxon)
│   └── verified_facts.json# Single source of truth (schema 2.5-exact-wilcoxon)
├── results/               # 174 compact auditable raw JSON evaluation summaries (< 480 KiB total)
├── scripts/               # 4 standalone Modal A100-40GB runners (Push-T/TwoRoom, AntMaze, Cube, FourRoom)
├── src/zoom_jepa/         # Core package: models.py, planners.py, graph.py (k=8 + dg/d1), stitching.py, runners
├── tests/                 # 21 standalone unit tests (quasimetric axioms, flow, QM-Cost, k=8 parity, 4k disjointness)
├── CITATION.cff           # Machine-readable citation metadata
├── LICENSE                # MIT License
└── pyproject.toml         # Clean standalone Python package definition
```

---

## Citation

If you find Zoom-JEPA, the QM-Cost Regime Law, or our ShortHops veto & attachment audits helpful in your work, please cite:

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
