<div align="center">

# Think Coarse, Act Fine

### Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models (**Zoom-JEPA**)

**Michael Jon Scott**  
*Independent Researcher*  
[Email](mailto:scomijo@gmail.com) · [X (`@neur0mancy`)](https://x.com/neur0mancy) · [Project Page](https://et0x.github.io/zoom-jepa/)

[Paper (PDF)](paper/Zoom_JEPA_Michael_Jon_Scott.pdf) · [Read online](https://et0x.github.io/zoom-jepa/paper.html) · [Results](paper/verified_facts.json) · [MIT license](LICENSE)

</div>

Zoom-JEPA learns to propose intermediate goals for a frozen visual world model. It trains two small networks on cached observations and uses them to plan without searching a replay graph at test time.

## Rollouts

These selected trials show how the planners approach the same goal. The Cube animation shows the seed 42 outcome for task 46. H-JEPA-4 also missed this task on seed 44 and solved it on seed 43. The AntMaze example uses the offline-stitched v3 model. The main comparison below uses v2.


<table>
  <tr>
    <td width="50%" align="center">
      <b>Push-T (2D Contact Pushing · 75-step Goal · 4k · Ep #3151, t<sub>0</sub>=50)</b><br/>
      <img src="assets/gifs/pusht_rollout.gif" alt="Push-T 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat LeWM: FAIL (150 st) · ShortHops (re-impl., k=8, 4k): SOLVED (50 st) · <b>Zoom-JEPA v2 (4k, graph-free): SOLVED (47 st)</b></sub>
    </td>
    <td width="50%" align="center">
      <b>Visual AntMaze (3D 8-DOF · 350-step Budget · Task #10)</b><br/>
      <img src="assets/gifs/antmaze_rollout.gif" alt="Visual AntMaze 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat: FAIL (8.5 m) · ShortHops-Adapt (k=8, 500k graph): SOLVED (131 st) · H-JEPA-3: SOLVED (219 st) · <b>Zoom-JEPA v3 (graph-free): SOLVED (195 st)</b></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>OGBench-Cube (3D UR5e Manipulation · 30-step Budget · Task #46)</b><br/>
      <img src="assets/gifs/cube_rollout.gif" alt="OGBench-Cube 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat / ShortHops-Adapt (k=8, 402k graph) / H-JEPA-4: FAIL · <b>Zoom-JEPA v2 (graph-free): SOLVED (14 st)</b></sub>
    </td>
    <td width="50%" align="center">
      <b>FourRoom Distractors (Teleporting Distractor · 210-step · Task #16)</b><br/>
      <img src="assets/gifs/fourroom_rollout.gif" alt="FourRoom Distractors 4-panel rollout comparison" width="100%"/><br/>
      <sub>Flat: FAIL · ShortHops-Adapt (k=8, 304k graph): SOLVED (79 st) · H-JEPA-3: SOLVED (150 st) · <b>Zoom-JEPA v2 QM-Cost (graph-free): SOLVED (127 st)</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <b>TwoRoom Held-Out (split_seed=1337 · sat = 0.881 · 75-step Goal · 4k · Ep #2030)</b><br/>
  <img src="assets/gifs/tworoom_rollout.gif" alt="TwoRoom Held-Out 4-panel rollout comparison" width="66%"/><br/>
  <sub>Flat LeWM: FAIL (150 st) · ShortHops (re-impl., k=8, 4k, 76k graph): SOLVED (48 st) · <b>Zoom-JEPA v2 (4k, graph-free): SOLVED (76 st)</b></sub>
</p>

## How it works

A short-horizon controller can make progress toward a nearby target even when the final goal is far away. Zoom-JEPA estimates the distance to that goal in action blocks. If the target is too far away, a conditional flow proposes eight midpoints. The planner scores both legs of each route, keeps the selected midpoint on a stack and repeats the procedure for the next leg. A local controller optimizes actions toward the nearest target.

The distance and midpoint models together have 12.15 to 12.74 million trainable parameters. The encoder and dynamics predictor stay frozen. Version 2 trains on within-episode transitions. Version 3 also uses an offline graph to construct training pairs.

![How Zoom-JEPA selects a local target](paper/figures/fig1_method_overview.png)

## Results

Success rates below come from our runs. The final column gives the difference between Zoom-JEPA and the graph planner in percentage points, with a paired 95% bootstrap interval where outcomes vary. RH is the number of five-step action blocks executed before replanning.

| Task | Flat LeWM | Graph planner (k=8) | Zoom-JEPA v2 | Difference (pp) |
| --- | ---: | ---: | ---: | ---: |
| Push-T, 75 steps | 16.0% | 61.7% | 70.3% | +8.7 [1.0, 16.3] |
| TwoRoom, held out, 75 steps | 31.0% | 64.3% | 89.0% | +24.7 [17.3, 32.0] |
| Visual AntMaze | 16.7% | 83.3% | 86.0% | +2.7 [-6.0, 11.3] |
| Cube, RH2 | 23.3% | 53.3% | 73.3% | +20.0 [9.3, 30.0] |
| Cube, RH1 | 26.7% | 62.7% | 80.0% | +17.3 [8.7, 26.0] |
| FourRoom Distractors | 38.7% (L2) | 100.0% | 100.0% (QM-Cost) | 0.0 (150/150 each) |

**Push-T and TwoRoom.** We compare our ShortHops reimplementation and Zoom-JEPA on 100 episodes with three planner seeds, one released LeWM checkpoint per environment and 4,000 training episodes. Flat MPC uses one seed. [Oved and Wolf](https://arxiv.org/abs/2612.11606) report 73.7% and 85.0% under their own protocol, averaging over three world-model seeds. Those are separate experiments. Our intervals resample tasks and condition on the seeds we ran.

**AntMaze, Cube and FourRoom.** We use three checkpoint seeds and 50 tasks per environment. ShortHops-Adapt is our gradient-solver adaptation. The table uses four-block hops without a veto on AntMaze, two-block hops without a veto on Cube and five-block hops with a veto on FourRoom. The AntMaze graph is capped at 500,000 of 2,025,000 blocks. Its one-attachment, two-pass control reaches 87.3%. On FourRoom the graph planner takes fewer steps to reach the goal (84.3 versus 126.8).

![Success by task and planner](paper/figures/fig2_five_benchmark_sweep.png)

### What changes the comparison

- **Replanning frequency.** Push-T uses an adaptive horizon. With a fixed RH5, 2,000 training episodes and one seed, the difference is 4 points (61% versus 57%, p = 0.585).
- **Calibration.** We chose the 0.55 distance multiplier on TwoRoom Dev and reused the saved weights on 100 different episodes. These exclude all planner training and development episodes. Shared action and proprioception normalization uses the full dataset.
- **Midpoint selection.** The flow planner samples eight candidates. The deterministic baseline has fewer parameters and makes one prediction. The AntMaze batch sizes also differ.
- **Local cost.** With QM-Cost, flat planning reaches 98.0% on FourRoom. The same change lowers Zoom-JEPA success from 73.3% to 50.0% on Cube at RH2.
- **Cube veto.** Under our unregularized gradient solver with k=8, H=2 and m=1, the veto selected the direct plan on 400/441 eligible decisions (90.7%). Success was 8/150 with the veto and 80/150 without it. The logs cannot tell us which individual decisions were mistakes.

See [the paper](paper/PAPER.md) for per-seed results, comparisons with hierarchical models, and the limits of the statistical tests.

## Quickstart

### 1. Local Install & Standalone Unit Tests

```bash
git clone https://github.com/et0x/zoom-jepa.git
cd zoom-jepa
pip install -e ".[dev,paper]"

# Run the CPU tests for the models, planner, split logic and solver wrappers.
pytest tests/ -v
```

### 2. Rebuild the results and figures

The repository includes evaluation summaries, rollout GIFs and lossless final frames. The following commands use those files locally. The paper text and tables are maintained separately.

```bash
# Recompute the statistics and check the reference values.
python paper/build_verified_facts.py

# Check the plotted values and rebuild the six PNG and PDF figure pairs.
python paper/make_figures.py
```

### 3. Minimal Python Usage

```python
import torch
from zoom_jepa import QuasimetricStepDistance, ConditionalMidpointFlow, ZoomJEPAPlanner

# Wrap any frozen single-level JEPA latent space (e.g., D=192 or D=384)
dist_model = QuasimetricStepDistance(latent_dim=192, rev_leak=0.05)
flow_model = ConditionalMidpointFlow(latent_dim=192)

# Distance is directional and satisfies the triangle inequality.
# d(z_a, z_c) <= d(z_a, z_b) + d(z_b, z_c)
planner = ZoomJEPAPlanner(
    dist_model=dist_model,
    mid_model=flow_model,
    d1_ref=4.53,
    d_rand_ref=19.91,
    qm_d_rand=5.74,  # example mean learned distance between random training pairs
)
planner.reset_episode(z_goal=torch.randn(1, 192))
proposal = planner.propose_subgoal(z_cur=torch.randn(1, 192))
print(proposal.target_emb.shape, proposal.horizon_eff, proposal.zoom_depth)
```

### 4. Rerun the experiments on Modal

The commands below launch paid GPU jobs. Use a separate checkout and a new Modal volume to avoid overwriting the archived results. Install the runner with `pip install -e ".[modal]"` and authenticate with `modal setup`. The original GPU time cost an estimated USD 72.54 at the recorded rate. A new run depends on upstream code, dataset and checkpoint availability, and current prices.

Run the main jobs first. Some ablations and plots also require the diagnostics below. The historical 13-task AntMaze timing sample is included in the archive and has no separate job in this recipe.

#### Training and main comparisons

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

#### Diagnostics and rollout rendering

Three sets of early jobs have `exactveto` in their IDs but never selected the direct plan. The AntMaze jobs in `harden_antmaze_all.json` and the Cube and FourRoom jobs below use `legacy_no_veto` to keep that extra solver call and retain the waypoint. The `trueveto` configs use the corrected cost calculation. The historical summaries retain their original metadata.

```bash
# Scale calibration and alternative graph planner settings
python scripts/modal_zoom_jepa.py v2-audit --envs tworoom pusht
python scripts/modal_zoom_antmaze.py run --jobs-file configs/w7_antmaze_p2.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/harden_antmaze_shorthops_trueveto.json
python scripts/modal_zoom_antmaze.py run --jobs-file configs/zoom_antmaze_hjepa_verbatim.json
python scripts/modal_zoom_cube.py run --jobs-file configs/harden_cube_shorthops_exactveto.json
python scripts/modal_zoom_cube.py run --jobs-file configs/harden_cube_shorthops_trueveto.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/harden_fourroom_shorthops_exactveto.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/harden_fourroom_shorthops_trueveto.json
python scripts/modal_zoom_fourroom.py run --jobs-file configs/zoom_fourroom_s42_qmcost.json

# Rollout rendering uses saved seed 42 weights.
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
|-- assets/gifs/           # Selected simulator rollouts
|-- configs/               # Job configurations
|-- docs/                  # GitHub Pages site
|-- paper/                 # Paper, bibliography, analysis and figure scripts
|-- results/               # Raw summaries, rollout manifest and final frames
|-- scripts/               # Modal runners
|-- src/zoom_jepa/         # Models, planners and evaluation code
|-- tests/                 # CPU tests
├── CITATION.cff           # Machine-readable citation metadata
├── LICENSE                # MIT License
└── pyproject.toml         # Package definition
```

---

## Citation

If you use this work, please cite the paper.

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
