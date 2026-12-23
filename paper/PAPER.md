# Think Coarse, Act Fine: Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models

**Michael Jon Scott**  
Independent Researcher · [`scomijo@gmail.com`](mailto:scomijo@gmail.com) · [X: `@neur0mancy`](https://x.com/neur0mancy)  
**Code:** [https://github.com/et0x/zoom-jepa](https://github.com/et0x/zoom-jepa) · **Project Page:** [https://et0x.github.io/zoom-jepa/](https://et0x.github.io/zoom-jepa/)

---

## Abstract

How far can a planner get with a frozen visual world model and no retrieval graph? Zoom-JEPA learns a directed distance between latent states and a conditional flow that samples intermediate goals. At each replan it subdivides the route until the next target is within the local planner's estimated reach. We evaluate this approach on five simulated control tasks. On 75-step Push-T and held-out TwoRoom, Zoom-JEPA succeeds on 70.3% and 89.0% of trials, compared with 61.7% and 64.3% for our ShortHops reimplementation. Both methods use 4,000 training episodes and three planner seeds per environment. On Cube, success reaches 73.3% when replanning every two action blocks, compared with 53.3% for our graph adaptation at the same frequency. The gap on AntMaze is uncertain, and both methods solve all 150 FourRoom trials. The largest gains from changing the local cost occur on FourRoom, where even flat planning reaches 98.0% with the learned distance. These results separate the contribution of intermediate goals from that of the local objective.

---

## 1. Introduction

In TwoRoom, a planner can move closer to the goal in image space while walking into a wall. The useful target may be a doorway that lies off the direct path. Can a planner find that target from a frozen visual representation without searching a stored set of trajectories?

Flat model predictive control (MPC) in a joint-embedding predictive architecture (JEPA, LeCun, 2022, Assran et al., 2023, Zhou et al., 2025, Maes et al., 2026) optimizes a finite window of actions toward a goal image. It executes a prefix, observes the new state and replans. In our Push-T and TwoRoom experiments the window spans five blocks of five simulator steps each. As the goal offset increases from 25 to 75 steps, success falls from 79% to 16% on Push-T and from 82% to 30% on TwoRoom Dev.

H-JEPA (Zhang et al., 2026) learns a hierarchy of predictors during pretraining. ShortHops (Oved & Wolf, 2026) instead builds a graph over offline observations and retrieves waypoints at planning time. A learned waypoint sampler offers a third option. It requires additional training but can discard the trajectories before deployment.

![Overview of Zoom-JEPA versus flat single-level MPC](figures/fig1_method_overview.png)
*Figure 1: Flat MPC targets the final observation at each replan. Zoom-JEPA samples candidate midpoints, selects a shorter segment and passes its target to the same local solver.*

We first check whether nearby embeddings correspond to nearby physical states. On AntMaze, the mean physical distance to latent neighbors is 13.6 cm, compared with 9.32 m for random pairs. Local position is therefore recoverable in these examples, even when distance to a remote goal gives poor guidance.

Zoom-JEPA uses two networks trained on frozen embeddings. One estimates how many action blocks separate two observations in a given direction. The other samples possible midpoints along that route. The planner uses the distance estimates to rank the samples and decide when to hand the next target to the local solver (Figure 1).

We compare learned and retrieved waypoints, vary how often the controller replans and test the learned distance as a local cost. The last comparison matters for interpreting success on FourRoom. Much of the improvement there is available without recursive planning.

---

## 2. Why Flat Planning Breaks

A visual JEPA world model pairs an encoder $E_\phi$ mapping an observation $o_t$ (RGB pixels, optionally concatenated with proprioception) to a latent vector $z_t \in \mathbb{R}^D$ with an action-conditioned predictor $P_\phi$ forecasting future latents $k$ steps ahead. Following `stable-worldmodel` and LeWM (Maes et al., 2026a,b), each planning step operates on a temporal action block of $B = 5$ consecutive environment steps.

To reach a goal image $o_{\mathrm{goal}}$ encoded as $z_{\mathrm{goal}} = E_\phi(o_{\mathrm{goal}})$, flat MPC optimizes an $H$-block action sequence $a_{0:H-1}$ to minimize terminal squared Euclidean distance between predicted latents $\hat{z}_k$ and $z_{\mathrm{goal}}$:

$$\min_{a_{0:H-1}} \; \sum_{k = H - W + 1}^{H} \left\| \hat{z}_k(z_t, a_{0:k-1}) - z_{\mathrm{goal}} \right\|_2^2, \tag{1}$$

where $W \ge 1$ is a short terminal cost window (`cost_last_n`, typically $W=1$ for Cross-Entropy Method search (CEM; Rubinstein, 1999) and $W=2$ for gradient shooting). The planner executes the first $\mathrm{RH}$ action blocks (the receding horizon), re-observes $o_{t + \mathrm{RH} \cdot B}$, and replans.

Two effects can limit a longer planning window. Prediction errors can accumulate over successive transitions, and the latent distance to a distant goal may change little as the agent moves (Oved & Wolf, 2026). We summarize the latter effect by $\mathrm{sat}=d_1/d_{\mathrm{rand}}$, the ratio of the mean Euclidean distance over one action block to that between random states. Values near one indicate weak separation between the two scales.

| Benchmark (Frozen LeWM) | $D$ | $d_1$ | $d_{\mathrm{rand}}$ | $\mathrm{sat} = d_1/d_{\mathrm{rand}}$ | Physical $k$-NN (vs. Rand.) | Val Spearman (L2 → $d_\theta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Push-T (`PushT-v1`) | 192 | 4.99 | 19.78 | 0.252 | n/a (224×224 RGB) | $0.541 \to \mathbf{0.907}$ |
| TwoRoom (`TwoRoom-v1`) | 192 | 17.17 | 19.54 | **0.879** | n/a (224×224 RGB) | $0.414 \to \mathbf{0.955}$ |
| Visual AntMaze | 384 | 12.89 | 27.00 | 0.478 | **13.6 cm** (vs. 9.32 m; 68×) | $0.568 \to \mathbf{0.651}$ |
| OGBench-Cube | 192 | 4.53 | 19.91 | 0.227 | **7.3 mm** (vs. 242 mm; 33×) | $0.608 \to 0.571$ (block-quant.) |
| FourRoom Distractors | 192 | 8.90 | 19.62 | 0.453 | **3.0 px** (vs. 98.9 px; dist. 64.7 px) | $0.246 \to \mathbf{0.320}$ |

*Table 1: Offline latent geometry diagnostics across all five official frozen single-level LeWM checkpoints (3-seed means for AntMaze, Cube, and FourRoom). Euclidean $d_1$, $d_{\mathrm{rand}}$, and $\mathrm{sat}$ are computed on `z_train` for Push-T and TwoRoom and on held-out `z_val` (strictly disjoint from all 50 official evaluation tasks) for AntMaze, Cube, and FourRoom (on AntMaze, ShortHops-Adapt computes $d_1 = 9.59\text{--}9.63$, mean 9.61, and $\mathrm{sat} = 0.334$ directly on its `z_train` graph split; Section 7.2). Val Spearman measures rank correlation between latent distance and true remaining action blocks on held-out episodes; on OGBench-Cube, 41-block multi-cycle validation trajectories cause block-quantized $d_\theta$ to saturate near its random-pair mean ($\bar{d}_{\theta,\mathrm{rand}} = 5.74$). On FourRoom, raw L2 partially reflects the teleporting distractor (64.7 px neighbor error), motivating distractor-invariant local costs.*

Table 1 compares physical distances between latent neighbors and random pairs. The small neighbor distances on AntMaze, Cube and FourRoom support using the embeddings for local control. They do not establish whether the model predicts the effects of actions accurately over longer intervals.

---

## 3. Zoom-JEPA

We keep the pretrained encoder $E_\phi$ and predictor $P_\phi$ fixed. The two trainable modules operate on cached embeddings from offline trajectories. Neither network needs a retrieval graph at test time.

### 3.1 Asymmetric Quasimetric Compass

**Intuition.** Straight-line Euclidean distance between two embeddings cuts through walls, treats irreversible actions (such as pushing a T-block or grasping an object) as symmetric, and fluctuates with fast background distractors. A planner instead needs a travel-time ruler $d_\theta(z_a, z_b)$ estimating the shortest number of action blocks needed to move from $z_a$ to $z_b$. This ruler should permit asymmetry ($d_\theta(z_a, z_b) \neq d_\theta(z_b, z_a)$) and must obey the triangle inequality everywhere: the shortest trip from $A$ to $C$ can never exceed stopping at $B$ along the way.

**Architecture with exact triangle inequality.** Inspired by Interval Quasimetric Embeddings (IQE; Wang & Isola, 2022) and Quasimetric Reinforcement Learning (QRL; Wang et al., 2023), we project standardized frozen latents $\tilde{z} = (z - \mu) / \sigma$ through a 3-block Pre-LayerNorm residual MLP (hidden width 512) into $K_q = 64$ groups of size $G_q = 8$, yielding $u = f_\theta(z) \in \mathbb{R}^{K_q \times G_q}$. Each group measures a directional bottleneck by blending its maximum positive gap with its mean, and summing across groups accumulates travel time. Given $u = f_\theta(z_a)$ and $v = f_\theta(z_b)$, we apply a small subadditive reverse leak $\epsilon_{\mathrm{rev}} = 0.05$:

$$\Delta_{k,j}(u, v) = \operatorname{ReLU}(u_{k,j} - v_{k,j}) + \epsilon_{\mathrm{rev}} \operatorname{ReLU}(v_{k,j} - u_{k,j}), \tag{2}$$

$$d_\theta(z_a, z_b) = \alpha \sum_{k=1}^{K_q} w_k \left( \frac{1}{2} \max_{j=1,\dots,G_q} \Delta_{k,j}(u, v) + \frac{1}{2G_q} \sum_{j=1}^{G_q} \Delta_{k,j}(u, v) \right), \tag{3}$$

where $w_k = \operatorname{softplus}(\tilde{w}_k) / K_q > 0$ and $\alpha = \operatorname{softplus}(\tilde{\alpha}) + 10^{-3} > 0$ are positive learned scales.

For $\epsilon\geq0$, the coordinate penalty $\phi_\epsilon(x)=\operatorname{ReLU}(x)+\epsilon\operatorname{ReLU}(-x)$ is subadditive. Taking a maximum within each group and a positive weighted sum across groups preserves subadditivity. Applying it to the two displacements through $z_b$ gives $d_\theta(z_a,z_c)\leq d_\theta(z_a,z_b)+d_\theta(z_b,z_c)$. The distance is nonnegative and vanishes on the diagonal. With $\epsilon_{\mathrm{rev}}=0.05$, reversing direction changes each nonzero coordinate penalty by at most a factor of 20. Distinct states can still have the same projected embedding.

**Offline latent training objective.** Following QRL and asymmetric expectile regression (Kostrikov et al., 2022; Wang et al., 2023), we train $d_\theta$ strictly on cached trajectory embeddings with push-apart weight $\beta_{\mathrm{push}} = 0.25$:

$$\mathcal{L}_{\mathrm{QM}}(\theta) = 2.0\,\mathcal{L}_{\mathrm{1\text{-}step}} + 1.0\,\mathcal{L}_{\mathrm{multi}} + \beta_{\mathrm{push}}\,\mathcal{L}_{\mathrm{push}}. \tag{4}$$

Here $\mathcal{L}_{\mathrm{1\text{-}step}}$ anchors consecutive transitions $(z_t, z_{t+1})$ near 1 block via $4\operatorname{ReLU}(d_\theta - 1)^2 + 0.25\operatorname{SmoothL1}(d_\theta, 1)$. The multi-step upper-bound term $\mathcal{L}_{\mathrm{multi}}$ samples within-episode spans $\Delta \in [1, \Delta_{\max}-1]$ and applies an asymmetric 0.80/0.20 expectile weight to $\operatorname{SmoothL1}(d_\theta(z_t, z_{t+\Delta}), \Delta)$, penalizing overestimates 4× harder than underestimates so the network learns shortcuts when shorter routes exist. Finally, $\mathcal{L}_{\mathrm{push}}$ pushes random cross-episode pairs and time-reversed pairs $(z_{t+\Delta}, z_t)$ toward a soft ceiling $d_{\mathrm{cap}}$ via $\operatorname{softplus}(d_{\mathrm{cap}} - d_\theta)$ (exact pair ratios in Appendix A). The one-step term is a soft penalty. The triangle inequality bounds the learned distance along any chain of embeddings, but the training objective does not guarantee recovery of shortest-path lengths.

### 3.2 Multimodal Midpoint Flow

**Intuition.** Consider crossing a room with a central obstacle where going left and going right both take 6 steps. A deterministic Mean-Squared Error (MSE) predictor minimizes squared loss by outputting the average of both routes, placing the predicted subgoal inside the obstacle. A generative midpoint model avoids mode averaging by modeling the full conditional distribution of valid midpoints, so each sample commits cleanly to one physical detour.

**Conditional Flow Matching in latent space.** We parameterize $p_\psi(z_{\mathrm{mid}} \mid z_a, z_b, \hat{d})$ as a 4-block Adaptive LayerNorm (AdaLN; Peebles & Xie, 2023) residual MLP (hidden width 512, residual gate biases initialized to 0.5) trained with straight-line optimal-transport Conditional Flow Matching (CFM; Lipman et al., 2023). Given standardized within-episode triplets $(\tilde{z}_a, \tilde{z}_{\mathrm{mid}}, \tilde{z}_b)$ with span $\Delta \in [2, \Delta_{\max}]$ and $z_{\mathrm{mid}} = z_{t + \lfloor \Delta/2 \rfloor}$, we condition on $c = [\tilde{z}_a,\, \tilde{z}_b,\, \tilde{z}_b - \tilde{z}_a,\, \log(1 + \hat{d})]$ and a sinusoidal embedding of flow time $\tau$. Following Esser et al. (2024), we sample $\tau = \operatorname{sigmoid}(\xi)$ with $\xi \sim \mathcal{N}(0, 1)$, form $x_\tau = (1-\tau)\varepsilon + \tau \tilde{z}_{\mathrm{mid}}$ for $\varepsilon \sim \mathcal{N}(0, I)$, and regress the constant velocity field:

$$\mathcal{L}_{\mathrm{Flow}}(\psi) = \mathbb{E}_{\tau, \varepsilon, (z_a, z_{\mathrm{mid}}, z_b)} \left[ \left\| v_\psi(x_\tau, \tau, c) - (\tilde{z}_{\mathrm{mid}} - \varepsilon) \right\|_2^2 \right]. \tag{5}$$

During the first 90% of training steps, we inject 3% Gaussian noise into $z_b$ on 25% of samples per batch and ±15% uniform jitter into $\hat{d}$ on all samples so recursive calls on generated subgoals remain stable.

**Parallel sampling, scoring, and footprint.** To bisect a segment $(z_a, z_b)$ at test time, we integrate the ODE from $K = 8$ parallel Gaussian seeds using 7 second-order Heun steps plus 1 final first-order Euler step (15 velocity evaluations) to obtain $\{z^{(1)}, \dots, z^{(K)}\}$. We score all $K$ candidates in one batched pass of $d_\theta$ and choose the shortest balanced split:

$$z_{\mathrm{mid}}^* = \arg\min_{z \in \{z^{(1)},\dots,z^{(K)}\}} \Big[ d_\theta(z_a, z) + d_\theta(z, z_b) + \lambda_{\mathrm{bal}} \big| d_\theta(z_a, z) - d_\theta(z, z_b) \big| + \lambda_{\mathrm{shrink}} \operatorname{ReLU}\!\big(\max(d_\theta(z_a, z),\, d_\theta(z, z_b)) - 0.85\,\max(\hat{d}, 1.0)\big) \Big], \tag{6}$$

with $\lambda_{\mathrm{bal}}=0.35$ and $\lambda_{\mathrm{shrink}}=1.0$. On an RTX 5090 in eager PyTorch, median selection times for eight candidates were 15.64 ms at $D=192$ and 15.48 ms at $D=384$. These timings exclude the local solver. The two networks together have 12.15 to 12.74 million parameters.

### 3.3 Lazy Bisection Stack

**Intuition.** Re-sampling a full subgoal tree from scratch at every replan can cause oscillation between routes of similar length. Zoom-JEPA instead maintains a persistent stack of waypoints $S = [z_{\mathrm{goal}}, z_{\mathrm{mid},1}, \dots, z_{\mathrm{top}}]$. At each replanning step (Algorithm 1), it pops reached or bypassed waypoints, discards a waypoint after two stalled replans, and recursively splits only the immediate leg $(z_{\mathrm{cur}}, z_{\mathrm{top}})$ until it fits within the local planner's short horizon (up to `max_depth` $\in \{4, 5, 6\}$: 4 on Cube, 5 on Push-T, TwoRoom, and FourRoom, and 6 on AntMaze).

```text
Input:  Current latent z_cur, persistent stack S (bottom = z_goal, top = S[-1]),
        frozen d_theta, p_psi, calibrated (h_max, h_min, tau_pop, H_min, H_max, tau_zoom)

 1. while |S| > 1:
 2.     z_top, z_par <- S[-1], S[-2]
 3.     d_top, d_par <- d_theta(z_cur, z_top), d_theta(z_cur, z_par)
 4.     if d_top <= tau_pop or ||z_cur - z_top||_2 <= 0.9 * d_1
           or d_par <= min(h_max, d_top + 0.35) or d_par <= min(2.5, 0.85 * h_max):
 5.         pop S[-1]; reset stall counter
 6.     else: break
 7. if |S| > 1 and d_theta(z_cur, S[-1]) >= d_prev - 0.15 for 2 consecutive replans:
 8.     pop S[-1]; reset stall counter
 9. while |S| - 1 < max_depth:
10.     d_top <- d_theta(z_cur, S[-1])
11.     if d_top <= h_max: break
12.     sample K=8 candidates {z^(k)} ~ p_psi(. | z_cur, S[-1], d_top) via 7 Heun + 1 Euler steps
13.     select z_mid* via Eq. (6); if d_theta(z_cur, z_mid*) >= 0.95 * d_top: break
14.     push z_mid* onto S
15. z_tgt <- S[-1]; d_tgt <- d_theta(z_cur, z_tgt)
16. H_eff <- clamp(round(d_tgt), H_min, H_max)  (or fixed H_local)
17. run frozen local planner (CEM or GradientSolver) toward z_tgt with horizon H_eff
18. if optional choke-point zoom enabled and cost > tau_zoom and d_tgt > h_min and |S|-1 < max_depth:
19.     bisect (z_cur, z_tgt); if d_theta(z_cur, z_mid*) < 0.92 * d_tgt: push z_mid* and re-solve once
```
*Algorithm 1: Lazy coarse-to-fine subgoal proposal in Zoom-JEPA. Lines 1–6 pop reached or bypassed waypoints; lines 7–8 discard stalled waypoints; lines 9–14 lazily bisect only the immediate leg $(z_{\mathrm{cur}}, S[-1])$; lines 15–19 invoke the frozen short-horizon local planner. Optional choke-point extra zoom (lines 18–19) is enabled on Push-T adaptive, OGBench-Cube $\mathrm{RH}=1$ (firing 0.0% under L2Cost and 13.8% under QM-Cost), and TwoRoom unified, held-out, and audit runs (firing 0.0% on TwoRoom 2k unified and held-out runs, 0.15% mean on 4k dev, and 0.22% on the non-persistent stack audit), and disabled on Visual AntMaze, FourRoom Distractors, and strict OGBench-Cube $\mathrm{RH}=2$.*

**Calibrating the split threshold.** A fixed split threshold can exceed most predicted distances after training on a denser dataset. We observed this on TwoRoom Dev and chose a cap of 0.55 times the mean distance between random training pairs. We apply the following caps before evaluation.

$$h_{\max} = \min\!\big(h_{\max,0},\; 0.55\,\bar{d}_{\theta,\mathrm{rand}}\big), \qquad \tau_{\mathrm{pop}} = \min\!\big(\tau_{\mathrm{pop},0},\; 0.30\,\bar{d}_{\theta,\mathrm{rand}}\big), \qquad h_{\min} = \min\!\big(h_{\min,0},\; 0.30\,\bar{d}_{\theta,\mathrm{rand}}\big), \tag{7}$$

where $h_{\max,0} \approx 1.1\text{--}1.2\,H_{\mathrm{local}}$ (5.5 for $H=5$, 4.8 for $H=4$, and 2.4 for $H=2$). We pair this with a saturation-gated horizon floor $H_{\min} = H_{\mathrm{local}}$ when $\mathrm{sat} \ge 0.5$ and $H_{\min,0}$ otherwise (matching the exact saturation threshold of Oved & Wolf, 2026), and extra-zoom cost threshold $\tau_{\mathrm{zoom}} = \min(1.35\,d_1^2,\, 0.65\,d_{\mathrm{rand}}^2)$.

**Within-episode and cross-episode training.** By default (Zoom-JEPA v2), both $d_\theta$ and $p_\psi$ train strictly on within-episode pairs, so no graph is ever built during training or testing. On multi-corridor Visual AntMaze, we also evaluate an optional variant (Zoom-JEPA v3) that constructs a temporary $k$-NN graph offline only to sample 300k cross-episode shortest-path triplets (4.9 min neural training plus 1.4 min offline triplet synthesis, roughly 6.3 min total), adding $+1.0\,\mathcal{L}_{\mathrm{stitch}}$ on $d_\theta$ and mixing 50/50 stitched triplets into $p_\psi$, then discarding the graph before testing ($O(1)$ test-time memory). As Section 5.2 shows, pure graph-free v2 matches v3 in peak accuracy while v3 lowers seed variance and evaluation latency.

### 3.4 Quasimetric Local Cost

**Intuition.** In FourRoom, a distractor changes position independently of the agent. A distance trained on temporal separation might be less sensitive to this variation than Euclidean distance. We test that hypothesis by changing the local terminal objective to

$$J_{\mathrm{QM}}(a_{0:H-1}) = \sum_{k = H - W + 1}^{H} d_\theta\!\left(\hat{z}_k(z_t, a_{0:k-1}),\; z_{\mathrm{tgt}}\right)^2. \tag{8}$$

The solver differentiates through the frozen predictor and the learned distance. The reverse slope $\epsilon_{\mathrm{rev}}=0.05$ allows a gradient on the negative branch of the distance function. Both networks keep their weights fixed.

---

## 4. Experimental Setup

**Tasks and splits.** We use one released LeWM checkpoint per environment for Push-T and TwoRoom. Each comparison at 4,000 training episodes uses three planner seeds for Zoom-JEPA and our ShortHops implementation and a single seed for flat MPC. The graph contains 101,375 Push-T blocks or 76,146 TwoRoom blocks. Each evaluation split contains 100 episodes. The TwoRoom holdout (split seed 1337) excludes the training episodes and the 100 development episodes (split seed 42). We reuse the saved heads and thresholds on the holdout. Appendix D describes shared preprocessing.

We further evaluate all three 3-to-4-level simulated benchmarks of Zhang et al. (2026a) under their pinned simulator stack, official 3-seed HuggingFace checkpoints (seeds 42, 43, 44), and the upstream normalizers (Appendices A and D): Visual AntMaze (64×64 back-facing RGB plus 27-d proprioception without global coordinates, 350-step budget, 25,000 training episodes, 50 official 3-cell tasks), OGBench-Cube (pure-vision 224×224 RGB, 30-step budget, `batch_size=1`, 9,800 expert training episodes via `split_cube.py`, 50 official 20-step pickup tasks), and FourRoom Distractors (224×224 RGB, random closed doors at $p=0.5$, single distractor dot `d1` teleporting every $\tau=35$ steps on average, 210-step budget, 3,750 training episodes, 50 official 2-room-crossing tasks). Importantly, H-JEPA's `cube_lewm` checkpoints and 20-step pickup suite differ from the LeWM-Cube benchmark and checkpoints of Oved & Wolf (2026), so our OGBench-Cube numbers are not directly comparable to their LeWM-Cube results. Zhang et al. (2026a) also evaluate 2-level H-JEPA-2 on gradient-planner Push-T and real-robot DROID, which lie outside our frozen-LeWM suite.

**Graph baselines.** Our ShortHops reimplementation uses $k=8$ attachments and charges for goal distance. Oved & Wolf (2026, Tables 4 and 11) report 73.7% on Push-T and 85.0% on TwoRoom at 75 steps. They use 4,000 training episodes and 100 evaluation tasks per model seed, averaging over the released checkpoint and two retrained models. Their splits and model seeds differ from ours. All paired comparisons here use our runs. We call the gradient-solver versions on AntMaze, Cube and FourRoom ShortHops-Adapt and report changes to the hop length, attachment count and veto separately.

**Statistical analysis.** For each matched task, we average the binary outcomes over the available seeds. We resample tasks with replacement 10,000 times (seed 2026), keeping the two planners paired, and report percentile 95% confidence intervals. These intervals condition on the observed seeds. We report two-sided paired $t$ tests and exact Wilcoxon signed-rank tests on task differences, dropping zero differences and using midranks for ties in the latter. Tests across three seed means address a different source of variation. Comparisons with published summaries use an independent Welch approximation with three seeds per group and rounded published means and standard errors. All $p$-values are unadjusted. We treat secondary comparisons as exploratory.

**Implementation checks.** We ran the upstream evaluation script (Zhang et al., 2026) with batch and chunk size one on seed 42. It returned 60% on AntMaze for H-JEPA-3 and 48% on Cube for H-JEPA-4. Our batched runs returned 56% on each. We therefore distinguish local reproductions from published scores. Reported times are evaluation wall times on one A100 and depend on batching.

---

## 5. Five-Benchmark Evaluation

Figure 2 and Table 2 compare the planners on the same tasks within each environment. The choice of graph baseline matters. We report both attachment counts on AntMaze and compare replanning frequencies separately on Cube.

![Five-benchmark evaluation across Push-T, TwoRoom Held-Out, Visual AntMaze, OGBench-Cube, and FourRoom Distractors](figures/fig2_five_benchmark_sweep.png)
*Figure 2: Success rates by planner. Push-T and TwoRoom use 4,000 training episodes and a 75-step goal offset. The other three tasks use gradient-based control. Table 2 lists the baseline settings and uncertainty estimates.*

| Benchmark | Flat LeWM (1-Lvl) | ShortHops / ShortHops-Adapt | H-JEPA / HWM (Repro / Pub.) | Zoom-JEPA v2 (Graph-free, 1-Lvl) | Statistical Tests (95% Boot CI; `T`: cluster; `S3`: 3-seed) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Push-T** ($h=75$, $n=100$, 4k / 2k) | 16.0% (5.39 sol) | **61.7 ± 0.9%** SH re-impl. ($k=8$, 4k, 3-seed, 101k)<br>*57.0% (2k); 58.0% ($k=1$); 48.0% NV* | n/a | **70.3 ± 1.5%** (4k, 7.18 sol)<br>*67.3 ± 1.9% (2k); RH5 61.0%* | vs. Flat: +54.3 pp [+44.7, +63.7] ($p=3.34{\times}10^{-19}$)<br>vs. SH 4k (3-seed): **+8.7 pp** [+1.0, +16.3] (`T100` $p=0.0261$, W $p=0.0286$, `S3` $p=0.0229$); RH5 (2k, s42) +4.0 pp (NS) |
| **TwoRoom** (Held-Out `s1337`, $h=75$, 4k)<br>*Dev (`s42`):* | 31.0% (4.73 sol)<br>*Dev:* 30.0% | **64.3 ± 1.9%** SH re-impl. ($k=8$, 4k, 3-seed, 76k)<br>*Dev 4k:* 67.7 ± 1.8%<br>*2k:* 69.0 / 65.0% | n/a | **89.0 ± 1.2%** (4k, saved weights, 4.33 sol)<br>*Dev 4k:* 81.7 ± 0.9%<br>*2k:* 83.3 / 82.0% | vs. Flat: +58.0 pp [+49.3, +66.7] ($p=1.51{\times}10^{-22}$)<br>vs. SH 4k (3-seed): **+24.7 pp** [+17.3, +32.0] (`T100` $p=2.88{\times}10^{-9}$, W $p=2.71{\times}10^{-9}$, `S3` $p=0.0141$)<br>*Dev 4k:* **+14.0 pp** [+7.0, +21.0] ($p=0.000171$, `S3` $p=0.0117$) |
| **Visual AntMaze** (3-seed, 350 st, RH2) | 16.7 ± 1.8% (2,612 s) | **87.3 ± 3.5%** Adapt ($k=1, \text{hop}=4$ NV)<br>**83.3 ± 3.7%** Adapt ($k=8, \text{hop}=4$ NV, 649 s)<br>*79.3% TV; 500k cap (24.7%)* | H-JEPA-3: 67.3 ± 5.7% (1,230 s)<br>*Pub:* 73.3 ± 3.5% | **86.0 ± 4.2%** (v2, 1,302 s, 202 st)<br>**84.7 ± 1.8%** (v3, 1,051 s, 229 st) | vs. H-JEPA-3 repro: +18.7 pp [+8.0, +29.3] (`T50` $p=0.00114$, W $p=0.000870$, `S3` $p=0.00881$); Pub Welch $p=0.0818$<br>vs. Adapt ($k=8, \text{hop}=4$): uncertain (+2.7 pp [−6.0, +11.3], $p=0.569$); vs. $k=1$: uncertain ($p=0.719$) |
| **OGBench-Cube** (3-seed, 30 st, bs=1) | 23.3 ± 2.4% (RH2, 301 s)<br>26.7 ± 1.8% (RH1, 455 s) | **53.3 ± 4.1%** Adapt ($k=8$ NV, RH2, 178 s)<br>**62.7 ± 4.1%** Adapt ($k=8$ NV, RH1, 308 s)<br>*18.0% $h_5/m_2$; 5.3% TV (402k)* | H-JEPA-4: 54.0 ± 7.6% (RH2, 263 s)<br>31.3 ± 2.7% (RH1, 454 s)<br>*Pub:* 62.7 ± 2.4% | **73.3 ± 2.7%** (RH2, 210 s)<br>**80.0 ± 3.1%** (RH1, 228 s, 10.5 st) | RH2 vs. Adapt ($k=8$ NV, RH2): **+20.0 pp** [+9.3, +30.0] (`T50` $p=0.000437$, W $p=0.000693$, 48W/18L)<br>RH1 vs. Adapt ($k=8$ NV, RH1): **+17.3 pp** [+8.7, +26.0] (`T50` $p=0.000333$, W $p=0.000402$, 1.35× faster)<br>RH2 vs. H-JEPA-4: +19.3 pp [+8.0, +30.7] ($p=0.00186$, W $p=0.00182$); Pub Welch $p=0.0420$ |
| **FourRoom Distractors** (3-seed, 210 st, RH2) | 38.7 ± 7.7% (L2, 1,226 s)<br>98.0 ± 1.2% (QM, 780 s) | **100.0 ± 0.0%** Adapt ($k=8, \text{hop}=5$ TV, 331 s, 84 st, 304k)<br>*98.7% ($k=1, \text{hop}=4$ TV); 96.0% NV* | H-JEPA-3: 95.3 ± 2.7% / *Pub 96.0%*<br>HWM-3: 97.3 ± 1.8% / *Pub 99.3%* | **98.7 ± 0.7%** (L2, 374 s)<br>**100.0 ± 0.0%** (QM, 471 s, 127 st) | vs. H-JEPA-3 repro: +4.7 pp [+2.0, +8.0] (`T50` $p=0.00683$, W $p=0.0156$, sign $p=0.0156$, −46.4 st)<br>vs. Adapt ($k=8$ TV): same observed success (0.0 pp [0.0, 0.0], 150/150; 0 graph vs. 304k, +42.6 st)<br>vs. repro HWM-3: +2.7 pp [+0.7, +5.3] ($t$ $p=0.0443$, W $p=0.125$); Pub Welch $p=0.423$ |

*Table 2: Success rates with standard errors across three seeds where available. Brackets give task bootstrap 95% intervals. RH denotes the number of five-step blocks executed before replanning, sol the mean solves per episode and st the mean steps to success. NV and TV denote disabled and post-solver vetoes. T50 and T100 refer to paired $t$ tests over tasks, W to the Wilcoxon test, S3 to a paired test over seeds and W/L to trial wins and losses. Published figures (Pub) are external comparisons. The AntMaze graph uses 500,000 of 2,025,000 blocks. Cube and FourRoom use the full graph.*

### 5.1 3D Robotic Manipulation

Cube asks the agent to pick up a cube using a goal image offset by 20 steps and an evaluation budget of 30 steps. With $h_{\mathrm{hop}}=5$, $m=2$ and $H=4$, our adaptation selected a waypoint on 10 of 450 decisions (2.2%) and succeeded in 27 of 150 trials (18.0%). The remaining decisions targeted the goal directly.

Shortening the hop and the local horizon to two blocks and setting $m=1$ changes the comparison. At $k=8$ and RH2, the graph planner succeeds in 80 of 150 trials (53.3%) with the veto disabled. With the veto enabled, it selects the direct plan on 400 of 441 eligible decisions (90.7%) and succeeds in 8 of 150 trials (5.3%). The logs record which plan the solver selected. They cannot tell us whether the alternative would have succeeded on an individual decision.

Zoom-JEPA succeeds in 110 of 150 trials (73.3%) at RH2. The gain over the graph planner without a veto is 20.0 percentage points (95% interval 9.3 to 30.0). The graph planner takes 178 seconds per 50 tasks compared with 210 seconds for Zoom-JEPA. With more frequent replanning at RH1, success rises to 62.7% for the graph planner and 80.0% for Zoom-JEPA.

### 5.2 Long-Horizon 3D Locomotion

On Visual AntMaze, an 8-degree-of-freedom (8-DOF) quadruped navigates 3 maze grid cells within 350 steps using 64×64 back-facing RGB plus proprioception, trained on 12,500 exploration episodes and 12,500 `stitch` episodes (400 steps each; Zhang et al., 2026a, App. B). Flat LeWM drops to 16.7 ± 1.8% (2,612 s), whereas 3-level H-JEPA-3 achieves 67.3 ± 5.7% in our 3-seed reproduction (60.0% in 6,807 s under untouched verbatim `bs=1` on Seed 42; 73.3 ± 3.5% published).

Zoom-JEPA v2 succeeds in 129 of 150 AntMaze trials (86.0%). With four-block hops and no veto, ShortHops-Adapt succeeds in 125 of 150 trials at $k=8$ (83.3%) and 131 at $k=1$ (87.3%). The paired difference at $k=8$ is 2.7 percentage points, with a 95% interval from $-6.0$ to $11.3$. The data leave room for an advantage in either direction.

The graph uses 500,000 blocks from 6,172 of 25,000 training episodes. The learned planner trains on all 2,025,000 blocks. The $k=8$ graph planner also evaluates faster (649 versus 1,302 seconds per 50 tasks), with different solver batch sizes. This comparison reflects both access to training data and implementation choices.

Adding cross-episode training pairs from an offline graph (v3) yields 84.7% success. We found little evidence of an improvement over within-episode training on this split.

### 5.3 Dynamic Distractor Navigation

FourRoom Distractors combines randomly closed doors ($p=0.5$) with a single brightly colored distractor dot (`d1`) teleporting every $\tau=35$ steps on average. Flat LeWM achieves only 38.7 ± 7.7% (1,226 s). Within the H-JEPA suite, 3-level H-JEPA-3 (95.3 ± 2.7% repro; 96.0% pub; Zhang et al., 2026a) trains abstract upper-level encoders, whereas prior 3-level HWM-3 (97.3 ± 1.8% repro; 99.3% pub; Zhang et al., 2026b) keeps identity upper encoders over a shared level-1 latent space to decompose temporal horizons without separate visual abstraction.

Zoom-JEPA solves 148 of 150 trials with Euclidean cost and 150 with QM-Cost. ShortHops-Adapt with $k=8$ also solves all 150 trials and reaches the goal in fewer steps on average (84.3 versus 126.8). Our HWM-3 reproduction solves 146 trials. With only four discordant trials, the paired $t$ test ($p=0.0443$) and exact signed-rank test ($p=0.125$) give different assessments of the evidence. We draw no conclusion about superiority from this small difference.

### 5.4 Multi-Horizon 2D Control

At a goal offset of 75 steps, Zoom-JEPA succeeds in 211 of 300 Push-T trials and our ShortHops reimplementation in 185. The paired difference is 8.7 percentage points (95% interval 1.0 to 16.3, paired $t$ test $p=0.0261$, Wilcoxon $p=0.0286$). Zoom-JEPA uses an adaptive horizon here. The fixed RH5 control used 2,000 training episodes and one seed. Its 61% success versus 57% for the corresponding graph baseline ($p=0.585$) leaves the contribution of replanning frequency uncertain.

On held-out TwoRoom, the saved models solve 267 of 300 trials (89.0%) and our graph baseline solves 193 (64.3%). The difference is 24.7 percentage points (95% interval 17.3 to 32.0, paired $t$ test $p=2.88\times10^{-9}$, Wilcoxon $p=2.71\times10^{-9}$). The two methods average 4.33 and 4.37 solves per episode, respectively. On the development split used to choose the calibration rule, the corresponding rates are 81.7% and 67.7%.

| Environment | Planner | $h=25$ | $h=50$ | **$h=75$** | Boot 95% | Sol./Ep | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Push-T | Flat LeWM CEM ($\mathrm{RH}=5$) | 79.0% | 41.0% | 16.0% | [9.0, 23.0] | 5.39 | 258.1 |
| Push-T | Flat LeWM CEM ($\mathrm{RH}=3$ trunc. $H=5$) | 10.0% | 16.0% | 10.0% | n/a | 9.55 | 409.5 |
| Push-T | ShortHops (re-impl., $k=8$, 2k, s42) | n/a | n/a | 57.0% | [47.0, 67.0] | 6.47 | 288.9 |
| Push-T | ShortHops (re-impl., $k=8$, 4k, 3-seed) | n/a | n/a | 61.7 ± 0.9% | [54.0, 69.3] | 6.49 | 299.9 |
| Push-T | ShortHops ($k=1$ ref., True Veto, 2k) | 83.0% | 66.0% | 58.0% | n/a | 6.95 | 309.4 |
| Push-T | ShortHops ($k=1$ ref., $\mathrm{RH}=3$ trunc.) | 16.0% | 23.0% | 21.0% | n/a | 13.44 | 562.8 |
| Push-T | **Zoom-JEPA v2 (4k, 3-seed, Adaptive)** | n/a | n/a | **70.3 ± 1.5%** | [63.7, 76.7] | 7.18 | 252.8 |
| Push-T | **Zoom-JEPA v2 (2k, 3-seed, Adaptive)** | **85.0 ± 1.7%** | **74.7 ± 1.8%** | 67.3 ± 1.9% | [60.7, 74.0] | 7.10 | 251.6 |
| Push-T | Zoom-JEPA v2 (2k, Strict $\mathrm{RH}=5$, s42) | 74.0% | 68.0% | 61.0% | n/a | **4.74** | **237.5** |
| TwoRoom (Held-Out) | Flat LeWM CEM ($\mathrm{RH}=5$) | n/a | n/a | 31.0% | [22.0, 40.0] | 4.73 | 232.2 |
| TwoRoom (Held-Out) | ShortHops (re-impl., $k=8$, 2k, s42) | n/a | n/a | 69.0% | [60.0, 78.0] | **4.26** | **211.2** |
| TwoRoom (Held-Out) | ShortHops (re-impl., $k=8$, 4k, 3-seed) | n/a | n/a | 64.3 ± 1.9% | [57.3, 71.3] | 4.37 | 223.7 |
| TwoRoom (Held-Out) | Zoom-JEPA v2 (2k, saved weights, 3 seeds) | n/a | n/a | 83.3 ± 1.2% | [77.7, 88.7] | 4.41 | 217.7 |
| TwoRoom (Held-Out) | **Zoom-JEPA v2 (4k, saved weights, 3 seeds)** | n/a | n/a | **89.0 ± 1.2%** | [84.3, 93.3] | 4.33 | 223.7 |
| TwoRoom (Dev) | Flat LeWM CEM ($\mathrm{RH}=5$) | 82.0% | 46.0% | 30.0% | [21.0, 39.0] | 4.98 | 236.1 |
| TwoRoom (Dev) | ShortHops (re-impl., $k=8$, 2k, s42) | n/a | n/a | 65.0% | [56.0, 74.0] | 4.28 | **197.9** |
| TwoRoom (Dev) | ShortHops (re-impl., $k=8$, 4k, 3-seed) | n/a | n/a | 67.7 ± 1.8% | [60.7, 74.3] | **4.27** | 222.7 |
| TwoRoom (Dev) | ShortHops ($k=1$ ref., veto OFF, 2k) | 85.0% | 83.0% | 76.0% | n/a | 4.32 | 206.4 |
| TwoRoom (Dev) | **Zoom-JEPA v2 (4k, 3-seed, $\mathrm{RH}=5$)** | n/a | n/a | **81.7 ± 0.9%** | [74.7, 88.0] | 4.39 | 220.3 |
| TwoRoom (Dev) | **Zoom-JEPA v2 (2k, 3-seed, $\mathrm{RH}=5$)** | **90.3 ± 0.9%** | **82.7 ± 1.2%** | **82.0 ± 1.7%** | [75.7, 87.7] | 4.44 | 232.3 |

*Table 3: Success by goal offset $h$ in simulator steps. Intervals, solve counts and evaluation times refer to $h=75$. The 2k and 4k labels count training episodes. The held-out TwoRoom evaluation reuses the development models. Truncating a five-block plan at three blocks changes both the frequency and the part of the plan executed.*

---

## 6. Planner ablations

We vary the midpoint model, replanning interval and terminal cost to identify which design choices matter on each task.

### 6.1 Flow Versus Deterministic Midpoints

The deterministic baseline predicts a single midpoint by squared-error regression. The flow model samples eight candidates and ranks them. Table 4 compares the two procedures, including the effect of selecting among multiple candidates.

The regressors share the flow model's width and residual depth but omit time conditioning and adaptive normalization layers, so they have fewer parameters. The AntMaze runs also differ in solver batch size. These comparisons cannot isolate the training loss from capacity, sampling or batching.

| Benchmark | Deterministic MSE | Multimodal Flow ($K=8$) | Flow Gain | Paired Significance |
| :--- | :---: | :---: | :---: | :--- |
| Push-T ($h=75$, v1 s42, $n=100$) | 62.0% | **74.0%** | **+12.0 pp** | McNemar $p=0.0357$ (20W / 8L) |
| TwoRoom ($h=75$, `v2_audit` s42, $n=100$) | 75.0% | **83.0%** | **+8.0 pp** | McNemar $p=0.1686$ (17W / 9L) |
| Visual AntMaze (3-seed, $n=150$; `bs=10` vs. `bs=5`) | 75.3 ± 3.3% | **86.0 ± 4.2%** | **+10.7 pp** | Task-clustered $p=0.0279$ (30W / 14L) |
| OGBench-Cube ($\mathrm{RH}=2$, 3-seed, $n=150$) | 60.0 ± 7.2% | **73.3 ± 2.7%** | **+13.3 pp** | Task-clustered $p=0.00363$ (40W / 20L) |
| FourRoom Distractors (QM-Cost, 3-seed) | 99.3 ± 0.7% | **100.0 ± 0.0%** | +0.7 pp (ceiling) | Task-clustered $p=0.322$ (1W / 0L) |

*Table 4: Midpoint prediction with deterministic regression and flow sampling. Push-T and TwoRoom use one seed with 100 paired tasks each. The other tasks use three seeds on 50 tasks. The TwoRoom difference is uncertain and the FourRoom comparison involves one additional success.*

### 6.2 Replan-Frequency Parity

On Cube we evaluate four controllers at both replanning intervals. At RH1 the agent observes the scene every five simulator steps. At RH2 it observes it every ten. The shorter interval also increases the number of opportunities to call the solver.

Zoom-JEPA gains 6.7 percentage points at RH1 relative to RH2 (exact Wilcoxon $p=0.0633$). The graph controller gains 9.3 points, while our H-JEPA-4 reproduction loses 22.7. The RH1 Zoom-JEPA configuration also enables adaptive planning, so this difference does not isolate the effect of frequency.

![Planner ablations](figures/fig3_causal_mechanisms.png)
*Figure 3: Planner ablations. Panel (a) compares Cube success at two replanning intervals. Panel (b) compares deterministic midpoint prediction with selecting among eight flow samples. The flow model has more parameters and performs additional work at inference.*

### 6.3 Task-dependent effects of QM-Cost

We keep the learned heads fixed and change the cost used to rank local action sequences. Table 5 shows the effects on three tasks.

| Benchmark & Visual Regime | L2Cost | QM-Cost (0-Retrain) | Delta | Significance |
| :--- | :---: | :---: | :---: | :--- |
| FourRoom: Flat ($H=23$, 1 distractor `d1`) | 38.7 ± 7.7% (172.5 st, 1,226 s) | **98.0 ± 1.2%** (173.0 st, 780 s) | **+59.3 pp** | `T50` $p=1.04{\times}10^{-16}$, `S3` $p=0.0128$ (89W/0L) |
| FourRoom: Zoom ($H=4$, 1 distractor `d1`) | 98.7 ± 0.7% (133.5 st, 374 s) | **100.0 ± 0.0%** (126.8 st, 471 s) | **+1.3 pp** | `T50` $p=0.159$ (−46.1 st, 1.66× faster vs. Flat+QM) |
| Visual AntMaze: Zoom v2 (0 dist., 13.6 cm; `bs=5` vs. `bs=10`) | **86.0 ± 4.2%** | 78.7 ± 7.0% | −7.3 pp | `T50` $p=0.0701$ (14W/25L) |
| OGBench-Cube: Zoom (RH2, 0 dist., 7.3 mm) | **73.3 ± 2.7%** | 50.0 ± 4.6% | **−23.3 pp** | `T50` $p=3.79{\times}10^{-5}$, `S3` $p=0.0485$ (18W/53L) |
| OGBench-Cube: Zoom (RH1, 0 dist., 7.3 mm) | **80.0 ± 3.1%** | 59.3 ± 2.9% | **−20.7 pp** | `T50` $p=1.66{\times}10^{-6}$ (14W/45L) |

*Table 5: Change in success when replacing Euclidean terminal cost with QM-Cost. The flat FourRoom and Zoom-JEPA AntMaze comparisons include batch-size differences. The other rows use the same solver batch size within each pair.*

![Effects of QM-Cost](figures/fig4_qmcost_regime_law.png)
*Figure 4: Effect of QM-Cost by task. Panel (a) compares the two costs with and without intermediate goals on FourRoom. Panel (b) shows the differences in success rates, in percentage points.*

On FourRoom, success with flat planning rises from 38.7% to 98.0% when we switch to QM-Cost. With Zoom-JEPA the corresponding change is from 98.7% to 100%. The small remaining margin limits what this benchmark can tell us about the additional value of recursion.

On Cube, QM-Cost reduces success from 73.3% to 50.0% at RH2 and from 80.0% to 59.3% at RH1. A distance learned from five-step blocks might be insensitive to small pose errors that matter for grasping. The experiments do not directly measure pose sensitivity or isolate distractor motion as the explanation for the FourRoom results.

---

## 7. Methodological Diagnostics and Rollouts

Two decisions changed how we interpreted the early runs. The scale of the learned distance affected when the planner split a route, and the source of the local cost affected when the graph planner skipped a waypoint.

![Two methodological diagnostics](figures/fig5_methodology_lessons.png)
*Figure 5: Development diagnostics. Panel (a) shows how the scale of the learned distance changes with training-set size on TwoRoom. Panel (b) compares graph planner variants using different veto rules. Table 6 gives the settings for each variant.*

### 7.1 Geodesic Scale Compression

On TwoRoom Dev at 75 steps, the uncalibrated model trained on 500 episodes reached 69% success. With 2,000 episodes, success fell to 33% even as the rank correlation with temporal distance rose from 0.939 to 0.956. The mean learned distance between random training pairs fell from 6.12 to 4.28 blocks.

The original threshold of 5.5 blocks exceeded the mean distance for the larger training set. Using a split threshold of 2.36 and a minimum horizon of five with the same saved weights raised success from 33% to 83% in this development run. Both settings changed together.

We chose the 0.55 multiplier after examining TwoRoom Dev. We then applied the saved weights and the same multiplier to 100 other episodes, without further tuning. Success on that split was 83.3% for the 2,000-episode models and 89.0% for the 4,000-episode models.

### 7.2 Veto variants

Our first implementation used the current latent distance as a proxy for the cost of planning directly to the goal. A later wrapper ran the direct solver but expected a cost field absent from the gradient solver output. It therefore kept the waypoint even after the extra solve. We label these historical runs as two-pass no-veto controls. One-pass controls omit the extra solve. These variants can consume different random draws.

The corrected wrapper uses the CEM solver's cost or computes the terminal cost from the gradient solver's predicted embeddings. On Cube with unregularized gradient planning, $k=8$, $H=2$ and $m=1$, the direct plan passed the threshold on 133/149, 132/146 and 135/146 opportunities across seeds. The pooled 90.7% is a selection frequency. The lower success with the veto enabled applies to this adaptation. It does not establish how the published ShortHops planner would behave on Cube.

| Benchmark | L2 proxy | No-Veto Control (Graph-Only) | Post-solver veto | Observation |
| :--- | :--- | :--- | :--- | :--- |
| Visual AntMaze (Adapt, 3-seed) | 50.7 ± 3.5% ($k=1$, 19.6% veto) | **87.3 ± 3.5%** ($k=1, \text{hop}=4$)<br>**83.3 ± 3.7%** ($k=8, \text{hop}=4$, 649 s) | 79.3 ± 3.7% ($k=1$, 37.5% opp veto; 1,408 s) | The two-pass control keeps the waypoint after a direct solve. |
| OGBench-Cube (Adapt $k=8$, 3-seed) | 29.3 ± 5.7% ($k=1$, 2.5% veto) | **53.3 ± 4.1%** ($k=8, h_2$, RH2, 178 s)<br>**62.7 ± 4.1%** ($k=8, h_2$, RH1, 308 s) | 5.3 ± 2.7% ($k=8$, 90.7% opp veto)<br>18.0 ± 3.1% ($h_5/m_2, H=4$, 2.2% wp) | At RH2 the veto selected the direct plan on 400/441 opportunities. |
| FourRoom Distractors (Adapt, 3-seed) | 94.0 ± 1.2% ($k=1$, 8.7% veto) | 96.0 ± 2.0% ($k=1, \text{hop}=4$, 140.9 st) | **100.0 ± 0.0%** ($k=8, \text{hop}=5$, 84.3 st, 331 s)<br>*98.7 ± 1.3% ($k=1, \text{hop}=4$, 119.7 st)* | All 150 trials succeeded with eight attachments and five-block hops. |
| Push-T ($h=25 / 50$, $n=100$) | 70.0% / 67.0% | 71.0% / 68.0% | **83.0%** / 66.0% ($k=1$, CEM) | The largest difference is at 25 steps. |
| Push-T ($h=75$, $n=100$) | 54.0% (18.1% veto) | 48.0% ($k=1$) | **61.7 ± 0.9%** (re-impl. $k=8$, 4k, 3-seed, 300 s)<br>*57.0% (2k, 289 s); 58.0% ($k=1$)* | At one attachment, success rose from 48% to 58%. |
| TwoRoom ($h=75$, $n=100$) | 76.0% ($k=1$, 0% veto) | 64.3 ± 1.9% (4k held-out, 3-seed)<br>*67.7 ± 1.8% (4k dev); 69.0 / 65.0% (2k)* | **64.3 ± 1.9%** (4k held-out) / 67.7 ± 1.8% (4k dev)<br>*2k: 69.0% held-out / 65.0% dev* | The saturation gate disables the veto. |

*Table 6: Graph planner variants. Veto rates count eligible decisions on which the direct plan replaced a waypoint. Rows can differ in $k$, hop length, training data and solver calls. In particular, the Cube proxy uses $k=1$, while the main two-block comparison uses $k=8$. TwoRoom disables the veto through its saturation gate.*

### 7.3 Qualitative Rollout Inspection

Figure 6 shows selected examples of the planners' behavior. We checked the success flags against the corresponding evaluation runs. The examples illustrate individual trials and do not estimate population success rates.

![Real rendered simulator rollout comparisons across four benchmarks](figures/fig6_qualitative_rollouts.png)
*Figure 6: Initial and final frames from four simulator rollouts. The Cube example uses task 46. H-JEPA-4 failed on this task for seeds 42 and 44 and succeeded for seed 43. The animation shows the seed 42 outcome.*

---

## 8. Related Work

**Latent world models and dynamics.** Unlike pixel-reconstruction world models such as DreamerV3 (Hafner et al., 2025) or reward-driven latent models such as TD-MPC2 (Hansen et al., 2024), JEPAs (LeCun, 2022; Assran et al., 2023; Assran et al., 2025; Balestriero & LeCun, 2025) predict strictly in abstract embedding space. DINO-WM (freezing DINOv2 features; Zhou et al., 2025), PLDM (Sobal et al., 2025), and LeWorldModel (Maes et al., 2026b), evaluated in `stable-worldmodel` (Maes et al., 2026a), established pixel-based visual MPC alongside counterfactual JEPA models (Balestriero et al., 2026). Concurrent works such as Flow-JEPA (replacing the dynamics predictor with flow matching during pretraining, +19 pp under noisy patches; Huo et al., 2026) and Drift-JEPA (post-training predictor weights on drifted rollouts; Yin et al., 2026) improve the underlying dynamics model itself. Zoom-JEPA is orthogonal to world-model pretraining and wraps any frozen single-level JEPA without changing backbone weights.

**Hierarchical, graph, and subgoal planning.** Graph-based planners include SoRB (Eysenbach et al., 2019), which runs Dijkstra over a Q-value replay graph; L3P (Zhang et al., 2021), which learns sparse parametric latent landmarks with soft-max Floyd-Warshall; and ShortHops (Oved & Wolf, 2026), which builds a hybrid directed successor and $k$-NN graph over offline 5-step block frames. Learned subgoal and trajectory methods include RIS (Chane-Sane et al., 2021), Diffuser (Janner et al., 2022), HIQL (Park et al., 2023), and OGBench baselines (Park et al., 2025), while world-model hierarchies include HWM (Zhang et al., 2026b) and multi-level H-JEPA (Zhang et al., 2026a). Concurrently, SAGE (Cheng et al., 2026) pairs a 20.7M deterministic Transformer subgoal generator with a 13.6M action-supervised Gaussian Mixture Model (GMM) option prior (34.3M total, trained on 14,948 Push-T and 8,000 LeWM-Cube episodes; 72.7% Push-T and 85.3% LeWM-Cube at $H=100$, a tail-goal suite without AntMaze or FourRoom), and FF-JEPA (Masip et al., 2026) predicts task-conditioned forward subgoals without goal images (its Table 6 Basement result showing diffusion frees stuck robots 77.5% vs. 46.5% for deterministic subgoals echoes our Flow vs. MSE ablation, even where deterministic subgoals edge diffusion on simpler Push-T and LIBERO-Goal tasks). Zoom-JEPA is 2.8× smaller than SAGE (12.15M), requires zero action labels for add-on training, discards test-time graphs ($O(1)$ memory), and allocates bisection depth dynamically.

**Quasimetrics and generative flows.** Our distance module is inspired by IQE (Wang & Isola, 2022) and QRL (Wang et al., 2023), replacing interval-union Lebesgue measures with grouped max-mean asymmetric ReLUs paired with expectile upper bounds (Kostrikov et al., 2022) and a subadditive reverse leak ($\epsilon_{\mathrm{rev}}=0.05$) that keeps gradients active during training and QM-Cost MPC. Our midpoint proposer uses Conditional Flow Matching (Lipman et al., 2023), AdaLN conditioning (Peebles & Xie, 2023), and logit-normal time sampling (Esser et al., 2024), echoing Implicit Behavioral Cloning (Florence et al., 2021) and Diffusion Policy (Chi et al., 2023) in avoiding mode averaging for contact-rich control, applied here in compact latent space (~14–16 ms per split).

**Concurrent cost shaping and amortized planning.** Table 7 situates Zoom-JEPA alongside concurrent late-2026 methods on the three official H-JEPA suites using authors' published numbers and exact dispersion metrics (SE vs. SD) as literature context. On frozen single-level LeWM, T2G (Yu & Ye, 2026) trains a 0.18M margin-ranking temporal cost without subgoals and EKR (Zhao et al., 2026) adds training-free episodic kernel repulsion (~25 ms/replan; lifting H-JEPA to 73.3% AntMaze, 64.0% Cube, 97.3% FourRoom). Comparing with our tables shows that flat $H=23$ cost shaping hits rollout drift on AntMaze (58.7% T2G vs. 86.0% Zoom-JEPA), both our QM-Cost alone (Flat+QM 98.0%, Table 5) and flow bisection alone (Zoom+L2 98.7%) surpass T2G (78.7% terminal-window / 81.3% dense) and EKR (62.7%) on FourRoom, and on Cube T2G helps over far-goal flat L2 (32.0% to 63.3%, shortening $H=4 \to 2$, while dense T2G drops to 4.0%) whereas short-subgoal L2 (73.3% $\mathrm{RH}=2$ / 80.0% $\mathrm{RH}=1$) wins once bisection enters the millimeter-accurate local regime (Section 6.3). For amortized control, WARP-JEPA (Li et al., 2026) trains action-supervised proposers over 30 frozen pretrained multi-level H-JEPA (L2–L4) checkpoints in 1.2–7.3 s/ep (9.6–18.8× faster than online GD on long-horizon tasks; 2.9–3.0× on Cube); Zoom-JEPA matches or approaches WARP-JEPA's strongest multi-level checkpoints (100.0% vs. 100.0% FourRoom, 73.3% $\mathrm{RH}=2$ / 80.0% $\mathrm{RH}=1$ vs. 80.7% Cube L2, and 86.0% vs. 88.7% AntMaze L4 while exceeding WARP-JEPA L2/L3 at 78.7–80.7%) on frozen single-level LeWM with action-free add-on training. In parallel, INTACT (95.6 ± 0.6% SD at 3.9–4.8 ms; Table XXIII audits short-horizon LeWM Cube as starting 38.4% solved; Sun et al., 2026) and Fast-JEPA (96.5 ± 0.7% SD at 10.9 ms; Zhang et al., 2026c) advance short-horizon (`goal_offset=25`) latency via end-to-end retraining.

| Method (Source / Regime) | Backbone Req. | Graph | Visual AntMaze | OGBench-Cube | FourRoom Dist. | Eval Speed / Notes |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- |
| **Flat LeWM** (our 3-seed repro) | Frozen 1-Lvl | $O(1)$ | 16.7 ± 1.8% (SE) | 23.3 ± 2.4% (SE) | 38.7 ± 7.7% (SE) | Unamortized GD (6.0–52.2 s/ep; bs=1 Cube, bs=5 rest) |
| **EKR on LeWM** (pub.; Zhao et al., 2026) | Frozen 1-Lvl (0-train) | $O(1)$ | 30.0 ± 9.2% (SD) | 39.3 ± 7.6% (SD) | 62.7 ± 5.8% (SD) | Training-free (~25 ms/replan) |
| **T2G on LeWM** (pub.; Yu & Ye, 2026) | Frozen 1-Lvl (0.18M) | $O(1)$ | 58.7 ± 2.4% (SE) | 63.3 ± 0.7% (SE) | 78.7–81.3 ± 2.9% (SE) | Flat cost only (Cube $H=4 \to 2$) |
| **ShortHops-Adapt** (our audit) | Frozen 1-Lvl (0-train) | $O(N)$ (304–500k) | **87.3 ± 3.5%** ($k=1$ NV, SE)<br>**83.3 ± 3.7%** ($k=8, h_4$ NV, SE) | 53.3 ± 4.1% ($k=8$ RH2, SE)<br>62.7 ± 4.1% ($k=8$ RH1, SE) | **100.0 ± 0.0%** ($k=8$ TV, SE) | $k=8$: 13.0 s/ep AntMaze (1-pass NV, bs=10), 3.6/6.2 s Cube (RH2/RH1), 6.6 s FourRoom (TV) |
| **H-JEPA** (pub.; Zhang et al., 2026a) | Retrained 3–4 Lvl | $O(1)$ | 73.3 ± 3.5% (SE, L3) | 62.7 ± 2.4% (SE, L4) | 96.0 ± 1.1% (SE, L3) | Multi-level pretrain (HWM-3: 99.3%) |
| **WARP-JEPA** (pub.; Li et al., 2026) | Frozen Multi-Lvl H-JEPA | $O(1)$ | 80.7 ± 2.7% (L3)<br>**88.7 ± 0.7%** (L4, SE) | **80.7 ± 2.9%** (L2, SE) | **100.0 ± 0.0%** (L2/L3, SE) | Amortized (1.2–7.3 s/ep, bs=1); action-sup. |
| **Zoom-JEPA (Ours)** (3-seed) | **Frozen 1-Lvl** (12.2–12.7M) | **$O(1)$** | **86.0 ± 4.2%** (v2, SE)<br>**84.7 ± 1.8%** (v3, SE) | **73.3 ± 2.7%** (RH2, SE)<br>**80.0 ± 3.1%** (RH1, SE) | **100.0 ± 0.0%** (QM, SE)<br>**98.7 ± 0.7%** (L2, SE) | Action-free add-on; unamortized GD (4.2–26.0 s/ep; bs=1 Cube, bs=5 rest) |

*Table 7: Late-2026 landscape comparison on the three official 3-to-4-level H-JEPA and frozen LeWM suites. External published rows (EKR, T2G, H-JEPA, WARP-JEPA) report authors' published numbers under their own protocols and dispersion metrics (SE vs. SD labeled explicitly) as literature context rather than locally re-run paired tests. Concurrent short-horizon retrained systems (INTACT, Fast-JEPA, Flow-JEPA, Drift-JEPA) and different-suite subgoal planners (SAGE, FF-JEPA) are discussed in Section 8.*

---

## 9. Limitations

**Training and memory.** Zoom-JEPA needs offline training and stores 12.15 to 12.74 million additional parameters. A graph planner can use cached embeddings directly. Its memory footprint grows with the graph, but it was faster on AntMaze and FourRoom under the settings tested. Timings across different batch sizes do not isolate the cost of waypoint selection.

**Latency.** The local solver still optimizes actions online. Dividing evaluation wall time by the number of trials gives throughput under the reported batch sizes. This is a poor estimate of the latency an individual robot would experience.

**Coverage and scope.** With 500 training episodes on Push-T, the early uncalibrated planner achieved 47% success and the graph baseline achieved 48%. We evaluated simulated tasks with visual goals and offline trajectories. Performance with sparse coverage, new goal modalities and physical robots remains open.

---

## 10. Conclusion and Discussion

Intermediate goals let a short-horizon controller reach distant targets without querying a replay graph. The strongest evidence in our experiments comes from held-out TwoRoom and from Cube at matched replanning intervals. On Push-T, an adaptive horizon remains a plausible contributor to the improvement.

The choice of baseline changes the interpretation on the navigation tasks. On AntMaze the graph planner is competitive despite a smaller data budget. On FourRoom, a change to the terminal cost alone brings flat planning within two percentage points of the highest observed success rate.

The midpoint comparison leaves a narrower question open. How much of the gain comes from representing several plausible routes, and how much comes from a larger model and the opportunity to rank eight samples? The experiments here measure their combined effect.

---

## References

- Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., et al. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. *CVPR*.
- Assran, M., Bardes, A., Fan, D., Garrido, Q., Howes, R., et al. (2025). V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning. *arXiv preprint arXiv:2506.09985*.
- Balestriero, R., & LeCun, Y. (2025). LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. *arXiv preprint arXiv:2511.08544*.
- Balestriero, R., LeCun, Y., & Varaku, K. (2026). Counterfactual World Models: JEPAs That Reason About "What If". *arXiv preprint arXiv:2611.24778*.
- Chane-Sane, E., Schmid, C., & Laptev, I. (2021). Goal-Conditioned Reinforcement Learning with Imagined Subgoals. *ICML*.
- Cheng, L., Zhang, Q., & Wang, Y. (2026). SAGE: Subgoal-Conditioned Action Generation for Latent World Model Planning. *arXiv preprint arXiv:2607.17973*.
- Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., et al. (2023). Diffusion Policy: Visuomotor Policy Learning via Action Diffusion. *RSS*.
- Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., et al. (2024). Scaling Rectified Flow Transformers for High-Resolution Image Synthesis. *ICML*.
- Eysenbach, B., Salakhutdinov, R., & Levine, S. (2019). Search on the Replay Buffer: Bridging Planning and Reinforcement Learning. *NeurIPS*.
- Florence, P., Lynch, C., Zeng, A., Ramirez, O., Wahid, A., et al. (2021). Implicit Behavioral Cloning. *CoRL*.
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2025). Mastering diverse control tasks through world models. *Nature*.
- Hansen, N., Su, H., & Wang, X. (2024). TD-MPC2: Scalable, Robust World Models for Continuous Control. *ICLR*.
- Huo, Y., Song, Z., & Luo, Y. (2026). Flow-JEPA: Robust Latent Dynamics for JEPA World Models via Flow Matching. *arXiv preprint arXiv:2608.29029*.
- Janner, M., Du, Y., Tenenbaum, J. B., & Levine, S. (2022). Planning with Diffusion for Flexible Behavior Synthesis. *ICML*.
- Kostrikov, I., Nair, A., & Levine, S. (2022). Offline Reinforcement Learning with Implicit Q-Learning. *ICLR*.
- LeCun, Y. (2022). A Path Towards Autonomous Machine Intelligence. *OpenReview*.
- Li, J., Zhou, Z., Wang, K., Wang, Z., Zhao, Q., et al. (2026). WARP-JEPA: World-Model-in-the-Loop Amortized Rollout Planning for Frozen Hierarchical Joint-Embedding Predictive Architectures. *arXiv preprint arXiv:2611.10806*.
- Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M., & Le, M. (2023). Flow Matching for Generative Modeling. *ICLR*.
- Maes, L., Le Lidec, Q., Facury, L., Massaudi, N., Chaurasia, A., et al. (2026a). stable-worldmodel: A Platform for Reproducible World Modeling Research and Evaluation. *NeurIPS*.
- Maes, L., Le Lidec, Q., Scieur, D., LeCun, Y., & Balestriero, R. (2026b). LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels. *NeurIPS*.
- Masip, S., Swinnen, J., Du, Y., Detry, R., & Tuytelaars, T. (2026). FF-JEPA: Action-Free Task-Conditioned Subgoal Learning for Long-Horizon Planning with Latent World Models. *arXiv preprint arXiv:2606.09311*.
- Oved, T., & Wolf, L. (2026). Short Hops, Long Plans: Training-Free Long-Horizon Planning with JEPA World Models. *arXiv preprint arXiv:2612.11606*.
- Park, S., Ghosh, D., Eysenbach, B., & Levine, S. (2023). HIQL: Offline Goal-Conditioned RL with Latent States as Actions. *NeurIPS*.
- Park, S., Frans, K., Eysenbach, B., & Levine, S. (2025). OGBench: Benchmarking Offline Goal-Conditioned RL. *ICLR*.
- Peebles, W., & Xie, S. (2023). Scalable Diffusion Models with Transformers. *ICCV*.
- Rubinstein, R. Y. (1999). The Cross-Entropy Method for Combinatorial and Continuous Optimization. *Methodology and Computing in Applied Probability*.
- Sobal, V., Zhang, W., Cho, K., Balestriero, R., Rudner, T. G. J., & LeCun, Y. (2025). Learning from Reward-Free Offline Data: A Case for Planning with Latent Dynamics Models. *NeurIPS*.
- Sun, J., Geng, Q., Du, J., Xu, H., Wang, Y., et al. (2026). INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models. *arXiv preprint arXiv:2607.26056*.
- Wang, T., & Isola, P. (2022). Improved Representation of Asymmetrical Distances with Interval Quasimetric Embeddings. *NeurReps*.
- Wang, T., Torralba, A., Isola, P., & Zhang, A. (2023). Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning. *ICML*.
- Yin, M., Yin, J., Zhang, K., Ji, K., Zhang, Z., et al. (2026). Drift-JEPA: Drift-Aware Joint-Embedding Predictive World Models for Long-Horizon Visual Planning. *arXiv preprint arXiv:2612.22331*. (Accepted at AAAI 2027.)
- Yu, R., & Ye, F. (2026). Time-to-Goal: Learned Temporal Metrics for Long-Horizon Planning with JEPA World Models. *arXiv preprint arXiv:2611.05847*.
- Zhang, L., Yang, G., & Stadie, B. C. (2021). World Model as a Graph: Learning Latent Landmarks for Planning. *ICML*.
- Zhang, W., Terver, B., Rabbat, M., LeCun, Y., & Balestriero, R. (2026a). H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning. *arXiv preprint arXiv:2610.06805*.
- Zhang, W., Terver, B., Zholus, A., Chitnis, S., Sutaria, H., et al. (2026b). Hierarchical Planning with Latent World Models. *CoRL*.
- Zhang, Y., Yu, B., Lian, S., Liu, H., Wu, C., et al. (2026c). Fast-JEPA: Advancing the Success–Latency Frontier for Latent World Models. *arXiv preprint arXiv:2611.25927*.
- Zhao, Y., Yang, B., Wang, R., Guo, H., Yang, F., et al. (2026). Escaping Latent Traps by Remembering: Training-Free Episodic Kernel Repulsion for World-Model Planning. *arXiv preprint arXiv:2611.22470*.
- Zhou, G., Pan, H., LeCun, Y., & Pinto, L. (2025). DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning. *ICML*.

---

# Appendix

## Appendix A: Architecture and Hyperparameters

All trainable module sizes are computed directly from `src/zoom_jepa/models.py` and summarized in Table A1. Compared with end-to-end multi-level H-JEPA checkpoints, which add +90.0 MB on AntMaze (49.6 to 139.5 MB), +143.7 MB on Cube (45.3 to 189.0 MB), and +28.1 MB on FourRoom (59.1 to 87.1 MB) trained from pixels, Zoom-JEPA adds a uniform 48.6–51.0 MB trained purely on cached embeddings.

| $D$ | Benchmarks | Quasimetric ($d_\theta$) | Midpoint Flow ($p_\psi$) | Total Zoom-JEPA (fp32) | MSE Head (Total with QM) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 192 | Push-T, TwoRoom, Cube, FourRoom | 3,515,969 (3.52M) | 8,634,560 (8.63M) | **12,150,529 (12.15M, 48.6 MB)** | 4.60M (8.12M) |
| 384 | Visual AntMaze | 3,614,273 (3.61M) | 9,126,272 (9.13M) | **12,740,545 (12.74M, 51.0 MB)** | 4.99M (8.61M) |

*Table A1: Exact trainable parameter counts across both evaluated latent dimensions ($D=192$ and $D=384$), computed directly from `src/zoom_jepa/models.py`.*

**Training configuration.** `QuasimetricStepDistance` uses `hidden_dim=512`, `n_blocks=3`, $K_q=64$, $G_q=8$, $\epsilon_{\mathrm{rev}}=0.05$, $\beta_{\mathrm{push}}=0.25$, and AdamW ($\text{lr}=10^{-3}$, weight decay $10^{-4}$, cosine schedule to $5\times 10^{-5}$, gradient clip 2.0, batch size 1024, 6k–10k steps). The multi-step term samples $\Delta = \max(1, \lfloor u \cdot \Delta_{\max} \rfloor) \in [1, \Delta_{\max}-1]$. On 2D Push-T and TwoRoom (`models.py`), $\mathcal{L}_{\mathrm{push}}$ mixes 50/50 cross-episode and reversed pairs scaled by $1/4$ with `raw_scale=0.0`; on 3D and distractor suites (`stitching.py`), $\mathcal{L}_{\mathrm{push}}$ is unattenuated (1/3 cross-episode and 2/3 reversed in v2; 1/3 each with stitched pairs in v3), initializes `raw_scale=3.0`, fits the normalizer on up to 65,536 points, and v3 adds $+1.0\,\mathcal{L}_{\mathrm{stitch}}$ on $d_\theta$.

`ConditionalMidpointFlow` uses `hidden_dim=512`, 4 AdaLN residual blocks (gate bias initialized to 0.5), logit-normal $\tau$, 3% $z_b$ jitter on 25% of samples per batch, ±15% $\hat{d}$ jitter on all samples during the first 90% of steps, and AdamW ($\text{lr}=10^{-3}$, batch size 1024, 8k–12k steps). Mean combined neural training times on one A100-40GB GPU are 133.2 s (Push-T 2k; 146.9 s at 4k), 135.7 s (TwoRoom 2k; 131.3 s at 4k), 173.8 s (FourRoom), 182.2 s (Cube), 226.8 s (AntMaze v2, 2-seed mean over s43/s44 as s42 loaded cache), and 293.1 s (AntMaze v3, 2-seed mean, plus 75.5–95.1 s, mean 83.8 s, for offline $k$-NN graph and 300k triplet synthesis).

**Inference and local solver settings.** Test-time midpoint sampling uses $K=8$, 7 Heun steps plus 1 Euler step, $\lambda_{\mathrm{bal}}=0.35$, $\lambda_{\mathrm{shrink}}=1.0$, $h_{\max} = \min(h_{\max,0}, 0.55\,\bar{d}_{\theta,\mathrm{rand}})$ with $h_{\max,0} = 5.5$ (Push-T and TwoRoom), 4.8 (AntMaze and FourRoom), and 2.4 (Cube), and `max_depth` of 4 (Cube), 5 (Push-T, TwoRoom, FourRoom), and 6 (AntMaze). Push-T and TwoRoom use `CEMSolver` ($H=5$, 300 samples, 30 iterations, `init_action=None`), while the three H-JEPA suites use `GradientSolver` (90 steps, `cost_last_n=2`).

Specifically, Visual AntMaze uses 100 samples with $H=23$, $\text{lr}=0.3$, `bs=5` for Flat, `ant_l3.yaml` (`bs=5` repro, `bs=1` verbatim s42) for H-JEPA-3, and $H=4$, $\text{lr}=0.06$ for Zoom-JEPA (`bs=5` v2/v3; `bs=10` MSE/QM-Cost) and ShortHops-Adapt (`bs=10`). OGBench-Cube (`bs=1` across all arms) uses $H=4$, 800 samples, $\text{lr}=0.05$ for Flat (`cube_flat.yaml`), `cube_l4.yaml` (L1 $H=2$, 200 samples, $\text{lr}=0.1$, `action_cost_weight=0.2`, $H=(2,2,1,1)$) for H-JEPA-4, and $H=2$, 400 samples, $\text{lr}=0.1$, `action_cost_weight=0.0` for Zoom-JEPA and ShortHops-Adapt. FourRoom Distractors uses $H=23$, 200 samples, $\text{lr}=0.1$ for Flat (`bs=5` on s42 [1,812 s], `bs=10` on s43/s44 [879–986 s] and Flat+QM), `fourroom_l3.yaml` (`bs=5`) for H-JEPA-3/HWM-3, and $H=4$, 100 samples, $\text{lr}=0.1$ for Zoom-JEPA (`bs=5` across L2, QM, and QM-MSE) and ShortHops-Adapt (`bs=10`). Raising `gd_batch_size` from 5 to 10 increases GPU throughput (e.g., AntMaze MSE 872 s and QM-Cost 823 s vs. v2 1,302 s) and alters `GradientSolver`'s batch-averaged early-stopping check.

## Appendix B: Failure-Case Analysis

We group trials by task and count the number of seeds that succeed. The 2,000-episode Push-T and TwoRoom models in this analysis differ from the 4,000-episode models in the main comparison.

| Benchmark (Zoom-JEPA Arm) | Failures | 3/3 Pass | 1–2/3 Mixed | 0/3 Pass | Mean Depth | Observed outcomes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Visual AntMaze (v2) | 21/150 (14.0%) | 32/50 | 18/50 | **0/50** | 1.12 | All tasks succeeded at least once. |
| OGBench-Cube ($\mathrm{RH}=2$) | 40/150 (26.7%) | 21/50 | 27/50 | 2/50 | 0.52 | Two tasks failed under every seed. |
| OGBench-Cube ($\mathrm{RH}=1$) | 30/150 (20.0%) | 26/50 | 24/50 | **0/50** | 0.41 | All tasks succeeded at least once. |
| Push-T ($h=75$, 2k Unified) | 98/300 (32.7%) | 40/100 | 48/100 | 12/100 | 1.00 | Twelve episodes failed under every seed. |
| TwoRoom ($h=75$, 2k Unified) | 54/300 (18.0%) | 69/100 | 24/100 | 7/100 | 1.20 | Seven development episodes failed under every seed. |
| FourRoom Dist. (QM-Cost) | **0/150 (0.0%)** | 50/50 | 0/50 | **0/50** | 0.88 | All trials succeeded. |

*Table B1: Task outcomes across three seeds. The failures column counts trials. The next three columns count tasks with three, one or two, and zero successes, respectively. Mean depth is the logged planning depth.*

On AntMaze, 32 of 50 tasks succeeded under all three seeds. Of the remaining 18, fifteen succeeded twice and three succeeded once. The counts show variation across seeds but do not identify its cause.

On Cube, 40 of 150 trials failed at RH2 and 30 failed at RH1. Of the paired trials, 19 changed from failure to success and nine changed from success to failure. No task failed under all three seeds at RH1.

For the 2,000-episode models at 75 steps, the Push-T dataset episode IDs that failed under all three seeds were 1410, 2822, 6961, 8212, 10158, 11712, 12033, 12621, 13235, 13521, 14032 and 16080. On TwoRoom Dev the corresponding IDs were 1276, 1411, 6970, 7115, 7756, 9202 and 9389.

## Appendix C: Complete Per-Seed Scoreboard

Table C1 gives seed-level success rates and evaluation times for the principal comparisons. The Push-T and TwoRoom rows use a 75-step goal offset. H and D denote held-out and development splits.

| Benchmark | Arm | S42 | S43 | S44 | Mean ± SE | Pooled | Steps | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Push-T ($h=75$) | Zoom-JEPA v2 (4k, 3-seed) | 70.0% | 68.0% | 73.0% | **70.3 ± 1.5%** | 211/300 | n/a | 252.8 |
| Push-T ($h=75$) | ShortHops (re-impl., $k=8$, 4k) | 60.0% | 62.0% | 63.0% | 61.7 ± 0.9% | 185/300 | n/a | 299.9 |
| Push-T ($h=75$) | Zoom-JEPA v2 (2k, 3-seed) | 71.0% | 66.0% | 65.0% | 67.3 ± 1.9% | 202/300 | n/a | 251.6 |
| Push-T ($h=75$) | ShortHops (re-impl., $k=8$, 2k) | 57.0% | n/a | n/a | 57.0% (s42) | 57/100 | n/a | 288.9 |
| TwoRoom Held-Out (1337) | Flat LeWM (s42) | 31.0% | n/a | n/a | 31.0% (s42) | 31/100 | n/a | 232.2 |
| TwoRoom Held-Out (1337) | ShortHops (re-impl., $k=8$, 4k) | 62.0% | 68.0% | 63.0% | 64.3 ± 1.9% | 193/300 | n/a | 223.7 |
| TwoRoom Held-Out (1337) | ShortHops (re-impl., $k=8$, 2k) | 69.0% | n/a | n/a | 69.0% (s42) | 69/100 | n/a | 211.2 |
| TwoRoom Held-Out (1337) | Zoom-JEPA v2 (4k, saved weights) | 91.0% | 87.0% | 89.0% | **89.0 ± 1.2%** | 267/300 | n/a | 223.7 |
| TwoRoom Held-Out (1337) | Zoom-JEPA v2 (2k, saved weights) | 85.0% | 81.0% | 84.0% | 83.3 ± 1.2% | 250/300 | n/a | 217.7 |
| TwoRoom Dev (s42) | Zoom-JEPA v2 (4k, 3-seed) | 82.0% | 80.0% | 83.0% | **81.7 ± 0.9%** | 245/300 | n/a | 220.3 |
| TwoRoom Dev (s42) | ShortHops (re-impl., $k=8$, 4k) | 71.0% | 65.0% | 67.0% | 67.7 ± 1.8% | 203/300 | n/a | 222.7 |
| TwoRoom Dev (s42) | Zoom-JEPA v2 (2k, 3-seed) | 82.0% | 79.0% | 85.0% | **82.0 ± 1.7%** | 246/300 | n/a | 232.3 |
| TwoRoom Dev (s42) | ShortHops (re-impl., $k=8$, 2k) | 65.0% | n/a | n/a | 65.0% (s42) | 65/100 | n/a | 197.9 |
| Visual AntMaze | Flat `ant_lewm` ($H=23$, bs=5) | 14.0% | 16.0% | 20.0% | 16.7 ± 1.8% | 25/150 | 216.7 | 2,612.4 |
| Visual AntMaze | H-JEPA-3 (Repro, bs=5) | 56.0% | 72.0% | 74.0% | 67.3 ± 5.7% | 101/150 | 268.4 | 1,230.4 |
| Visual AntMaze | H-JEPA-3 (Verbatim bs=1) | 60.0% | n/a | n/a | 60.0% (s42) | 30/50 | 267.6 | 6,807.3 |
| Visual AntMaze | ShortHops-Adapt ($k=8, h_4$ 1-pass NV) | 86.0% | 76.0% | 88.0% | **83.3 ± 3.7%** | 125/150 | **189.3** | **648.8** |
| Visual AntMaze | ShortHops-Adapt ($k=8, h_5$ unm. NV) | 60.0% | 72.0% | 72.0% | 68.0 ± 4.0% | 102/150 | 191.1 | 734.2 |
| Visual AntMaze | ShortHops-Adapt ($k=1, h_4$ True Veto) | 72.0% | 84.0% | 82.0% | 79.3 ± 3.7% | 119/150 | 216.6 | 1,407.6 |
| Visual AntMaze | ShortHops-Adapt ($k=1, h_4$ 2-pass NV) | 82.0% | 86.0% | 94.0% | **87.3 ± 3.5%** | 131/150 | 231.2 | 1,499.7 |
| Visual AntMaze | ShortHops-Adapt ($k=1, h_4$ 1-pass NV) | 74.0% | n/a | n/a | 74.0% (s42) | 37/50 | 212.7 | 883.0 |
| Visual AntMaze | Zoom-JEPA v2 (NoStitch, bs=5) | 78.0% | 88.0% | 92.0% | **86.0 ± 4.2%** | 129/150 | 201.9 | 1,301.5 |
| Visual AntMaze | Zoom-JEPA v3 (Offl. Stitched, bs=5) | 88.0% | 84.0% | 82.0% | **84.7 ± 1.8%** | 127/150 | 228.5 | 1,050.7 |
| Visual AntMaze | Zoom-JEPA v2 (MSE Abl., bs=10) | 72.0% | 72.0% | 82.0% | 75.3 ± 3.3% | 113/150 | 214.4 | 871.7 |
| Visual AntMaze | Zoom-JEPA v2 (QM-Cost, bs=10) | 80.0% | 66.0% | 90.0% | 78.7 ± 7.0% | 118/150 | 212.4 | 822.9 |
| OGBench-Cube | Flat `cube_lewm` ($\mathrm{RH}=2$) | 20.0% | 28.0% | 22.0% | 23.3 ± 2.4% | 35/150 | 15.0 | 301.0 |
| OGBench-Cube | Flat `cube_lewm` ($\mathrm{RH}=1$) | 26.0% | 30.0% | 24.0% | 26.7 ± 1.8% | 40/150 | 12.8 | 454.7 |
| OGBench-Cube | ShortHops-Adapt ($h_5/m_2, H=4$, TV) | 16.0% | 24.0% | 14.0% | 18.0 ± 3.1% | 27/150 | 15.0 | 285.1 |
| OGBench-Cube | ShortHops-Adapt ($k=8, h_2$ NV, RH2) | 46.0% | 60.0% | 54.0% | 53.3 ± 4.1% | 80/150 | 15.1 | **178.5** |
| OGBench-Cube | ShortHops-Adapt ($k=8, h_2$ NV, RH1) | 62.0% | 70.0% | 56.0% | 62.7 ± 4.1% | 94/150 | 10.7 | 307.8 |
| OGBench-Cube | ShortHops-Adapt ($k=8, h_2$ TV, RH2) | 8.0% | 0.0% | 8.0% | 5.3 ± 2.7% | 8/150 | 6.1 (2s) | 361.8 |
| OGBench-Cube | ShortHops-Adapt ($k=1, h_2$ NV, RH2) | 28.0% | 32.0% | 20.0% | 26.7 ± 3.5% | 40/150 | 19.2 | 415.6 |
| OGBench-Cube | H-JEPA-3 (Repro, RH2) | 52.0% | 58.0% | 50.0% | 53.3 ± 2.4% | 80/150 | 14.7 | 232.8 |
| OGBench-Cube | H-JEPA-4 (Repro, RH2) | 56.0% | 66.0% | 40.0% | 54.0 ± 7.6% | 81/150 | 14.1 | 263.4 |
| OGBench-Cube | H-JEPA-4 (Verbatim chunk=1) | 48.0% | n/a | n/a | 48.0% (s42) | 24/50 | 14.2 | 282.2 |
| OGBench-Cube | H-JEPA-4 (Repro, RH1) | 34.0% | 26.0% | 34.0% | 31.3 ± 2.7% | 47/150 | 18.7 | 454.1 |
| OGBench-Cube | Zoom-JEPA v2 (H2/RH2) | 76.0% | 76.0% | 68.0% | **73.3 ± 2.7%** | 110/150 | 15.4 | 210.3 |
| OGBench-Cube | Zoom-JEPA v2 (Adaptive RH1) | 84.0% | 74.0% | 82.0% | **80.0 ± 3.1%** | 120/150 | **10.5** | 228.1 |
| OGBench-Cube | Zoom-JEPA v2 (MSE, RH2) | 64.0% | 70.0% | 46.0% | 60.0 ± 7.2% | 90/150 | 16.1 | 208.6 |
| OGBench-Cube | Zoom-JEPA v2 (QM-Cost RH2) | 42.0% | 58.0% | 50.0% | 50.0 ± 4.6% | 75/150 | 15.4 | 255.3 |
| OGBench-Cube | Zoom-JEPA v2 (QM-Cost RH1) | 54.0% | 64.0% | 60.0% | 59.3 ± 2.9% | 89/150 | 11.7 | 424.0 |
| FourRoom Dist. | Flat `fourroom_lewm` (L2, bs=5/10) | 32.0% | 54.0% | 30.0% | 38.7 ± 7.7% | 58/150 | 172.5 | 1,225.6 |
| FourRoom Dist. | Flat `fourroom_lewm` (QM-Cost, bs=10) | 96.0% | 100.0% | 98.0% | **98.0 ± 1.2%** | 147/150 | 173.0 | 779.5 |
| FourRoom Dist. | ShortHops-Adapt ($k=8, h_5$ TV, bs=10) | **100.0%** | **100.0%** | **100.0%** | **100.0 ± 0.0%** | **150/150** | **84.3** | **331.5** |
| FourRoom Dist. | ShortHops-Adapt ($k=1, h_4$ TV, bs=10) | 96.0% | 100.0% | 100.0% | 98.7 ± 1.3% | 148/150 | 119.7 | 399.6 |
| FourRoom Dist. | ShortHops-Adapt ($k=1, h_4$ NV, bs=10) | 98.0% | 98.0% | 92.0% | 96.0 ± 2.0% | 144/150 | 140.9 | 563.8 |
| FourRoom Dist. | H-JEPA-3 (Repro, bs=5) | 98.0% | 98.0% | 90.0% | 95.3 ± 2.7% | 143/150 | 173.2 | 571.5 |
| FourRoom Dist. | HWM-3 (Repro, bs=5) | 94.0% | 100.0% | 98.0% | 97.3 ± 1.8% | 146/150 | 167.0 | 706.0 |
| FourRoom Dist. | Zoom-JEPA v2 (L2Cost, bs=5) | 100.0% | 98.0% | 98.0% | **98.7 ± 0.7%** | 148/150 | 133.5 | 373.7 |
| FourRoom Dist. | Zoom-JEPA v2 (QM-Cost, bs=5) | **100.0%** | **100.0%** | **100.0%** | **100.0 ± 0.0%** | **150/150** | 126.8 | 470.6 |
| FourRoom Dist. | Zoom-JEPA v2 (QM-Cost MSE, bs=5) | 100.0% | 98.0% | 100.0% | 99.3 ± 0.7% | 149/150 | 131.3 | 534.2 |

*Table C1: Per-seed results. Times and steps are averages over seeds with observations. For the Cube post-solver veto, seed 43 had no successes, so only seeds 42 and 44 contribute to steps to success. NV denotes no veto, TV the post-solver veto, and 1p and 2p distinguish one and two solver calls.*

## Appendix D: Compute Budget and Reproducibility

**Compute estimate.** At USD 2.10 per A100 hour, the recorded GPU time for data preparation, training, evaluation and rollout rendering corresponds to an estimated USD 72.54. This covers the original experiments and diagnostics. A new run may have different costs.

**Preprocessing and data splits.** On Push-T and TwoRoom, the action and proprioception scalers use the full dataset, including evaluation episodes, for all methods. The episode exclusions apply to planner training pairs and graph construction. A post-training rank-correlation diagnostic uses the first 64 evaluation latents. The split threshold uses the mean learned distance on training latents. Euclidean scale statistics use training latents on Push-T and TwoRoom and separate validation latents on the three gradient-solver tasks. Those tasks use the evaluation files distributed with H-JEPA. The repository includes the configurations, evaluation summaries and scripts for the statistical analyses.
