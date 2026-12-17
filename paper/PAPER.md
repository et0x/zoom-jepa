# Think Coarse, Act Fine: Graph-Free Recursive Quasimetric Flow Planning in Frozen JEPA World Models

**Michael Jon Scott**  
Independent Researcher · [`scomijo@gmail.com`](mailto:scomijo@gmail.com) · [X: `@neur0mancy`](https://x.com/neur0mancy)  
**Code:** [https://github.com/et0x/zoom-jepa](https://github.com/et0x/zoom-jepa) · **Project Page:** [https://et0x.github.io/zoom-jepa/](https://et0x.github.io/zoom-jepa/)

---

## Abstract

Single-level Joint-Embedding Predictive Architecture (JEPA) world models such as LeWorldModel (LeWM) plan effectively over short horizons, yet drop from roughly 80% to 16–39% success on long-horizon visual tasks. Prior work addresses this collapse by pretraining multi-level pixel encoders (H-JEPA) or searching half-million-node offline replay graphs (ShortHops). We show that frozen single-level LeWM encoders already localize physical state sharply (13.6 cm on Visual AntMaze, 7.3 mm on OGBench-Cube, and 3.0 px on FourRoom Distractors), pointing to a global metric and planning-horizon bottleneck rather than a representation deficit. We introduce Zoom-JEPA, a lightweight, graph-free recursive planning layer trained strictly on cached offline embeddings of a frozen single-level world model. Zoom-JEPA pairs an exact-triangle-inequality asymmetric quasimetric distance, a multimodal conditional flow matching midpoint generator, a self-calibrated lazy bisection stack, and an optional zero-retraining quasimetric local cost (QM-Cost). Across five 2026 JEPA benchmarks under task-clustered and three-seed audits, Zoom-JEPA lifts frozen flat LeWM by +50.0 to +69.3 percentage points (pp), outperforms reproduced multi-level H-JEPA on Visual AntMaze (86.0% vs. 67.3%), OGBench-Cube (73.3% vs. 54.0%; 80.0% adaptive), and FourRoom Distractors (100.0% vs. 95.3%), exceeds 402k-node ShortHops by +46.7 pp on OGBench-Cube, and ties 500k-node ShortHops on static AntMaze with $O(1)$ graph memory. We also establish a QM-Cost regime law and document two evaluation pitfalls: geodesic scale compression and gradient-solver veto exploitation.

---

## 1. Introduction

Imagine driving across an unfamiliar city during rush hour. You do not begin by computing the steering-wheel angle required ten miles ahead. Instead, you think coarse and act fine: first you select a neighborhood bridging your origin and destination, then a road reaching that neighborhood, and only for the block directly ahead do you compute exact lane changes. Distant geometry remains coarse until you get close enough for fine motor actions to matter.

Current single-level visual world models built on Joint-Embedding Predictive Architectures (JEPAs; LeCun, 2022; Assran et al., 2023; Zhou et al., 2025; Maes et al., 2026b) plan in the opposite manner. Given a current camera frame encoded as $z_t$ and a goal image encoded as $z_{\mathrm{goal}}$, flat Model Predictive Control (MPC) optimizes an entire long sequence of low-level actions in one shot so that the predicted final latent lands near $z_{\mathrm{goal}}$. This strategy reaches 79–82% success on short 25-step tasks, then collapses to 16–39% when horizons grow to 60–350 steps across multi-room mazes, 3D locomotion, or 3D object manipulation. As Oved & Wolf (2026) analyze, latent Euclidean distances saturate within a few steps and multi-step predictor unrolls compound dynamics errors exponentially.

Two main approaches address this horizon wall, each with a clear structural cost. End-to-end hierarchical pretraining (H-JEPA; Zhang et al., 2026a) trains 2 to 4 temporal-abstraction levels jointly from raw pixels so upper levels plan slowly over coarse states while lower levels track short subgoals, incurring heavy multi-level retraining. Training-free topological replay graphs (ShortHops; Oved & Wolf, 2026) keep the single-level JEPA frozen and run Dijkstra search over an offline frame graph at test time, requiring hundreds of thousands of stored nodes and struggling whenever object configurations combine in unseen ways.

![Overview of Zoom-JEPA versus flat single-level MPC](figures/fig1_method_overview.png)
*Figure 1: Overview of Zoom-JEPA (Think Coarse, Act Fine) versus flat single-level MPC. **(a)** Flat MPC unrolls a frozen single-level JEPA predictor over a long horizon toward a saturated Euclidean goal, compounding drift. Zoom-JEPA keeps the encoder and predictor completely frozen and maintains a lazy persistent bisection stack that splits only the immediate leg until it fits the local planner's short horizon. **(b)** Multimodal Conditional Flow Matching proposes $K=8$ on-manifold detour candidates around obstacles, ranked by our exact-triangle-inequality asymmetric quasimetric $d_\theta$, avoiding the mode-averaging wall collisions of deterministic MSE regression. **(c)** In distractor-dominated scenes, reusing the frozen $d_\theta^2$ inside local gradient MPC (QM-Cost) removes unpredictable distractor gradients with zero retraining.*

Our diagnostic experiments point to a simpler view. Measuring physical nearest-neighbor localization inside official frozen single-level LeWorldModel (LeWM) checkpoints reveals that these encoders already localize a 3D quadruped in a maze to 13.6 cm (versus 9.32 m for random pairs), a 3D tabletop cube to 7.3 mm (33× sharper than random), and a 2D agent amid a teleporting distractor to 3.0 px. The single-level visual representation is already sharp. Flat planning fails primarily because Euclidean distance is the wrong global compass and direct multi-step shooting is the wrong planning structure.

We introduce Zoom-JEPA (Figure 1), a post-hoc, graph-free recursive planning layer that wraps any frozen single-level JEPA world model using only cached offline embeddings. Zoom-JEPA pairs an exact-triangle-inequality asymmetric quasimetric network $d_\theta$ (a directional travel-time compass) with a multimodal Conditional Flow Matching generator $p_\psi$ (a detour proposer) inside a self-calibrated lazy bisection stack. Where visual distractors pollute Euclidean local costs, the same frozen $d_\theta$ serves directly as a differentiable local MPC cost (QM-Cost) with zero retraining.

Our core contributions are threefold. First, we show across five 2026 JEPA benchmarks (including all three 3-to-4-level simulated H-JEPA suites) that graph-free Zoom-JEPA lifts frozen single-level LeWM by +50.0 to +69.3 pp and outperforms reproduced multi-level H-JEPA on Visual AntMaze, OGBench-Cube, and FourRoom Distractors without retraining pixels. Second, we characterize exactly when generative flow subgoals beat discrete replay graphs (+46.7 pp over 402k-node ShortHops on combinatorial 3D Cube, +9.3 pp on Push-T, +6.0 pp on TwoRoom) and when they tie (static Visual AntMaze and FourRoom Distractors, with $O(1)$ graph memory). Third, we isolate a mechanistic QM-Cost regime law (+59.3 pp under distractors vs. −23.3 pp on clean millimeter-precision manipulation) and document two broadly relevant evaluation pitfalls: geodesic scale compression and gradient-solver veto exploitation.

---

## 2. Why Flat Planning Breaks

A visual JEPA world model pairs an encoder $E_\phi$ mapping an observation $o_t$ (RGB pixels, optionally concatenated with proprioception) to a latent vector $z_t \in \mathbb{R}^D$ with an action-conditioned predictor $P_\phi$ forecasting future latents $k$ steps ahead. Following `stable-worldmodel` and LeWM (Maes et al., 2026a,b), each planning step operates on a temporal action block of $B = 5$ consecutive environment steps.

To reach a goal image $o_{\mathrm{goal}}$ encoded as $z_{\mathrm{goal}} = E_\phi(o_{\mathrm{goal}})$, flat MPC optimizes an $H$-block action sequence $a_{0:H-1}$ to minimize terminal squared Euclidean distance between predicted latents $\hat{z}_k$ and $z_{\mathrm{goal}}$:

$$\min_{a_{0:H-1}} \; \sum_{k = H - W + 1}^{H} \left\| \hat{z}_k(z_t, a_{0:k-1}) - z_{\mathrm{goal}} \right\|_2^2, \tag{1}$$

where $W \ge 1$ is a short terminal cost window (`cost_last_n`, typically $W=1$ for Cross-Entropy Method search (CEM; Rubinstein, 1999) and $W=2$ for gradient shooting). The planner executes the first $\mathrm{RH}$ action blocks (the receding horizon), re-observes $o_{t + \mathrm{RH} \cdot B}$, and replans.

As Oved & Wolf (2026) show, extending $H$ directly fails for two geometric reasons. First, latent Euclidean distances saturate: defining $d_1 = \operatorname{median}(\|z_{t+1} - z_t\|_2)$ as the typical single-block jump and $d_{\mathrm{rand}} = \operatorname{median}(\|z_i - z_j\|_2)$ as the median random-pair distance, a high ratio $\mathrm{sat} = d_1 / d_{\mathrm{rand}}$ (e.g., 0.88 on TwoRoom or 0.48 on AntMaze) makes states 5 blocks away look nearly as distant as states 50 blocks away. Second, unrolling $P_\phi$ over $H = 15$ to 23 blocks amplifies one-step prediction drift exponentially, allowing optimizers to exploit off-manifold hallucinations that score low latent error while failing in physics.

| Benchmark (Frozen LeWM) | $D$ | $d_1$ | $d_{\mathrm{rand}}$ | $\mathrm{sat} = d_1/d_{\mathrm{rand}}$ | Physical $k$-NN (vs. Rand.) | Val Spearman (L2 → $d_\theta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Push-T (`PushT-v1`) | 192 | 4.99 | 19.78 | 0.252 | n/a (224×224 RGB) | $0.541 \to \mathbf{0.907}$ |
| TwoRoom (`TwoRoom-v1`) | 192 | 17.17 | 19.54 | **0.879** | n/a (224×224 RGB) | $0.414 \to \mathbf{0.955}$ |
| Visual AntMaze | 384 | 12.89 | 27.00 | 0.478 | **13.6 cm** (vs. 9.32 m; 68×) | $0.568 \to \mathbf{0.651}$ |
| OGBench-Cube | 192 | 4.53 | 19.91 | 0.227 | **7.3 mm** (vs. 242 mm; 33×) | $0.608 \to 0.571$ (block-quant.) |
| FourRoom Distractors | 192 | 8.90 | 19.62 | 0.453 | **3.0 px** (vs. 98.9 px; dist. 64.7 px) | $0.246 \to \mathbf{0.320}$ |

*Table 1: Offline latent geometry diagnostics across all five official frozen single-level LeWM checkpoints (3-seed means for AntMaze, Cube, and FourRoom). Euclidean $d_1$, $d_{\mathrm{rand}}$, and $\mathrm{sat}$ are computed on `z_train` for Push-T and TwoRoom and on held-out `z_val` (strictly disjoint from all 50 official evaluation tasks) for AntMaze, Cube, and FourRoom. Val Spearman measures rank correlation between latent distance and true remaining action blocks on held-out episodes; on OGBench-Cube, 41-block multi-cycle validation trajectories cause block-quantized $d_\theta$ to saturate near its random-pair mean ($\bar{d}_{\theta,\mathrm{rand}} = 5.74$). On FourRoom, raw L2 partially reflects the teleporting distractor (64.7 px neighbor error), motivating distractor-invariant local costs.*

Before designing a new planner, we test whether frozen single-level encoders actually lack physical precision. Table 1 evaluates physical nearest-neighbor localization and temporal rank correlation across all five official frozen LeWM checkpoints using offline splits disjoint from all evaluation tasks. Frozen single-level LeWM encodes millimeter-scale cube poses (7.3 mm), decimeter-scale maze coordinates (13.6 cm, sharper than the 22.6 cm top level of 3-level H-JEPA-3), and pixel-accurate room positions (3.0 px). What flat planning lacks is not visual acuity, but a global travel-time metric and a coarse-to-fine short-hop decomposition.

---

## 3. Zoom-JEPA

Zoom-JEPA keeps the pretrained single-level JEPA encoder $E_\phi$ and dynamics predictor $P_\phi$ completely frozen. Using only cached latent embeddings $\{z_t\}$ extracted in one pass from the exact same offline trajectories used to train the world model, Zoom-JEPA trains two compact neural modules in latent space (zero pixel decoding, zero test-time graph) and embeds them in a lazy recursive bisection stack.

### 3.1 Asymmetric Quasimetric Compass

**Intuition.** Straight-line Euclidean distance between two embeddings cuts through walls, treats irreversible actions (such as pushing a T-block or grasping an object) as symmetric, and fluctuates with fast background distractors. A planner instead needs a travel-time ruler $d_\theta(z_a, z_b)$ estimating the shortest number of action blocks needed to move from $z_a$ to $z_b$. This ruler should permit asymmetry ($d_\theta(z_a, z_b) \neq d_\theta(z_b, z_a)$) and must obey the triangle inequality everywhere: the shortest trip from $A$ to $C$ can never exceed stopping at $B$ along the way.

**Architecture with exact triangle inequality.** Inspired by Interval Quasimetric Embeddings (IQE; Wang & Isola, 2022) and Quasimetric Reinforcement Learning (QRL; Wang et al., 2023), we project standardized frozen latents $\tilde{z} = (z - \mu) / \sigma$ through a 3-block Pre-LayerNorm residual MLP (hidden width 512) into $K_q = 64$ groups of size $G_q = 8$, yielding $u = f_\theta(z) \in \mathbb{R}^{K_q \times G_q}$. Each group measures a directional bottleneck by blending its maximum positive gap with its mean, and summing across groups accumulates travel time. Given $u = f_\theta(z_a)$ and $v = f_\theta(z_b)$, we apply a small subadditive reverse leak $\epsilon_{\mathrm{rev}} = 0.05$:

$$\Delta_{k,j}(u, v) = \operatorname{ReLU}(u_{k,j} - v_{k,j}) + \epsilon_{\mathrm{rev}} \operatorname{ReLU}(v_{k,j} - u_{k,j}), \tag{2}$$

$$d_\theta(z_a, z_b) = \alpha \sum_{k=1}^{K_q} w_k \left( \frac{1}{2} \max_{j=1,\dots,G_q} \Delta_{k,j}(u, v) + \frac{1}{2G_q} \sum_{j=1}^{G_q} \Delta_{k,j}(u, v) \right), \tag{3}$$

where $w_k = \operatorname{softplus}(\tilde{w}_k) / K_q > 0$ and $\alpha = \operatorname{softplus}(\tilde{\alpha}) + 10^{-3} > 0$ are positive learned scales.

Because $\phi_\epsilon(x) = \operatorname{ReLU}(x) + \epsilon \operatorname{ReLU}(-x)$ is subadditive ($\phi_\epsilon(x+y) \le \phi_\epsilon(x) + \phi_\epsilon(y)$) for any $\epsilon \ge 0$, and both $\max_j$ and positive weighted averages preserve subadditivity, $d_\theta$ satisfies four properties by construction for all $z_a, z_b, z_c \in \mathbb{R}^D$: identity $d_\theta(z, z) = 0$, nonnegativity $d_\theta(z_a, z_b) \ge 0$, asymmetry up to a 20:1 directional ratio at $\epsilon_{\mathrm{rev}} = 0.05$, and the exact triangle inequality $d_\theta(z_a, z_c) \le d_\theta(z_a, z_b) + d_\theta(z_b, z_c)$. Introducing $\epsilon_{\mathrm{rev}} = 0.05$ eliminates the zero-gradient dead zone of pure $\operatorname{ReLU}(u - v)$ when $u_{k,j} < v_{k,j}$, keeping gradients active during both offline training and gradient-based local control without relaxing the triangle inequality.

**Offline latent training objective.** Following QRL and asymmetric expectile regression (Kostrikov et al., 2022; Wang et al., 2023), we train $d_\theta$ strictly on cached trajectory embeddings with push-apart weight $\beta_{\mathrm{push}} = 0.25$:

$$\mathcal{L}_{\mathrm{QM}}(\theta) = 2.0\,\mathcal{L}_{\mathrm{1\text{-}step}} + 1.0\,\mathcal{L}_{\mathrm{multi}} + \beta_{\mathrm{push}}\,\mathcal{L}_{\mathrm{push}}. \tag{4}$$

Here $\mathcal{L}_{\mathrm{1\text{-}step}}$ anchors consecutive transitions $(z_t, z_{t+1})$ near 1 block via $4\operatorname{ReLU}(d_\theta - 1)^2 + 0.25\operatorname{SmoothL1}(d_\theta, 1)$. The multi-step upper-bound term $\mathcal{L}_{\mathrm{multi}}$ samples within-episode spans $\Delta \in [1, \Delta_{\max}-1]$ and applies an asymmetric 0.80/0.20 expectile weight to $\operatorname{SmoothL1}(d_\theta(z_t, z_{t+\Delta}), \Delta)$, penalizing overestimates 4× harder than underestimates so the network learns shortcuts when shorter routes exist. Finally, $\mathcal{L}_{\mathrm{push}}$ pushes random cross-episode pairs and time-reversed pairs $(z_{t+\Delta}, z_t)$ toward a soft ceiling $d_{\mathrm{cap}}$ via $\operatorname{softplus}(d_{\mathrm{cap}} - d_\theta)$ (exact pair ratios in Appendix A). Because $\mathcal{L}_{\mathrm{1\text{-}step}}$ clamps realizable transitions to at most 1 and the architecture enforces the triangle inequality globally, pushing non-adjacent pairs apart forces $d_\theta$ to compose shortest-path geodesics across overlapping episodes without building any graph.

### 3.2 Multimodal Midpoint Flow

**Intuition.** Consider crossing a room with a central obstacle where going left and going right both take 6 steps. A deterministic Mean-Squared Error (MSE) predictor minimizes squared loss by outputting the average of both routes, placing the predicted subgoal inside the obstacle. A generative midpoint model avoids mode averaging by modeling the full conditional distribution of valid midpoints, so each sample commits cleanly to one physical detour.

**Conditional Flow Matching in latent space.** We parameterize $p_\psi(z_{\mathrm{mid}} \mid z_a, z_b, \hat{d})$ as a 4-block Adaptive LayerNorm (AdaLN; Peebles & Xie, 2023) residual MLP (hidden width 512, residual gate biases initialized to 0.5) trained with straight-line optimal-transport Conditional Flow Matching (CFM; Lipman et al., 2023). Given standardized within-episode triplets $(\tilde{z}_a, \tilde{z}_{\mathrm{mid}}, \tilde{z}_b)$ with span $\Delta \in [2, \Delta_{\max}]$ and $z_{\mathrm{mid}} = z_{t + \lfloor \Delta/2 \rfloor}$, we condition on $c = [\tilde{z}_a,\, \tilde{z}_b,\, \tilde{z}_b - \tilde{z}_a,\, \log(1 + \hat{d})]$ and a sinusoidal embedding of flow time $\tau$. Following Esser et al. (2024), we sample $\tau = \operatorname{sigmoid}(\xi)$ with $\xi \sim \mathcal{N}(0, 1)$, form $x_\tau = (1-\tau)\varepsilon + \tau \tilde{z}_{\mathrm{mid}}$ for $\varepsilon \sim \mathcal{N}(0, I)$, and regress the constant velocity field:

$$\mathcal{L}_{\mathrm{Flow}}(\psi) = \mathbb{E}_{\tau, \varepsilon, (z_a, z_{\mathrm{mid}}, z_b)} \left[ \left\| v_\psi(x_\tau, \tau, c) - (\tilde{z}_{\mathrm{mid}} - \varepsilon) \right\|_2^2 \right]. \tag{5}$$

During the first 90% of training steps, we inject 3% Gaussian noise into $z_b$ on 25% of samples per batch and ±15% uniform jitter into $\hat{d}$ on all samples so recursive calls on generated subgoals remain stable.

**Parallel sampling, scoring, and footprint.** To bisect a segment $(z_a, z_b)$ at test time, we integrate the ODE from $K = 8$ parallel Gaussian seeds using 7 second-order Heun steps plus 1 final first-order Euler step (15 velocity evaluations) to obtain $\{z^{(1)}, \dots, z^{(K)}\}$. We score all $K$ candidates in one batched pass of $d_\theta$ and choose the shortest balanced split:

$$z_{\mathrm{mid}}^* = \arg\min_{z \in \{z^{(1)},\dots,z^{(K)}\}} \Big[ d_\theta(z_a, z) + d_\theta(z, z_b) + \lambda_{\mathrm{bal}} \big| d_\theta(z_a, z) - d_\theta(z, z_b) \big| + \lambda_{\mathrm{shrink}} \operatorname{ReLU}\!\big(\max(d_\theta(z_a, z),\, d_\theta(z, z_b)) - 0.85\,\max(\hat{d}, 1.0)\big) \Big], \tag{6}$$

with fixed $\lambda_{\mathrm{bal}} = 0.35$ and $\lambda_{\mathrm{shrink}} = 1.0$. In eager PyTorch (without `torch.compile`) on an RTX 5090, sampling $K=8$ candidates takes 14.16 ms ($D=192$) and 14.03 ms ($D=384$) median, and full midpoint selection takes 15.64 ms and 15.48 ms, which is negligible next to multi-second local MPC solves. Together, $d_\theta$ (3.52M parameters at $D=192$; 3.61M at $D=384$) and $p_\psi$ (8.63M at $D=192$; 9.13M at $D=384$) total 12.15M–12.74M parameters (48.6–51.0 MB in fp32) and train in 2.2–3.8 minutes on one A100-40GB GPU for pure neural v2.

### 3.3 Lazy Bisection Stack

**Intuition.** Re-sampling a full subgoal tree from scratch at every replan causes route oscillation whenever left and right detours tie in length. Zoom-JEPA instead maintains a persistent stack of waypoints $S = [z_{\mathrm{goal}}, z_{\mathrm{mid},1}, \dots, z_{\mathrm{top}}]$. At each replanning step (Algorithm 1), it pops reached or bypassed waypoints, discards a waypoint after two stalled replans, and recursively splits only the immediate leg $(z_{\mathrm{cur}}, z_{\mathrm{top}})$ until it fits within the local planner's short horizon (up to `max_depth` $\in \{4, 5, 6\}$: 4 on Cube, 5 on Push-T, TwoRoom, and FourRoom, and 6 on AntMaze).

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
*Algorithm 1: Lazy coarse-to-fine subgoal proposal in Zoom-JEPA. Lines 1–6 pop reached or bypassed waypoints; lines 7–8 discard stalled waypoints; lines 9–14 lazily bisect only the immediate leg $(z_{\mathrm{cur}}, S[-1])$; lines 15–19 invoke the frozen short-horizon local planner. Optional choke-point extra zoom (lines 18–19) is enabled on Push-T adaptive, OGBench-Cube $\mathrm{RH}=1$, and TwoRoom audit runs, and disabled on Visual AntMaze, FourRoom Distractors, and strict OGBench-Cube $\mathrm{RH}=2$.*

**Offline self-calibration.** Hardcoded split thresholds such as $h_{\max} = 5.5$ break silently when dense datasets compress the learned quasimetric scale (Section 7.1). We calibrate all planning thresholds strictly from offline statistics with zero access to evaluation tasks, using $\bar{d}_{\theta,\mathrm{rand}}$ (always computed on `z_train`) alongside offline Euclidean $d_1$, $d_{\mathrm{rand}}$, and $\mathrm{sat} = d_1 / d_{\mathrm{rand}}$ (from `z_train` on Push-T and TwoRoom, and cached held-out `z_val` disjoint from all 50 official evaluation tasks on AntMaze, Cube, and FourRoom):

$$h_{\max} = \min\!\big(h_{\max,0},\; 0.55\,\bar{d}_{\theta,\mathrm{rand}}\big), \qquad \tau_{\mathrm{pop}} = \min\!\big(\tau_{\mathrm{pop},0},\; 0.30\,\bar{d}_{\theta,\mathrm{rand}}\big), \qquad h_{\min} = \min\!\big(h_{\min,0},\; 0.30\,\bar{d}_{\theta,\mathrm{rand}}\big), \tag{7}$$

where $h_{\max,0} \approx 1.1\text{--}1.2\,H_{\mathrm{local}}$ (5.5 for $H=5$, 4.8 for $H=4$, and 2.4 for $H=2$). We pair this with a saturation-gated horizon floor $H_{\min} = H_{\mathrm{local}}$ when $\mathrm{sat} \ge 0.5$ and $H_{\min,0}$ otherwise (matching the exact saturation threshold of Oved & Wolf, 2026), and extra-zoom cost threshold $\tau_{\mathrm{zoom}} = \min(1.35\,d_1^2,\, 0.65\,d_{\mathrm{rand}}^2)$.

**Pure neural v2 versus offline-stitched v3.** By default (Zoom-JEPA v2), both $d_\theta$ and $p_\psi$ train strictly on within-episode pairs, so no graph is ever built during training or testing. On multi-corridor Visual AntMaze, we also evaluate an optional variant (Zoom-JEPA v3) that constructs a temporary $k$-NN graph offline only to sample 300k cross-episode shortest-path triplets (4.9 min neural training plus 1.4 min offline triplet synthesis, roughly 6.3 min total), adding $+1.0\,\mathcal{L}_{\mathrm{stitch}}$ on $d_\theta$ and mixing 50/50 stitched triplets into $p_\psi$, then discarding the graph before testing ($O(1)$ test-time memory). As Section 5.2 shows, pure graph-free v2 matches v3 in peak accuracy while v3 lowers seed variance and evaluation latency.

### 3.4 Quasimetric Local Cost

**Intuition.** When a scene contains a randomly teleporting visual distractor, $d_\theta$ learns to ignore it because random teleports carry zero information about travel-time step count. Once a subgoal $z_{\mathrm{tgt}}$ is passed to local gradient MPC, however, raw Euclidean error $\|\hat{z}_k - z_{\mathrm{tgt}}\|_2^2$ still backpropagates noisy gradients from distractor mismatches baked into the frozen encoder. Reusing the exact same frozen $d_\theta$ as a differentiable terminal cost replaces Eq. (1) with zero retraining and zero extra parameters:

$$J_{\mathrm{QM}}(a_{0:H-1}) = \sum_{k = H - W + 1}^{H} d_\theta\!\left(\hat{z}_k(z_t, a_{0:k-1}),\; z_{\mathrm{tgt}}\right)^2. \tag{8}$$

Because $\epsilon_{\mathrm{rev}} = 0.05$ keeps gradients non-vanishing everywhere, `GradientSolver` backpropagates cleanly through $d_\theta \circ P_\phi$ into actions. As Section 6.3 demonstrates, QM-Cost follows a sharp regime law separating distractor-dominated navigation from fine-grained spatial control.

---

## 4. Experimental Setup

**Five benchmarks and zero evaluation leakage.** We evaluate Zoom-JEPA across all five 2026 JEPA planning suites using official frozen checkpoints and exact same-data splits. On Push-T and TwoRoom (224×224 RGB, official `quentinll/lewm-pusht` and `lewm-tworooms` checkpoints with `CEMSolver`, $B=5$, $H=5$, 300 samples, 30 iterations), we enforce a deterministic disjoint split of 2,000 training episodes (50,174 blocks Push-T; 38,083 TwoRoom) and 100 paired held-out long test episodes (length $\ge 85$) evaluated at $h \in \{25, 50, 75\}$ steps. Whereas Oved & Wolf (2026) used roughly 4,000 Push-T training episodes, every arm in our tables shares the identical 2,000-episode split and 100 test episodes.

We further evaluate all three 3-to-4-level simulated benchmarks of Zhang et al. (2026a) under their pinned simulator stack, official 3-seed HuggingFace checkpoints (seeds 42, 43, 44), and bit-identical normalizers (Appendices A and D): Visual AntMaze (64×64 back-facing RGB plus 27-d proprioception without global coordinates, 350-step budget, 25,000 training episodes, 50 official 3-cell tasks), OGBench-Cube (pure-vision 224×224 RGB, 30-step budget, `batch_size=1`, 9,800 expert training episodes via `split_cube.py`, 50 official pickup tasks), and FourRoom Distractors (224×224 RGB, random closed doors at $p=0.5$, single distractor dot `d1` teleporting every $\tau=35$ steps on average, 210-step budget, 3,750 training episodes, 50 official 2-room-crossing tasks). Zhang et al. (2026a) also evaluate 2-level H-JEPA-2 on gradient-planner Push-T and real-robot DROID, which lie outside our frozen-LeWM suite.

**Three-way ShortHops veto parity.** Algorithm 1 of Oved & Wolf (2026) applies a saturation-gated post-solver direct-goal veto for CEM ($W=1$): when $\mathrm{sat} < 0.5$ and graph distance exceeds $h + m$ ($m=2$), the planner solves directly toward $z_{\mathrm{goal}}$ and accepts the direct plan if predicted terminal cost $c \le d_1^2$. For H-JEPA's `GradientSolver` summing squared terminal error over $W = 2$ steps, our principled adaptation checks predicted terminal cost $\le W \cdot d_1^2$ computed directly from `res_direct["predictions"]["predicted_embed_0"]` (since upstream `GradientSolver.solve()` omits `"costs"`, whereas `CEMSolver` on Push-T natively returns `"costs"`). Because True Exact Veto helps ShortHops on Push-T and FourRoom but degrades it under unconstrained gradient shooting on AntMaze and Cube (Section 7.2), we report both True Exact-Veto and No-Veto ShortHops in our main tables and always compare Zoom-JEPA against ShortHops's stronger valid variant on each benchmark. Our earlier Euclidean-proxy implementation is quarantined to Section 7.2.

**Replan-frequency parity and strict statistical policy.** Whenever an adaptive variant replans more frequently ($\mathrm{RH}=1$ on Cube or adaptive $H_{\mathrm{eff}}$ on Push-T), we evaluate matched baselines at both cadences ($\mathrm{RH}=2$ vs. $\mathrm{RH}=2$, $\mathrm{RH}=1$ vs. $\mathrm{RH}=1$, $\mathrm{RH}=5$ vs. $\mathrm{RH}=5$, and $\mathrm{RH}=3$ vs. $\mathrm{RH}=3$). Because seeds 42–44 evaluate the same 50 fixed tasks, pooling $3 \times 50 = 150$ trials as independent Bernoulli draws underestimates variance. We strictly exclude pseudo-i.i.d. $n=150$ binomial tests against published means and report only: (i) task-clustered ($n=50$) paired $t$-tests, Wilcoxon signed-rank tests, and exact sign tests (episode-clustered $n=100$ on Push-T and TwoRoom); (ii) 3-seed paired $t$-tests ($df=2$) against local reproductions; and (iii) exact unrounded 3-seed Welch $t$-tests against published 3-seed means (Zhang et al., 2026a, Fig. 6).

**Verbatim baseline audits and total compute.** Running the untouched upstream `planning_eval.py` of Zhang et al. (2026a) (`chunk_size=1`, `batch_size=1`) on Seed 42 yields 60.0% in 6,807 s on Visual AntMaze H-JEPA-3 (vs. our batched 56.0% in 1,326 s) and 48.0% in 282 s on OGBench-Cube H-JEPA-4 (vs. our `chunk_size=10` 56.0% in 283 s), confirming zero baseline handicapping. Every benchmark reports 3-seed $\text{mean} \pm \text{SE}$ under unified $\epsilon_{\mathrm{rev}} = 0.05$ and offline random-pair calibration. Total Modal A100-40GB cloud spend across the entire study, including verbatim audits, the 48-run hardening sprint, and 9 true exact-veto runs, is \$61.20 (Appendix D).

---

## 5. Five-Benchmark Evaluation

Figure 2 and Table 2 summarize our complete hardened evaluation across all five benchmarks. Keeping single-level LeWM completely frozen, graph-free Zoom-JEPA lifts flat planning by +50.0 to +69.3 pp on every domain while running faster than Flat LeWM everywhere.

![Five-benchmark evaluation across Push-T, TwoRoom, Visual AntMaze, OGBench-Cube, and FourRoom Distractors](figures/fig2_five_benchmark_sweep.png)
*Figure 2: Five-benchmark evaluation across Push-T ($h=75$, 2k train eps), TwoRoom ($h=75$, 2k train eps), Visual AntMaze (350-step budget), OGBench-Cube (strict $\mathrm{RH}=2$ parity and adaptive $\mathrm{RH}=1$), and FourRoom Distractors (single teleporting distractor `d1`). Bars show 3-seed mean success rates with 3-seed SE error bars (Push-T and TwoRoom baselines are paired $n=100$ single-seed runs); diamonds mark published 3-seed means of Zhang et al. (2026a). Each ShortHops bar plots the stronger valid arm on that benchmark (True Exact Veto on Push-T 58.0% and FourRoom 98.7%; No-Veto on AntMaze 87.3% and Cube 26.7%; veto OFF on TwoRoom 76.0%); both variants are tabulated in Tables 2 and 6.*

| Benchmark | Flat LeWM (1-Lvl) | ShortHops (True Veto / No-Veto) | H-JEPA / HWM (Repro / Pub.) | Zoom-JEPA v2 (0-Graph, 1-Lvl) | Statistical Tests (`T50`: $n=50$; `S3`: 3-seed) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Push-T** ($h=75$, $n=100$, 2k eps) | 16.0% (5.39 sol) | **58.0%** True Veto (6.95 sol, 50k)<br>*48.0% No-Veto* | n/a | **67.3 ± 1.9%** (7.10 sol)<br>*Strict RH5 (s42):* 61.0% (4.74 sol) | vs. Flat: +51.3 pp ($p=2.53{\times}10^{-16}$)<br>vs. Best ShortHops (True Veto): +9.3 pp ($t=1.76$, $p=0.0813$) |
| **TwoRoom** ($h=75$, $n=100$, 2k eps) | 30.0% (4.98 sol) | **76.0%** (veto OFF, 4.32 sol, 38k) | n/a | **82.0 ± 1.7%** (4.44 sol, RH5) | vs. Flat: +52.0 pp ($p=3.90{\times}10^{-19}$)<br>vs. ShortHops: +6.0 pp ($p=0.174$) |
| **Visual AntMaze** (3-seed, 350 st, RH2) | 16.7 ± 1.8% (2,612 s) | 79.3 ± 3.7% True Veto (1,408 s)<br>**87.3 ± 3.5%** No-Veto (500k; s42 1-pass 883 s) | H-JEPA-3: 67.3 ± 5.7% (1,230 s)<br>*Pub:* 73.3 ± 3.5% | **86.0 ± 4.2%** (v2, 1,302 s, 202 st)<br>**84.7 ± 1.8%** (v3, 1,051 s, 229 st) | vs. H-JEPA-3 repro: +18.7 pp (`T50` $p=0.00114$, `S3` $p=0.00881$)<br>vs. Pub: Welch $p=0.0818$ (v2), $0.0637$ (v3)<br>vs. ShortHops: +6.7 pp True Veto ($p=0.115$); tie No-Veto ($p=0.719$) |
| **OGBench-Cube** (3-seed, 30 st, bs=1) | 23.3 ± 2.4% (RH2, 301 s)<br>26.7 ± 1.8% (RH1, 455 s) | 5.3 ± 2.7% True Veto (385 s, 91% veto)<br>**26.7 ± 3.5%** No-Veto (402k) | H-JEPA-4: 54.0 ± 7.6% (RH2, 263 s)<br>31.3 ± 2.7% (RH1, 454 s)<br>*Pub:* 62.7 ± 2.4% | **73.3 ± 2.7%** (RH2, 210 s)<br>**80.0 ± 3.1%** (RH1, 228 s, 10.5 st) | RH2 vs. Best ShortHops (No-Veto): +46.7 pp (`T50` $p=2.42{\times}10^{-12}$, `S3` $p=0.000815$); vs. True Veto: +68.0 pp ($p=1.56{\times}10^{-21}$)<br>RH2 vs. H-JEPA-4: +19.3 pp repro ($p=0.00186$); +10.6 pp pub (Welch $p=0.0420$)<br>RH1 vs. H-JEPA-4 (RH1): +48.7 pp (`T50` $p=2.14{\times}10^{-13}$, `S3` $p=0.000188$) |
| **FourRoom Distractors** (3-seed, 210 st, RH2) | 38.7 ± 7.7% (L2, 1,226 s)<br>98.0 ± 1.2% (QM, 780 s) | **98.7 ± 1.3%** True Veto (400 s, 304k)<br>*96.0 ± 2.0% No-Veto* | H-JEPA-3: 95.3 ± 2.7% / *Pub 96.0%*<br>HWM-3: 97.3 ± 1.8% / *Pub 99.3%* | **98.7 ± 0.7%** (L2, 374 s)<br>**100.0 ± 0.0%** (QM, 471 s, 127 st) | vs. H-JEPA-3 repro: +4.7 pp (`T50` $p=0.00683$, sign $p=0.0156$, −46.4 st)<br>vs. Best ShortHops (True Veto): ceiling tie (+1.3 pp, `T50` $p=0.159$, 2W/0L)<br>vs. Pub HWM-3: ceiling tie (Welch $p=0.423$, −40.3 st) |

*Table 2: Master hardened 5-benchmark scoreboard ($\mathrm{RH}$ = receding horizon in 5-step action blocks; sol = CEM solves per episode; st = 3-seed mean steps to success; W/L = paired trial wins and losses). Both True Exact-Veto and No-Veto ShortHops arms are listed, with the stronger arm bolded; the full 3-way veto audit appears in Table 6. Wall-clock times are 3-seed means over all 50 evaluation tasks on one A100-40GB GPU (exact `gd_batch_size` settings in Appendix A; per-seed splits in Appendix C).*

### 5.1 Combinatorial 3D Manipulation

OGBench-Cube exposes the structural divide between discrete replay graphs and generative subgoal synthesis. Because initial gripper pose, cube position, and target placement vary continuously in 3D, a 401,800-node, 3.21M-edge ShortHops graph rarely contains a recorded training frame along an unseen $(\text{arm}, \text{cube}_{\mathrm{start}}, \text{cube}_{\mathrm{goal}})$ trajectory. Consequently, ShortHops's stronger No-Veto arm lifts Flat LeWM by only +3.3 pp (23.3% to 26.7 ± 3.5%). Enabling True Exact Post-Solver Veto drops Cube ShortHops further to 5.3 ± 2.7% (8/150) because unconstrained `AdamW` gradient shooting exploits predictor blind spots, producing median predicted costs 3× below threshold (13.48 vs. 40.82) and firing false direct vetoes on 91.3% of opportunities (Section 7.2).

Zoom-JEPA's conditional flow instead synthesizes physically coherent grasp-and-lift midpoints conditioned directly on the current and goal images. Under strict 3-replan parity ($H=2$, $\mathrm{RH}=2$, one-quarter the unroll compute of Flat LeWM), graph-free Zoom-JEPA v2 achieves 73.3 ± 2.7% (110/150) in 210.3 s, faster than both Flat LeWM (301.0 s) and 4-level H-JEPA-4 (263.4 s).

At strict $\mathrm{RH}=2$ parity, Zoom-JEPA beats ShortHops's stronger No-Veto arm by +46.7 pp ($p = 2.42 \times 10^{-12}$, 3-seed $p = 0.000815$) and True Exact-Veto ShortHops by +68.0 pp ($p = 1.56 \times 10^{-21}$, 3-seed $p = 0.00458$). It beats reproduced H-JEPA-4 (54.0 ± 7.6%) by +19.3 pp ($p = 0.00186$, Wilcoxon $p = 0.00373$), beats verbatim `chunk_size=1` H-JEPA-4 (48.0% on Seed 42) by +28.0 pp (McNemar $p = 0.00661$), and exceeds the published 4-level H-JEPA-4 result (62.7 ± 2.4%) by +10.6 pp (exact unrounded 3-seed Welch $t = 2.96$, $p = 0.0420$). Adaptive $\mathrm{RH}=1$ replanning lifts Zoom-JEPA further to 80.0 ± 3.1% (120/150; +17.3 pp over published H-JEPA-4, Welch $p = 0.0127$) while cutting steps by 32% (15.4 to 10.5 steps; Section 6.2).

### 5.2 Long-Horizon 3D Locomotion

On Visual AntMaze, an 8-degree-of-freedom (8-DOF) quadruped navigates 3 maze grid cells within 350 steps using 64×64 back-facing RGB plus proprioception, trained on 12,500 exploration episodes and 12,500 `stitch` episodes (400 steps each; Zhang et al., 2026a, App. B). Flat LeWM drops to 16.7 ± 1.8% (2,612 s), whereas 3-level H-JEPA-3 achieves 67.3 ± 5.7% in our 3-seed reproduction (60.0% in 6,807 s under untouched verbatim `bs=1` on Seed 42; 73.3 ± 3.5% published).

Operating strictly on frozen single-level `ant_lewm`, pure graph-free Zoom-JEPA v2 reaches 86.0 ± 4.2% (129/150, 201.9 steps), outperforming Flat LeWM by +69.3 pp ($p = 8.18 \times 10^{-19}$, 3-seed $p = 0.00148$) and reproduced H-JEPA-3 by +18.7 pp (95% CI $[7.8, 29.5]$, task-clustered $p = 0.00114$, Wilcoxon $p = 0.000462$, 3-seed $p = 0.00881$; vs. published 73.3%, exact Welch $p = 0.0818$ at $df = 3.89$). Against untouched verbatim `bs=1` H-JEPA-3 (6,807 s), Zoom-JEPA runs 5.2× (v2) to 6.5× (v3) faster.

Three additional AntMaze findings clarify the design space. First, under True Exact Post-Solver Veto (firing on 37.5% of opportunities), 500k-node ShortHops (499,932 nodes, 4.00M $k$-NN edges) drops by −8.0 pp ($p = 0.0443$) to 79.3 ± 3.7% (1,408 s), which both Zoom-JEPA v2 (86.0%, +6.7 pp, $p = 0.115$) and v3 (84.7%, 1,051 s, 1.34× faster) surpass. Against ShortHops's stronger No-Veto arm (87.3 ± 3.5%, 131/150), however, zero-graph Zoom-JEPA v2 ($p = 0.719$) and v3 ($p = 0.485$) statistically tie, and true single-pass No-Veto ShortHops finishes Seed 42 in 883.0 s (faster than Zoom-JEPA's 1,051–1,302 s; the 1,500 s time in Table C1 reflects the double-pass dead-code run). On a static maze with dense offline coverage, graph search is near-optimal and fast; Zoom-JEPA's gains are $O(1)$ graph memory and shorter executions (201.9 vs. 231.2 steps).

Second, our hypothesis that offline-stitched cross-episode triplets (v3) would raise peak accuracy over within-episode training (v2) is falsified: pure neural v2 (86.0 ± 4.2%, peaking at 92.0% on Seed 44) matches v3 (84.7 ± 1.8%, $p = 0.743$) because $d_\theta$'s triangle inequality composes corridors zero-shot. Offline stitching instead acts as a variance stabilizer and speed improvement, halving seed SE (4.2% to 1.8%, with 103 wins to 1 loss against Flat) and cutting evaluation time by 19.3%. Third, running Zoom-JEPA v3 inside H-JEPA-3's coarser Level-3 space (22.6 cm $k$-NN) drops Seed-42 success from 88.0% to 32.0% (28 wins, 0 losses for Level 1), confirming that sharp single-level latents pair much better with local motor control.

### 5.3 Dynamic Distractor Navigation

FourRoom Distractors combines randomly closed doors ($p=0.5$) with a single brightly colored distractor dot (`d1`) teleporting every $\tau=35$ steps on average. Flat LeWM achieves only 38.7 ± 7.7% (1,226 s). Within the H-JEPA suite, 3-level H-JEPA-3 (95.3 ± 2.7% repro; 96.0% pub; Zhang et al., 2026a) trains abstract upper-level encoders, whereas prior 3-level HWM-3 (97.3 ± 1.8% repro; 99.3% pub; Zhang et al., 2026b) keeps identity upper encoders over a shared level-1 latent space to decompose temporal horizons without separate visual abstraction.

On frozen single-level `fourroom_lewm`, standard Zoom-JEPA v2 with Euclidean local cost already achieves 98.7 ± 0.7% (148/150) in 373.7 s, running 3.28× faster than Flat, 1.53× faster than H-JEPA-3, and matching True Exact-Veto 304k-node ShortHops (98.7 ± 1.3%, 399.6 s, $p=1.0$) with zero replay graph. Enabling zero-retraining QM-Cost eliminates the remaining two misses to reach 100.0 ± 0.0% (150/150) across all three seeds in 470.6 s and 126.8 mean steps: +61.3 pp over Flat L2 ($p = 6.51 \times 10^{-17}$, 3-seed $p = 0.0154$), +4.7 pp over reproduced H-JEPA-3 ($p = 0.00683$, exact sign $p = 0.0156$, 46.4 fewer steps), +2.7 pp over reproduced HWM-3 ($p = 0.0443$, 40.3 fewer steps), and tied at the ceiling with True Exact-Veto ShortHops (98.7%, $p = 0.159$; +4.0 pp over No-Veto 96.0%, $p = 0.0324$) and published HWM-3 (99.3%, Welch $p = 0.423$).

### 5.4 Multi-Horizon 2D Control

Table 3 reports all three horizons ($h = 25, 50, 75$ steps) and replan-frequency controls on Push-T and TwoRoom. Two behavioral patterns stand out. First, simply replanning more often does not rescue baselines on Push-T: truncating 5-block CEM plans to $\mathrm{RH}=3$ under terminal-only `LeWM.criterion`, fixed $H=5$, and `init_action=None` causes a receding-horizon Zeno effect that breaks pushing momentum, dropping Flat to 10.0% and ShortHops to 21.0%. Zoom-JEPA's adaptive horizon succeeds because it shrinks $H_{\mathrm{eff}}$ to match its short subgoal distance (mean $H_{\mathrm{eff}} = 3.18$ blocks). Even locked to strict $\mathrm{RH}=5$ (4.74 solves/ep, 32% fewer solves than True Exact-Veto ShortHops's 6.95), graph-free Zoom-JEPA still reaches 61.0% (+45.0 pp vs. Flat, $p = 5.68 \times 10^{-10}$; +3.0 pp over ShortHops).

Second, on saturated TwoRoom ($\mathrm{sat}=0.879$), saturation-aware calibration locks $H_{\min}=5$ automatically, achieving 82.0 ± 1.7% (+52.0 pp vs. Flat, $p = 3.90 \times 10^{-19}$; +6.0 pp vs. ShortHops, $p = 0.174$). Figure 6 displays real simulator rollouts across four benchmarks.

| Environment | Planner | $h=25$ | $h=50$ | **$h=75$** | $h=75$ Solves/Ep | $h=75$ Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Push-T | Flat LeWM CEM ($\mathrm{RH}=5$) | 79.0% | 41.0% | 16.0% | 5.39 | 258.1 |
| Push-T | Flat LeWM CEM ($\mathrm{RH}=3$ check) | 10.0% | 16.0% | 10.0% | 9.55 | 409.5 |
| Push-T | ShortHops (True Exact Veto, $\mathrm{RH}=5$, 50k) | 83.0% | 66.0% | 58.0% | 6.95 | 309.4 |
| Push-T | ShortHops (True Exact Veto, $\mathrm{RH}=3$ check) | 16.0% | 23.0% | 21.0% | 13.44 | 562.8 |
| Push-T | **Zoom-JEPA v2 (Unified 3-seed, Adaptive)** | **85.0 ± 1.7%** | **74.7 ± 1.8%** | **67.3 ± 1.9%** | 7.10 | 251.6 |
| Push-T | Zoom-JEPA v2 (Strict $\mathrm{RH}=5$, s42) | 74.0% | 68.0% | 61.0% | **4.74** | **237.5** |
| TwoRoom | Flat LeWM CEM ($\mathrm{RH}=5$) | 82.0% | 46.0% | 30.0% | 4.98 | 236.1 |
| TwoRoom | ShortHops (Veto OFF at $\mathrm{sat}=0.88$, 38k) | 85.0% | 83.0% | 76.0% | 4.32 | 206.4 |
| TwoRoom | **Zoom-JEPA v2 (Unified 3-seed, $\mathrm{RH}=5$)** | **90.3 ± 0.9%** | **82.7 ± 1.2%** | **82.0 ± 1.7%** | 4.44 | 232.3 |

*Table 3: Full 3-horizon evaluation and replan-frequency parity on Push-T and TwoRoom (2,000 training episodes, 100 disjoint held-out test episodes). On Push-T, `CEMSolver` natively returns elite `"costs"`, so True Exact-Veto ShortHops executes genuinely (6.95 CEM solves/ep at $h=75$), matching unified Zoom-JEPA v2 (7.10 solves/ep) while trailing by 9.3 pp at higher wall-clock time.*

![Real rendered simulator rollout comparisons across four benchmarks](figures/fig6_qualitative_rollouts.png)
*Figure 6: Real rendered simulator rollout comparisons across four benchmarks: 2D Push-T (Ep. #1410, Zoom-JEPA v2 solving in 31 steps vs. Flat failing at 150 steps), 3D Visual AntMaze (Task #15, top-down maze map plus back-facing 64×64 RGB, Zoom-JEPA v3 solving in 291 steps vs. Flat stalling at 350 steps), 3D OGBench-Cube (Task #04, Zoom-JEPA v2 solving in 13 steps vs. Flat missing the block), and FourRoom Distractors (Task #16, Zoom-JEPA v2 QM-Cost solving in 98 steps vs. Flat chasing the teleporting distractor). Flat LeWM stalls, misses contact, or tracks background noise, whereas zero-graph Zoom-JEPA steers cleanly to each target.*

---

## 6. Why Does Zoom-JEPA Work?

A headline benchmark score is only informative when we isolate which components cause the gain and where each component stops helping. We conduct three causal ablations across all benchmarks.

### 6.1 Flow Versus Deterministic Midpoints

To test whether generative flow matching is necessary rather than simpler deterministic MSE regression, Table 4 and Figure 3b compare `ConditionalMidpointFlow` ($K=8$) against `DeterministicMSEMidpoint` across all five benchmarks, sharing the identical frozen $d_\theta$, hidden width (512), and residual depth (4 blocks). On every non-ceiling benchmark, multimodal Flow outperforms deterministic MSE by +8.0 to +13.3 pp, reaching statistical significance on Push-T ($p=0.0357$), Visual AntMaze ($p=0.0279$), and OGBench-Cube ($p=0.00363$), where Flow also cuts seed SE by more than half (7.2% to 2.7%).

One capacity nuance deserves noting: `DeterministicMSEMidpoint` matches width and residual depth but omits AdaLN modulation and flow-time embeddings (4.60M vs. 8.63M parameters at $D=192$; 4.99M vs. 9.13M at $D=384$; Appendix A). Equalizing total parameter count via a wider MSE MLP remains a clean follow-up control.

| Benchmark | Deterministic MSE | Multimodal Flow ($K=8$) | Flow Gain | Paired Significance |
| :--- | :---: | :---: | :---: | :--- |
| Push-T ($h=75$, v1 s42, $n=100$) | 62.0% | **74.0%** | **+12.0 pp** | McNemar $p=0.0357$ (20W / 8L) |
| TwoRoom ($h=75$, `v2_audit` s42, $n=100$) | 75.0% | **83.0%** | **+8.0 pp** | McNemar $p=0.1686$ (17W / 9L) |
| Visual AntMaze (3-seed, $n=150$) | 75.3 ± 3.3% | **86.0 ± 4.2%** | **+10.7 pp** | Task-clustered $p=0.0279$ (30W / 14L) |
| OGBench-Cube ($\mathrm{RH}=2$, 3-seed, $n=150$) | 60.0 ± 7.2% | **73.3 ± 2.7%** | **+13.3 pp** | Task-clustered $p=0.00363$ (40W / 20L) |
| FourRoom Distractors (QM-Cost, 3-seed) | 99.3 ± 0.7% | **100.0 ± 0.0%** | +0.7 pp (ceiling) | Task-clustered $p=0.322$ (1W / 0L) |

*Table 4: Complete 5-benchmark Flow Matching versus Deterministic MSE midpoint ablation. Push-T and TwoRoom compare unconfounded paired Seed-42 runs ($n=100$; both Push-T v1 and TwoRoom `v2_audit` reload the v1 $\epsilon_{\mathrm{rev}}=0$ checkpoint, and TwoRoom pairs `ZoomJEPA_v2_Fresh` against `ZoomJEPA_v2_MSE` with `use_persistent_stack=False` on both arms, distinct from Table 2's unified $\epsilon_{\mathrm{rev}}=0.05$ runs). Multimodal Flow adds +8.0 to +13.3 pp on every non-ceiling task.*

### 6.2 Replan-Frequency Parity

To verify that Zoom-JEPA Adaptive ($\mathrm{RH}=1$, 80.0%) on OGBench-Cube is not merely an artifact of replanning twice as frequently (6 replans/ep vs. 3 at $\mathrm{RH}=2$), we evaluate both Flat LeWM and 4-level H-JEPA-4 at the exact same $\mathrm{RH}=1$ across all 3 seeds (Figure 3a). Flat LeWM moves slightly from 23.3 ± 2.4% to 26.7 ± 1.8% (+3.3 pp, 454.7 s). In contrast, 4-level H-JEPA-4 drops by −22.7 pp, falling from 54.0 ± 7.6% ($\mathrm{RH}=2$) down to 31.3 ± 2.7% (47/150, task-clustered $p = 4.74 \times 10^{-5}$, 454.1 s). Zoom-JEPA v2 Adaptive instead rises by +6.7 pp to 80.0 ± 3.1% (120/150, $p = 0.0488$), reducing mean steps from 15.4 to 10.5 in 228.1 s and exceeding $\mathrm{RH}=1$-matched H-JEPA-4 by +48.7 pp (task-clustered $p = 2.14 \times 10^{-13}$, 3-seed $p = 0.000188$, 82 wins to 9 losses).

Although H-JEPA-4 evaluates only its bottom two levels at planning time on Cube ($H=(2,2,1,1)$, skipping Levels 3 and 4; Zhang et al., 2026a), its coupled multi-level predictors assume fixed temporal strides; re-invoking that multi-stride schedule every single block disrupts cross-level alignment. Zoom-JEPA's persistent stack instead contracts its local horizon smoothly (mean $H_{\mathrm{eff}} = 1.35$ blocks) as the gripper nears contact.

![Causal mechanism proofs](figures/fig3_causal_mechanisms.png)
*Figure 3: Causal mechanism proofs. **(a)** OGBench-Cube replan-frequency parity ($\mathrm{RH}=2$ vs. $\mathrm{RH}=1$ action blocks, 3 seeds, $n=150$ trials/bar): replanning every block drops 4-level H-JEPA-4 by −22.7 pp ($p = 4.74 \times 10^{-5}$) while lifting Zoom-JEPA v2 to 80.0% (+48.7 pp at matched $\mathrm{RH}=1$); both ShortHops No-Veto (26.7%) and True Exact-Veto (5.3%) arms are shown at $\mathrm{RH}=2$. **(b)** Complete 5-benchmark Flow Matching versus deterministic MSE midpoint ablation (paired unconfounded Seed-42 $n=100$ on Push-T and TwoRoom; 3-seed $n=150$ on AntMaze, Cube, and FourRoom), yielding +8.0 to +13.3 pp on every non-ceiling benchmark.*

### 6.3 Quasimetric Cost Regime Law

Does replacing Euclidean local cost with $d_\theta^2$ help universally, or only when distractors corrupt latent L2? Running the complete $2 \times 2$ factorial on FourRoom Distractors alongside zero-retraining QM-Cost negative controls on Visual AntMaze and OGBench-Cube maps a sharp boundary (Table 5 and Figure 4).

| Benchmark & Visual Regime | L2Cost | QM-Cost (0-Retrain) | Delta | Significance |
| :--- | :---: | :---: | :---: | :--- |
| FourRoom: Flat ($H=23$, 1 distractor `d1`) | 38.7 ± 7.7% (172.5 st, 1,226 s) | **98.0 ± 1.2%** (173.0 st, 780 s) | **+59.3 pp** | `T50` $p=1.04{\times}10^{-16}$, `S3` $p=0.0128$ (89W/0L) |
| FourRoom: Zoom ($H=4$, 1 distractor `d1`) | 98.7 ± 0.7% (133.5 st, 374 s) | **100.0 ± 0.0%** (126.8 st, 471 s) | **+1.3 pp** | `T50` $p=0.159$ (−46.1 st, 1.66× faster vs. Flat+QM) |
| Visual AntMaze: Zoom v2 (0 dist., 13.6 cm) | **86.0 ± 4.2%** | 78.7 ± 7.0% | −7.3 pp | `T50` $p=0.0701$ (14W/25L) |
| OGBench-Cube: Zoom (RH2, 0 dist., 7.3 mm) | **73.3 ± 2.7%** | 50.0 ± 4.6% | **−23.3 pp** | `T50` $p=3.79{\times}10^{-5}$, `S3` $p=0.0485$ (18W/53L) |
| OGBench-Cube: Zoom (RH1, 0 dist., 7.3 mm) | **80.0 ± 3.1%** | 59.3 ± 2.9% | **−20.7 pp** | `T50` $p=1.66{\times}10^{-6}$ (14W/45L) |

*Table 5: Complete 3-benchmark QM-Cost regime law and FourRoom Distractors $2 \times 2$ factorial (3 seeds, $n=150$ trials per cell; 3-seed mean steps). Every QM-Cost arm reuses frozen Zoom-JEPA v2 weights with zero retraining.*

![The QM-Cost Regime Law](figures/fig4_qmcost_regime_law.png)
*Figure 4: The QM-Cost regime law. **(a)** FourRoom Distractors $2 \times 2$ factorial (single teleporting distractor `d1`; $\{\text{Flat } H{=}23, \text{Zoom } H{=}4\} \times \{\text{L2Cost}, \text{QMCost}\}$, 3 seeds, $n=150$ trials/cell): swapping local cost alone lifts Flat by +59.3 pp (38.7% to 98.0%), while composing with Zoom-JEPA reaches 100.0% (150/150) and trims 46.1 steps. **(b)** Cross-benchmark QM-Cost minus L2Cost difference showing positive gain under distractors versus −7.3 to −23.3 pp degradation on distractor-free geometric control.*

In distractor-dominated FourRoom, swapping only the local terminal cost inside flat 23-block LeWM raises success by +59.3 pp (38.7% to 98.0%, 89 wins, 0 losses, $p = 1.04 \times 10^{-16}$), showing that distractor gradient noise causes most flat failures; composing QM-Cost with Zoom-JEPA reaches 100.0% (150/150) while running 1.66× faster and 46.1 steps shorter than Flat+QM. Conversely, on distractor-free OGBench-Cube, QM-Cost degrades performance by −23.3 pp at $\mathrm{RH}=2$ ($p = 3.79 \times 10^{-5}$) and −20.7 pp at $\mathrm{RH}=1$ ($p = 1.66 \times 10^{-6}$), and lowers Visual AntMaze by −7.3 pp.

The mechanism is direct. Because $d_\theta$ is trained on discrete 5-step action blocks, it discards all variance finer than a single 5-step block (sub-block variance). That invariance strips away both unpredictable distractors and fine millimeter grasp alignment. Practitioners should therefore always use $d_\theta$ for global subgoal planning, activate QM-Cost inside local MPC when unpredictable distractors corrupt raw L2, and retain Euclidean L2 inside local MPC when clean encoders preserve fine geometric precision.

---

## 7. Two Methodological Pitfalls

During development and our pre-publication forensic audit, we uncovered two subtle evaluation pitfalls, one inside our own planner and a two-layer failure inside our ShortHops baseline, that apply broadly across latent world-model planning (Figure 5).

![Two methodological pitfalls](figures/fig5_methodology_lessons.png)
*Figure 5: Two methodological pitfalls uncovered during auditing. **(a)** Geodesic scale compression on TwoRoom ($h=75$, $n=100$): uncalibrated v1 displays inverted data scaling (33.0% on 100% data vs. 69.0% on 25% data) until zero-retraining offline random-pair calibration restores the exact same weights by +50.0 pp to 83.0% (82.0 ± 1.7% across 3 unified seeds). **(b)** Three-way ShortHops veto audit across four non-saturated benchmarks (Visual AntMaze, Push-T $h=25$, FourRoom Distractors, and OGBench-Cube; TwoRoom and Push-T $h=50, 75$ appear in Table 6) comparing quarantined Proxy-L2 Veto, No-Veto, and True Exact Post-Solver Veto (3-seed SE bars where 3-seed): Proxy-L2 hid −36.7 pp on AntMaze and −13.0 pp on Push-T $h=25$, whereas True Exact Veto helps Push-T and FourRoom (98.7%) yet drops AntMaze −8.0 pp and collapses Cube −21.3 pp to 5.3% via 91.3% false vetoes.*

### 7.1 Geodesic Scale Compression

In early TwoRoom ($h=75$) runs, uncalibrated Zoom-JEPA v1 reached 69.0% using 25% of the data (500 episodes) but fell to 33.0% using 100% of the data (2,000 episodes), even though held-out quasimetric Spearman correlation rose from 0.939 to 0.956. Dense random-walk coverage introduced abundant doorway shortcuts that compressed the learned quasimetric random-pair mean $\bar{d}_{\theta,\mathrm{rand}}$ from 6.12 down to 4.28 blocks (compared with Euclidean $d_{\mathrm{rand}} = 19.54$).

Against a hardcoded split threshold $h_{\max} = 5.5$, nearly every cross-room goal appeared closer than 5.5 blocks, preventing recursive bisection while saturated L2 ($\mathrm{sat}=0.879$) penalized shortened horizons ($H_{\mathrm{eff}}=3.8$). Applying offline random-pair scale calibration (Eq. 7: $h_{\max} = 2.36$, $H_{\min}=5$) to the identical saved checkpoint with zero retraining raised success by +50.0 pp (33.0% to 83.0%, 52 wins to 2 losses, McNemar $p = 1.65 \times 10^{-13}$; Figure 5a).

### 7.2 Three-Way Veto Audit

Our initial ShortHops implementation approximated the post-solver predicted-terminal-cost veto of Oved & Wolf (2026) with a Euclidean distance proxy ($\|z_{\mathrm{cur}} - z_{\mathrm{goal}}\|_2 \le \|z_{\mathrm{cur}} - z_{\mathrm{wp}}\|_2$). An audit caught an unexplained −9.0 pp dip at Push-T $h=25$ (70.0% vs. Flat 79.0%, whereas Oved & Wolf (2026) observed no drop on LeWM Push-T, +1.0 pp, and within 1 pp on HamJEPA). When we replaced the proxy with the post-solver cost check (adapted from $c \le d_1^2$ for CEM to $\le W \cdot d_1^2$ for $W=2$ `GradientSolver`), a second zero-trust code audit caught a subtle dead-code bug: upstream `GradientSolver.solve()` returns only `{"actions", "predictions"}` and never `"costs"`, so our first exact-veto pass on AntMaze, Cube, and FourRoom silently ran No-Veto at roughly 2× wall-clock cost (`veto_rate = 0.0%`), while Push-T's `CEMSolver` natively returned `"costs"`.

Fixing the wrapper to compute exact `JEPA.criterion()` squared L2 terminal cost from `res_direct["predictions"]["predicted_embed_0"]` and running all 9 fresh verification jobs yields a complete 3-way veto audit (Table 6, Figure 5b). Two lessons follow. First, substituting a distance proxy for a solver-cost veto hid +36.7 pp of graph performance on AntMaze, preventing a serious reporting error. Second, post-solver cost vetoes interact asymmetrically with gradient solvers: they help sampling-based `CEMSolver` (Push-T +10.0 to +12.0 pp) and wall-constrained 2D `GradientSolver` (FourRoom +2.7 pp to 98.7%), yet fail under unconstrained 3D `AdamW` (Cube median predicted cost 13.48 ≪ 40.82 threshold; on Seed 43, 0/50 tasks succeed while 135/149 = 90.6% of steps fire false direct vetoes, dropping Cube to 5.3%). Reporting both arms and always comparing against ShortHops's stronger valid arm keeps every claim grounded.

| Benchmark | Proxy-L2 Veto (Quarantined) | No-Veto Control (Graph-Only) | True Exact Post-Solver Veto | Mechanistic Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| Visual AntMaze (3-seed) | 50.7 ± 3.5% (19.6% veto) | **87.3 ± 3.5%** (s42 1-pass: 74.0%, 883 s) | 79.3 ± 3.7% (37.5% opp veto; 1,408 s) | Proxy hid −36.7 pp vs. No-Veto ($p=3.63{\times}10^{-10}$); True Veto drops −8.0 pp ($p=0.0443$) |
| OGBench-Cube (3-seed) | 29.3 ± 5.7% (2.5% veto) | **26.7 ± 3.5%** | **5.3 ± 2.7%** (91.3% opp veto; med 13.5 ≪ 40.8) | Adversarial GD exploitation: unconstrained AdamW hallucinates low cost (−21.3 pp, $p=4.17{\times}10^{-5}$) |
| FourRoom Distractors (3-seed) | 94.0 ± 1.2% (8.7% veto) | 96.0 ± 2.0% (140.9 st) | **98.7 ± 1.3%** (40.2% opp veto; 119.7 st, 400 s) | 2D walls block GD exploitation (med 289.3 > 162.9); True Veto helps +2.7 pp and −21.2 st |
| Push-T ($h=25$, $n=100$) | 70.0% (11.8% veto) | 71.0% | **83.0%** (29.2% veto, CEM) | True Veto helps +12.0 pp vs. No-Veto (+13.0 pp vs. Proxy) |
| Push-T ($h=50$, $n=100$) | 67.0% (11.0% veto) | 68.0% | **66.0%** (24.9% veto, CEM) | Roughly neutral (−2.0 pp vs. No-Veto) |
| Push-T ($h=75$, $n=100$) | 54.0% (18.1% veto) | 48.0% | **58.0%** (12.8% veto, CEM) | True Veto helps +10.0 pp vs. No-Veto (+4.0 pp vs. Proxy) |
| TwoRoom ($h=75$, $n=100$) | 76.0% (0.0% veto) | 76.0% | **76.0%** (0.0% veto; $\mathrm{sat}=0.88$) | Veto disabled by saturation gate across all three arms |

*Table 6: Complete 3-way forensic audit of the ShortHops direct-veto mechanism across all five benchmarks and Push-T horizons. On AntMaze, Cube, and FourRoom, the 3-seed No-Veto column reflects earlier double-pass runs (zero vetoes because `GradientSolver.solve()` omits `"costs"`), alongside true single-pass AntMaze s42 wall time (883.0 s, 74.0%). All True Exact-Veto runs log verified `direct_cost_source = "predicted_embed_0"` (`GradientSolver`) or `"solver_costs"` (`CEMSolver`).*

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
| **ShortHops** (best arm, our audit) | Frozen 1-Lvl (0-train) | $O(N)$ (304–500k) | **87.3 ± 3.5%** (No-Veto, SE)<br>79.3 ± 3.7% (True, SE) | 26.7 ± 3.5% (No-Veto, SE)<br>5.3 ± 2.7% (True, SE) | **98.7 ± 1.3%** (True Veto, SE) | 1-pass No-Veto AntMaze 17.7 s/ep (s42, bs=10) |
| **H-JEPA** (pub.; Zhang et al., 2026a) | Retrained 3–4 Lvl | $O(1)$ | 73.3 ± 3.5% (SE, L3) | 62.7 ± 2.4% (SE, L4) | 96.0 ± 1.1% (SE, L3) | Multi-level pretrain (HWM-3: 99.3%) |
| **WARP-JEPA** (pub.; Li et al., 2026) | Frozen Multi-Lvl H-JEPA | $O(1)$ | 80.7 ± 2.7% (L3)<br>**88.7 ± 0.7%** (L4, SE) | **80.7 ± 2.9%** (L2, SE) | **100.0 ± 0.0%** (L2/L3, SE) | Amortized (1.2–7.3 s/ep, bs=1); action-sup. |
| **Zoom-JEPA (Ours)** (3-seed) | **Frozen 1-Lvl** (12.2–12.7M) | **$O(1)$** | **86.0 ± 4.2%** (v2, SE)<br>**84.7 ± 1.8%** (v3, SE) | **73.3 ± 2.7%** (RH2, SE)<br>**80.0 ± 3.1%** (RH1, SE) | **100.0 ± 0.0%** (QM, SE)<br>**98.7 ± 0.7%** (L2, SE) | Action-free add-on; unamortized GD (4.2–26.0 s/ep; bs=1 Cube, bs=5 rest) |

*Table 7: Late-2026 landscape comparison on the three official 3-to-4-level H-JEPA and frozen LeWM suites. External published rows (EKR, T2G, H-JEPA, WARP-JEPA) report authors' published numbers under their own protocols and dispersion metrics (SE vs. SD labeled explicitly) as literature context rather than locally re-run paired tests. Concurrent short-horizon retrained systems (INTACT, Fast-JEPA, Flow-JEPA, Drift-JEPA) and different-suite subgoal planners (SAGE, FF-JEPA) are discussed in Section 8.*

---

## 9. Limitations

**Offline add-on training and static-maze trade-offs.** Although roughly two orders of magnitude cheaper than retraining multi-level H-JEPA from pixels (2.2–3.8 min on one GPU for pure neural v2; 6.3 min for optional offline-stitched v3), Zoom-JEPA requires offline latent training whereas ShortHops is training-free once embeddings are cached. On static fixed-topology mazes with dense coverage (Visual AntMaze), where Zoom-JEPA statistically ties ShortHops's No-Veto arm (86.0% vs. 87.3%) and single-pass No-Veto finishes faster (883 s vs. 1,051–1,302 s), a replay graph remains practical whenever 500k-node memory is acceptable.

**Planning latency and amortization synergy.** Midpoint bisection adds only ~14–16 ms per split, yet retaining LeWM's unamortized online `GradientSolver` or `CEMSolver` as the local short-hop controller puts full-episode wall time at 4.2–26.0 s/ep on the three gradient-solver suites (`bs=1` on Cube; `bs=5` batched throughput on AntMaze and FourRoom) and 2.3–2.5 s/ep under `CEMSolver` on Push-T and TwoRoom. This beats Flat LeWM and multi-level H-JEPA, but remains roughly 3–4× slower than `bs=1` amortized proposers such as WARP-JEPA (1.2–7.3 s/ep) and far slower than end-to-end short-horizon direct actors such as INTACT and Fast-JEPA (4–11 ms). Replacing the inner short-hop solver with an amortized action proposer is a direct path toward real-time 50–100 Hz long-horizon control.

**Data sparsity, goal modality, and ablation capacity.** Under 25% offline coverage (500 Push-T episodes), uncalibrated v1 tied ShortHops (47.0% vs. 48.0%, where sparse data inflated $\bar{d}_{\theta,\mathrm{rand}} = 127.8$ and induced over-splitting at mean depth 1.63) and trailed on TwoRoom (69.0% vs. 76.0%); upper depth regularization for 10–25% data regimes remains open. In addition, all five suites specify goals via target images $z_{\mathrm{goal}}$ and assume offline trajectory coverage over navigable regions, leaving language-conditioned goals, multi-object sequential assembly, and online exploration for future study. Finally, our `DeterministicMSEMidpoint` ablation matched width and depth (4.60M–4.99M parameters) rather than total parameter count with AdaLN conditioning (8.63M–9.13M); parameter-matched widening will cleanly separate multimodality from capacity.

---

## 10. Conclusion and Discussion

Our results challenge the view that long-horizon failure in single-level visual JEPAs requires rebuilding deeper multi-level pixel encoders from scratch (Zhang et al., 2026a) or retaining half-million-node search graphs at test time (Oved & Wolf, 2026). Frozen single-level LeWorldModel encoders already preserve millimeter-to-decimeter physical geometry. Pairing a frozen backbone with an exact-triangle-inequality quasimetric, multimodal conditional flow bisection, self-calibrated stack control, and selective QM-Cost unlocks long-horizon planning across locomotion, 3D manipulation, and distractor-heavy navigation at $O(1)$ graph memory.

More broadly, these findings point toward a modular separation of concerns for visual world models. First, visual representation learning and temporal planning hierarchy need not be coupled during pretraining: keeping a single high-precision latent space avoids the coarse-level localization loss we observed on AntMaze Level 3 (88.0% dropping to 32.0%), while allowing lightweight action-free planning modules to be trained in minutes on cached embeddings. Second, the contrast between static AntMaze and combinatorial OGBench-Cube clarifies when nonparametric replay graphs suffice (low-dimensional, densely covered static topologies) versus when generative subgoal synthesis becomes essential (continuous multi-object pose combinations that rarely repeat verbatim in offline logs).

Looking ahead, two research directions follow directly from this work. First, composing Zoom-JEPA's action-free coarse-to-fine bisection stack with amortized local short-hop controllers in the spirit of WARP-JEPA (Li et al., 2026), INTACT (Sun et al., 2026), or Fast-JEPA (Zhang et al., 2026c) could combine single-level frozen modularity with sub-20 ms real-time actuation. Second, generalizing our QM-Cost regime law into an automatic online selector that weights quasimetric invariance against Euclidean precision based on estimated distractor entropy would eliminate manual cost selection across mixed real-world environments.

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

| $D$ | Benchmarks | Quasimetric ($d_\theta$) | Midpoint Flow ($p_\psi$) | Total Zoom-JEPA (fp32) | MSE Head (Total w/ QM) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 192 | Push-T, TwoRoom, Cube, FourRoom | 3,515,969 (3.52M) | 8,634,560 (8.63M) | **12,150,529 (12.15M, 48.6 MB)** | 4.60M (8.12M) |
| 384 | Visual AntMaze | 3,614,273 (3.61M) | 9,126,272 (9.13M) | **12,740,545 (12.74M, 51.0 MB)** | 4.99M (8.61M) |

*Table A1: Exact trainable parameter counts across both evaluated latent dimensions ($D=192$ and $D=384$), computed directly from `src/zoom_jepa/models.py`.*

**Training configuration.** `QuasimetricStepDistance` uses `hidden_dim=512`, `n_blocks=3`, $K_q=64$, $G_q=8$, $\epsilon_{\mathrm{rev}}=0.05$, $\beta_{\mathrm{push}}=0.25$, and AdamW ($\text{lr}=10^{-3}$, weight decay $10^{-4}$, cosine schedule to $5\times 10^{-5}$, gradient clip 2.0, batch size 1024, 6k–10k steps). The multi-step term samples $\Delta = \max(1, \lfloor u \cdot \Delta_{\max} \rfloor) \in [1, \Delta_{\max}-1]$. On 2D Push-T and TwoRoom (`models.py`), $\mathcal{L}_{\mathrm{push}}$ mixes 50/50 cross-episode and reversed pairs scaled by $1/4$ with `raw_scale=0.0`; on 3D and distractor suites (`stitching.py`), $\mathcal{L}_{\mathrm{push}}$ is unattenuated (1/3 cross-episode and 2/3 reversed in v2; 1/3 each with stitched pairs in v3), initializes `raw_scale=3.0`, fits the normalizer on up to 65,536 points, and v3 adds $+1.0\,\mathcal{L}_{\mathrm{stitch}}$ on $d_\theta$.

`ConditionalMidpointFlow` uses `hidden_dim=512`, 4 AdaLN residual blocks (gate bias initialized to 0.5), logit-normal $\tau$, 3% $z_b$ jitter on 25% of samples per batch, ±15% $\hat{d}$ jitter on all samples during the first 90% of steps, and AdamW ($\text{lr}=10^{-3}$, batch size 1024, 8k–12k steps). Mean combined neural training times on one A100-40GB GPU are 133.2 s (Push-T), 135.7 s (TwoRoom), 173.8 s (FourRoom), 182.2 s (Cube), 226.8 s (AntMaze v2, 2-seed mean over s43/s44 as s42 loaded cache), and 293.1 s (AntMaze v3, 2-seed mean, plus 75.5–95.1 s, mean 83.8 s, for offline $k$-NN graph and 300k triplet synthesis).

**Inference and local solver settings.** Test-time midpoint sampling uses $K=8$, 7 Heun steps plus 1 Euler step, $\lambda_{\mathrm{bal}}=0.35$, $\lambda_{\mathrm{shrink}}=1.0$, $h_{\max} = \min(h_{\max,0}, 0.55\,\bar{d}_{\theta,\mathrm{rand}})$ with $h_{\max,0} = 5.5$ (Push-T and TwoRoom), 4.8 (AntMaze and FourRoom), and 2.4 (Cube), and `max_depth` of 4 (Cube), 5 (Push-T, TwoRoom, FourRoom), and 6 (AntMaze). Push-T and TwoRoom use `CEMSolver` ($H=5$, 300 samples, 30 iterations, `init_action=None`), while the three H-JEPA suites use `GradientSolver` (90 steps, `cost_last_n=2`).

Specifically, Visual AntMaze uses 100 samples with $H=23$, $\text{lr}=0.3$, `bs=5` for Flat, `ant_l3.yaml` (`bs=5` repro, `bs=1` verbatim s42) for H-JEPA-3, and $H=4$, $\text{lr}=0.06$ for Zoom-JEPA (`bs=5` v2/v3; `bs=10` MSE/QM-Cost) and ShortHops (`bs=10`). OGBench-Cube (`bs=1` across all arms) uses $H=4$, 800 samples, $\text{lr}=0.05$ for Flat (`cube_flat.yaml`), `cube_l4.yaml` (L1 $H=2$, 200 samples, $\text{lr}=0.1$, `action_cost_weight=0.2`, $H=(2,2,1,1)$) for H-JEPA-4, and $H=2$, 400 samples, $\text{lr}=0.1$, `action_cost_weight=0.0` for Zoom-JEPA and ShortHops. FourRoom Distractors uses $H=23$, 200 samples, $\text{lr}=0.1$ for Flat (`bs=5` on s42 [1,812 s], `bs=10` on s43/s44 [879–986 s] and Flat+QM), `fourroom_l3.yaml` (`bs=5`) for H-JEPA-3/HWM-3, and $H=4$, 100 samples, $\text{lr}=0.1$ for Zoom-JEPA (`bs=5` across L2, QM, and QM-MSE) and ShortHops (`bs=10`). Raising `gd_batch_size` from 5 to 10 increases GPU throughput (e.g., AntMaze MSE 872 s and QM-Cost 823 s vs. v2 1,302 s) and alters `GradientSolver`'s batch-averaged early-stopping check.

## Appendix B: Failure-Case Analysis

To inspect why Zoom-JEPA still misses a fraction of evaluation trials, we analyze per-task outcome consistency and planner telemetry directly across raw 3-seed evaluation logs (Table B1). Grouping each evaluation task by how many of the three seeds solve it (3/3 consistent pass, 1–2/3 stochastic mixed, or 0/3 consistent failure) separates systematic geometric blind spots from per-seed execution variance.

| Benchmark (Zoom-JEPA Arm) | Failures | 3/3 Pass | 1–2/3 Mixed | 0/3 Fail | Mean Depth | Primary Empirical Failure Mode |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Visual AntMaze (v2) | 21/150 (14.0%) | 32/50 | 18/50 | **0/50** | 1.12 | Per-seed local tracking variance (only 4/150 joint fails with ShortHops) |
| OGBench-Cube ($\mathrm{RH}=2$) | 40/150 (26.7%) | 21/50 | 27/50 | 2/50 | 0.52 | Open-loop 10-step contact drift (Tasks #8, #17 fail 0/3; solved at $\mathrm{RH}=1$) |
| OGBench-Cube ($\mathrm{RH}=1$) | 30/150 (20.0%) | 26/50 | 24/50 | **0/50** | 0.41 | Per-seed fine grasp alignment ($H_{\mathrm{eff}}=1.35$; QM-Cost adds 45 regressions) |
| Push-T ($h=75$, Unified) | 98/300 (32.7%) | 40/100 | 48/100 | 12/100 | 1.00 | Non-prehensile contact flips (ShortHops fails 7/12, Flat fails 9/12) |
| TwoRoom ($h=75$, Unified) | 54/300 (18.0%) | 69/100 | 24/100 | 7/100 | 1.20 | Tight doorway bottlenecks under $\mathrm{sat}=0.88$ (ShortHops fails 4/7, Flat 7/7) |
| FourRoom Dist. (QM-Cost) | **0/150 (0.0%)** | 50/50 | 0/50 | **0/50** | 0.88 | Zero failures across all 3 seeds (L2Cost had 2/150 distractor misses) |

*Table B1: Empirical per-task failure consistency across all five benchmarks derived directly from raw 3-seed `summary.json` logs. Tasks are grouped into consistent passes (3/3 seeds), stochastic mixed outcomes (1–2/3 seeds), and consistent failures (0/3 seeds). Zero AntMaze and zero Adaptive Cube tasks fail across all three seeds, showing that remaining 3D misses stem primarily from stochastic local control rather than unsolvable topologies.*

On Visual AntMaze, all 21 failures out of 150 trials (14.0%) occur on mixed tasks (15 tasks pass 2/3 seeds; 3 tasks, #11, #13, and #39, pass 1/3), with zero tasks failing across all three seeds. Cross-method overlap is minimal: Zoom-JEPA v2 and v3 fail jointly on only 5/150 trials (16 vs. 18 separate misses), and v2 and No-Veto ShortHops fail jointly on only 4/150 trials. Thus, remaining AntMaze failures reflect per-seed stochastic contact or corner-clipping variance in the frozen local gradient solver rather than disconnected maze topology.

On OGBench-Cube, strict $\mathrm{RH}=2$ exhibits 40/150 failures (26.7%) including two 0/3 tasks (#8 and #17, on which Flat solves 0/6 and both H-JEPA-4 and No-Veto ShortHops solve only 1/6). Switching to Adaptive $\mathrm{RH}=1$ solves both consistent-failure tasks (0/50 always-fail tasks) and flips 19 $\mathrm{RH}=2$ misses to successes against 9 regressions, showing that roughly one-quarter of $\mathrm{RH}=2$ misses come from open-loop 10-step drift during gripper-cube contact while the remaining 20.0% reflect fine grasp-alignment variance. Under QM-Cost on Cube, block-quantized loss of sub-5-step spatial resolution induces 53 new failures on trials solved by L2Cost at $\mathrm{RH}=2$ (recovering only 18) and 45 new failures at $\mathrm{RH}=1$ (recovering 14), confirming our mechanistic regime law.

On 2D Push-T ($h=75$, 98/300 failures = 32.7%), 12/100 episodes fail across all three seeds (#3, #11, #30, #39, #52, #57, #59, #62, #68, #69, #74, and #89). Of those 12 episodes, True Exact-Veto ShortHops also fails 7 and Flat fails 9, while extra choke-point zoom fires on 10.9% of CEM solves (mean $H_{\mathrm{eff}} = 3.18$), localizing residual misses to tight non-prehensile T-block rotations where the frozen CEM predictor drifts. Similarly, on TwoRoom ($h=75$, 54/300 failures = 18.0%), 7/100 episodes fail 0/3 seeds (#9, #11, #66, #68, #77, #94, and #96), of which ShortHops fails 4 and Flat fails all 7, reflecting narrow doorway alignments under extreme latent saturation ($\mathrm{sat} = 0.879$). On FourRoom Distractors, L2Cost incurs only 2/150 failures (one on s43, one on s44), both eliminated under QM-Cost.

## Appendix C: Complete Per-Seed Scoreboard

Table C1 lists every per-seed evaluation result (seeds 42, 43, and 44), pooled counts, mean steps to success, and A100-40GB wall-clock times across all five benchmarks, including all verbatim upstream single-seed audits and ablation arms. All success rates and standard errors are reported uniformly to 1 decimal place.

| Benchmark | Arm | S42 | S43 | S44 | Mean ± SE | Pooled | Steps | Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Push-T ($h=75$) | Zoom-JEPA v2 (Unified) | 71.0% | 66.0% | 65.0% | **67.3 ± 1.9%** | 202/300 | n/a | 251.6 |
| TwoRoom ($h=75$) | Zoom-JEPA v2 (Unified) | 82.0% | 79.0% | 85.0% | **82.0 ± 1.7%** | 246/300 | n/a | 232.3 |
| Visual AntMaze | Flat `ant_lewm` ($H=23$, bs=5) | 14.0% | 16.0% | 20.0% | 16.7 ± 1.8% | 25/150 | 216.7 | 2,612.4 |
| Visual AntMaze | H-JEPA-3 (Repro, bs=5) | 56.0% | 72.0% | 74.0% | 67.3 ± 5.7% | 101/150 | 268.4 | 1,230.4 |
| Visual AntMaze | H-JEPA-3 (Verbatim bs=1) | 60.0% | n/a | n/a | 60.0% (s42) | 30/50 | 267.6 | 6,807.3 |
| Visual AntMaze | ShortHops (True Exact Veto, bs=10) | 72.0% | 84.0% | 82.0% | 79.3 ± 3.7% | 119/150 | 216.6 | 1,407.6 |
| Visual AntMaze | ShortHops (No-Veto, 2-pass, bs=10) | 82.0% | 86.0% | 94.0% | **87.3 ± 3.5%** | 131/150 | 231.2 | 1,499.7 |
| Visual AntMaze | ShortHops (No-Veto, 1-pass, bs=10) | 74.0% | n/a | n/a | 74.0% (s42) | 37/50 | 212.7 | **883.0** |
| Visual AntMaze | Zoom-JEPA v2 (NoStitch, bs=5) | 78.0% | 88.0% | 92.0% | **86.0 ± 4.2%** | 129/150 | **201.9** | 1,301.5 |
| Visual AntMaze | Zoom-JEPA v3 (Offl. Stitched, bs=5) | 88.0% | 84.0% | 82.0% | **84.7 ± 1.8%** | 127/150 | 228.5 | 1,050.7 |
| Visual AntMaze | Zoom-JEPA v2 (MSE Abl., bs=10) | 72.0% | 72.0% | 82.0% | 75.3 ± 3.3% | 113/150 | 214.4 | 871.7 |
| Visual AntMaze | Zoom-JEPA v2 (QM-Cost, bs=10) | 80.0% | 66.0% | 90.0% | 78.7 ± 7.0% | 118/150 | 212.4 | 822.9 |
| OGBench-Cube | Flat `cube_lewm` ($\mathrm{RH}=2$) | 20.0% | 28.0% | 22.0% | 23.3 ± 2.4% | 35/150 | 15.0 | 301.0 |
| OGBench-Cube | Flat `cube_lewm` ($\mathrm{RH}=1$) | 26.0% | 30.0% | 24.0% | 26.7 ± 1.8% | 40/150 | 12.8 | 454.7 |
| OGBench-Cube | ShortHops (True Exact Veto, RH2) | 8.0% | 0.0% | 8.0% | 5.3 ± 2.7% | 8/150 | 6.1 (2s) | 385.4 |
| OGBench-Cube | ShortHops (No-Veto, 2-pass, RH2) | 28.0% | 32.0% | 20.0% | 26.7 ± 3.5% | 40/150 | 19.2 | 415.6 |
| OGBench-Cube | H-JEPA-3 (Repro, RH2) | 52.0% | 58.0% | 50.0% | 53.3 ± 2.4% | 80/150 | 14.7 | 232.8 |
| OGBench-Cube | H-JEPA-4 (Repro, RH2) | 56.0% | 66.0% | 40.0% | 54.0 ± 7.6% | 81/150 | 14.1 | 263.4 |
| OGBench-Cube | H-JEPA-4 (Verbatim chunk=1) | 48.0% | n/a | n/a | 48.0% (s42) | 24/50 | 14.2 | 282.2 |
| OGBench-Cube | H-JEPA-4 (Repro, RH1) | 34.0% | 26.0% | 34.0% | 31.3 ± 2.7% | 47/150 | 18.7 | 454.1 |
| OGBench-Cube | Zoom-JEPA v2 (H2/RH2) | 76.0% | 76.0% | 68.0% | **73.3 ± 2.7%** | 110/150 | 15.4 | **210.3** |
| OGBench-Cube | Zoom-JEPA v2 (Adaptive RH1) | 84.0% | 74.0% | 82.0% | **80.0 ± 3.1%** | 120/150 | **10.5** | 228.1 |
| OGBench-Cube | Zoom-JEPA v2 (MSE, RH2) | 64.0% | 70.0% | 46.0% | 60.0 ± 7.2% | 90/150 | 16.1 | 208.6 |
| OGBench-Cube | Zoom-JEPA v2 (QM-Cost RH2) | 42.0% | 58.0% | 50.0% | 50.0 ± 4.6% | 75/150 | 15.4 | 255.3 |
| OGBench-Cube | Zoom-JEPA v2 (QM-Cost RH1) | 54.0% | 64.0% | 60.0% | 59.3 ± 2.9% | 89/150 | 11.7 | 424.0 |
| FourRoom Dist. | Flat `fourroom_lewm` (L2, bs=5/10) | 32.0% | 54.0% | 30.0% | 38.7 ± 7.7% | 58/150 | 172.5 | 1,225.6 |
| FourRoom Dist. | Flat `fourroom_lewm` (QM-Cost, bs=10) | 96.0% | 100.0% | 98.0% | **98.0 ± 1.2%** | 147/150 | 173.0 | 779.5 |
| FourRoom Dist. | ShortHops (True Exact Veto, bs=10) | 96.0% | 100.0% | 100.0% | **98.7 ± 1.3%** | 148/150 | **119.7** | 399.6 |
| FourRoom Dist. | ShortHops (No-Veto, 2-pass, bs=10) | 98.0% | 98.0% | 92.0% | 96.0 ± 2.0% | 144/150 | 140.9 | 563.8 |
| FourRoom Dist. | H-JEPA-3 (Repro, bs=5) | 98.0% | 98.0% | 90.0% | 95.3 ± 2.7% | 143/150 | 173.3 | 571.5 |
| FourRoom Dist. | HWM-3 (Repro, bs=5) | 94.0% | 100.0% | 98.0% | 97.3 ± 1.8% | 146/150 | 167.1 | 706.0 |
| FourRoom Dist. | Zoom-JEPA v2 (L2Cost, bs=5) | 100.0% | 98.0% | 98.0% | **98.7 ± 0.7%** | 148/150 | 133.5 | **373.7** |
| FourRoom Dist. | Zoom-JEPA v2 (QM-Cost, bs=5) | **100.0%** | **100.0%** | **100.0%** | **100.0 ± 0.0%** | **150/150** | 126.8 | 470.6 |
| FourRoom Dist. | Zoom-JEPA v2 (QM-Cost MSE, bs=5) | 100.0% | 98.0% | 100.0% | 99.3 ± 0.7% | 149/150 | 131.3 | 534.2 |

*Table C1: Complete per-seed scoreboard across all five benchmarks (seeds 42, 43, and 44; accuracy rounded uniformly to 1 decimal place). Mean steps are 3-seed averages; pooled-weighted steps match within ±0.5 steps except Flat AntMaze (214.9 pooled vs. 216.7 seed average), and Cube True Exact-Veto mean steps averages the two non-zero seeds (s42 and s44).*

## Appendix D: Compute Budget and Reproducibility

**Total cloud spend.** All staging, single-pass multi-seed encoding, training, 3-seed evaluations, verbatim upstream audits, qualitative animations, the 48-run red-team hardening sprint, and the 9-run true exact-veto verification executed on Modal A100-40GB GPUs (\$2.10/hr) for a verified grand total of \$61.20. Specifically: Tracks W1–W2 (Push-T and TwoRoom, \$6.24), Track W3 core (Visual AntMaze, \$18.28), Track W3 full 50-task verbatim `bs=1` audit (6,828.6 s, \$3.98), Track W4 (OGBench-Cube, \$3.66), and Track W5 (FourRoom Distractors, \$7.22) sum to \$39.38; Track W6 (48 hardening runs, 8.53 GPU-hr: Cube \$4.23, FourRoom \$3.41, AntMaze \$6.29, Push-T and TwoRoom \$3.98) totals \$17.90 billed exactly; and Track W6b (9 true exact-veto runs, 1.87 GPU-hr, 6,722.0 s: AntMaze \$2.50, Cube \$0.70, FourRoom \$0.72) adds \$3.92.

**Pinned stack and zero-leakage protocol.** Train/eval disjointness is programmatically asserted (`split_seed=42`) on Push-T and TwoRoom and guaranteed by official disjoint frozen evaluation trajectory files (`expert_grid_d3_n50.pt`, `goal_offset_20_pickup_val.pt`, and `fourroom_tp35_cross2_goal75_n50_d1.pt`) against official training corpora (`visual_antmaze_medium_explore_stitch_train.h5`, `quentinll/lewm-cube` first 9,800 episodes via `split_cube.py`, and `fourroom_tp35_d1.h5`) and held-out `*_val.h5` splits. Calibration split provenance is strict: $\bar{d}_{\theta,\mathrm{rand}}$ is computed on `z_train` across all five benchmarks, while Euclidean $d_1$, $d_{\mathrm{rand}}$, and $\mathrm{sat}$ come from `z_train` on Push-T and TwoRoom and from held-out `z_val` (disjoint from all 50 official evaluation tasks) on AntMaze, Cube, and FourRoom. All three 3-to-4-level simulated H-JEPA suites run on pinned `kevinghst/H-JEPA` dependencies (`mujoco==3.14.0`, `dm_control==1.0.47`, `ogbench==1.2.1`, `gymnasium==1.2.3`, `torch==2.7.1`, `stable-pretraining==0.1.7`, `SDPBackend.MATH`, and `planning_context=1`). Every figure, table, confidence interval, and $p$-value is derived programmatically from raw evaluation summaries compiled in `paper/verified_facts.json` (schema `2.0-post-W6b-forensic-audit`). Code, configurations, auditable evaluation summaries, and qualitative rollout visualizations are publicly released under the MIT License at [https://github.com/et0x/zoom-jepa](https://github.com/et0x/zoom-jepa) and [https://et0x.github.io/zoom-jepa/](https://et0x.github.io/zoom-jepa/).
