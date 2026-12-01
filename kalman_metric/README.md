# Covariance-aware (Mahalanobis) distillation penalty for GFP

Status: **toy study done (two rounds); verdict NO; the OGBench pilot (step 2) was not launched**, because the toy did not pass its go/no-go rule.

## Question

GFP's actor loss (eq. 8) ties the one-step actor to the VaBC flow with an isotropic penalty, `alpha * ||a_theta - a_omega||^2`. Would a Kalman-style penalty, `alpha * delta^T Sigma(s)^{-1} delta`, with `Sigma(s)` a covariance of the flow policy, let the actor move where the data is spread and keep it from moving where the data is thin?

## Code base and how eq. 8 is implemented there

The authors' official code, [Simple-Robotics/guided-flow-policy](https://github.com/Simple-Robotics/guided-flow-policy) @ `1abbd5f`, vendored unedited in `src/upstream/`. In `upstream/agents/gfp.py::GFPAgent.actor_loss`:

```
distill_loss = mean((actor(s, z) - flow(s, z))**2)       # mean over batch AND action dims = ||.||^2 / d
q_loss       = -lam * mean(Q(s, clip(actor(s, z)))),  lam = stop_grad(1 / mean|Q|)
actor_loss   = VaBC_loss + alpha * distill_loss + q_loss
```

The flow action uses the stored (non differentiated) parameters, so it is already a stop-gradient target, and the flow actions are clipped to [-1, 1].

## What was implemented (`src/kalman_gfp/`, upstream untouched)

| file | content |
|---|---|
| `covariance.py` | empirical and Ledoit-Wolf covariance (batched, optionally around a given centre), kernel-weighted covariance, diagonal, normalisation `Sigma / (tr Sigma / d) + eps I`, Mahalanobis via Cholesky, affine-flow moments, spectrum stats |
| `agent.py` | `KalmanGFPAgent(GFPAgent)` with `metric` in `iso` (V0), `ens` (V1), `ens_diag` (V1d), `ens_local` (V1-local), `ens_kernel` (V1-kernel); a jitted `probe` for the step-2 diagnostics |
| `train.py` | step-2 loop (OGBench, the authors' evaluator, probes every 10k steps); written, never launched |
| `toy.py`, `toy_verdict.py` | the toy and the go/no-go rule |
| `test_covariance.py` | 8 tests, all passing |

The penalty is `alpha * mean_b[ delta_b^T Sigma_n(s_b)^{-1} delta_b ] / d`. The `/ d` matches upstream's per-dimension mean, so `Sigma_n = I` gives back upstream's loss exactly and alpha keeps its meaning. Every Sigma is computed from **unclipped** flow actions (clipping creates zero-variance directions), under `stop_gradient`, with `eps = 1e-3`.

| variant | Sigma(s) |
|---|---|
| V0 | none: `metric="iso"` calls `GFPAgent.actor_loss` itself (test: bit-identical parameters after 5 updates) |
| V1 | K=16 fresh noises, the existing 10-step Euler loop batched, Ledoit-Wolf covariance of the 16 actions |
| V1d | diagonal of V1 |
| V1-local | `mu_omega(s, z + r eps_k)`, k = 1..16, around the actor's own noise z, Ledoit-Wolf; r in {0.05, 0.1, 0.25, 0.5, 1} |
| V1-kernel | K=16 fresh actions `a_k`, covariance around `a_omega` with weights `w_k ∝ exp(-‖a_k - a_omega‖^2 / h^2)`, h = median pairwise distance of the 16 samples. Shrinkage: Ledoit-Wolf on the centred, reweighted samples `sqrt(K w_k) (a_k - a_omega)` |

### Why V2 (the affine flow) was dropped

An affine flow `v(t,s,z) = A(t,s) z + b(t,s)` maps the noise to the action affinely: `a = M(s) z + c(s)` with a Jacobian `M(s)` that **does not depend on z**. Its local covariance at any z, `M M^T r^2`, is therefore the same as its global covariance `M M^T` up to scale, and after trace normalisation they are identical. V2 can only ever compute the global covariance of a Gaussian fit of `pi_omega(.|s)`, which is exactly V1's failure case below. In the first toy round V2 and V1 indeed had the same orientation (within 1 deg) and the same behaviour. The affine-moment code and its unit tests are kept (`affine_moments`, `affine_moments_ode`):

* the exact moments of the 10-step Euler sampler are `m <- (I + hA) m + h b`, `Sigma <- (I + hA) Sigma (I + hA)^T`, and match a 400k-sample Monte Carlo;
* the literal Euler step of `dSigma/dt = A Sigma + Sigma A^T` drops the `h^2 A Sigma A^T` term and **can turn indefinite** (flow matching gives `A ~ -1/(1-t)` near `t = 1`; at `h = 0.1` the factor `1 + 2hA` is about `-1`); a unit test demonstrates it.

### Tests (`pytest src/kalman_gfp/test_covariance.py`: 8 passed)

Affine discrete moments = Monte Carlo; ODE moments = Monte Carlo on a fine grid; ODE form indefinite on a coarse grid while the discrete form stays PSD; Ledoit-Wolf = sklearn to 1e-8 (both centred and not); kernel covariance = direct weighted sum; normalisation and Mahalanobis identities; V0 bit-identical to upstream.

## The toy (2D stateless bandit)

`Q(a) = 2 - ||a - a*||^2`, with `a*` just outside the "target" mode B. The VaBC flow is trained by plain flow matching (eta = 0, to isolate the metric), 6k steps. The actor minimises `-lam Q + alpha * penalty` with GFP's `lam = 1/mean|Q|`, 4k steps, same z for actor and flow. 3 seeds, alpha in {0.3, 1, 3}, all variants and alphas trained side by side on the GPU (RTX 5050, 22 min for the whole round).

Three layouts:

* **aligned**: two thin Gaussians (std 0.22 x 0.035); the gap between them runs along B's long axis;
* **misaligned**: the gap is perpendicular to B's long axis;
* **banana**: B is an arc (radius 0.65, 100 deg, radial std 0.03); `a*` continues the arc past one end; the other mode is a thin Gaussian.

Metrics: displacement `a_theta - a_omega` for actions of mode B (assigned by nearest data point), **along / across** B's long axis (for the banana, the local tangent / normal); **Q reached** by all actor actions; **support** = fraction of actor actions whose data density (KDE, bandwidth 0.03) is above the 5% quantile of the data's own density.

Earlier round (V0, V1, V1d, V2; aligned and misaligned only): V1/V2 do what was hoped in the aligned layout and backfire in the misaligned one, because the covariance of the whole policy is dominated by the gap between the modes. That motivated V1-local and V1-kernel.

### Results at alpha = 1 (mean over 3 seeds; seed std of Q is 0.001 to 0.044)

| layout | variant | Q reached | Q of B's actions | B along | B across | support |
|---|---|---|---|---|---|---|
| aligned | V0 | 1.720 | 1.848 | 0.427 | 0.057 | 0.68 |
| | V1 | **1.808** | 1.890 | 0.497 | **0.014** | 0.57 |
| | V1d | 1.754 | 1.856 | 0.466 | 0.045 | 0.52 |
| | V1-local r=0.1 | 1.538 | **1.921** | **0.545** | 0.052 | 0.41 |
| | V1-local r=1 | 1.717 | 1.896 | 0.504 | 0.053 | 0.66 |
| | V1-kernel | 1.744 | 1.904 | 0.523 | 0.016 | **0.73** |
| misaligned | V0 | **1.836** | 1.876 | 0.371 | 0.042 | 0.23 |
| | V1 | 1.664 | 1.678 | 0.161 | 0.062 | 0.26 |
| | V1d | 1.711 | 1.788 | 0.268 | 0.122 | 0.02 |
| | V1-local r=0.1 | 1.753 | **1.892** | **0.411** | **0.031** | 0.18 |
| | V1-local r=1 | 1.735 | 1.826 | 0.317 | 0.049 | **0.29** |
| | V1-kernel | 1.731 | 1.863 | 0.354 | 0.051 | 0.16 |
| banana | V0 | 1.729 | 1.840 | 0.331 | 0.281 | 0.38 |
| | V1 | **1.764** | 1.843 | 0.314 | 0.313 | 0.27 |
| | V1d | 1.715 | 1.828 | 0.323 | 0.274 | **0.38** |
| | V1-local r=0.1 | 1.498 | 1.811 | **0.386** | **0.221** | 0.21 |
| | V1-local r=1 | 1.712 | **1.846** | 0.360 | 0.278 | 0.25 |
| | V1-kernel | 1.712 | 1.840 | 0.351 | 0.273 | 0.14 |

Full table (3 alphas, every r): `python src/kalman_gfp/toy_verdict.py`. Figures: `results/toy/toy_<variant>.png` (alpha = 1, seed 0, three layouts side by side), `results/toy/jacobian_check.png`. Raw numbers: `results/toy/toy_metrics.json`, `jacobian_check.json`.

### Reading

1. **V1-local does the local thing it was designed for.** For the target mode B it gives the largest along-axis motion and the smallest across-axis motion in all three layouts (also the banana, where "along" is the curved tangent), and the highest Q for B's own actions in the aligned and misaligned layouts. The global-covariance failure of V1 in the misaligned layout is gone.
2. **But it loses on Q reached, everywhere.** The local metric is just as strict for the *other* mode: its actions are locked to their own thin manifold and cannot cross the gap towards `a*`, and the trace normalisation makes "across" very expensive (eigenvalue ratios in the tens). The total Q drops by 0.08 to 0.25 against V0 at small r. As r grows, V1-local tends to V1 (global) and the gap closes, but it never overtakes both V0 and V1d.
3. **Support does not improve either.** Moving further along B's axis carries B's actions past the end of the data (that is where `a*` is), so the support score of V1-local is mostly *lower* than V0's. Only V1-kernel in the aligned layout raises it (0.73 vs 0.68).
4. **V1-kernel** with the median bandwidth sits between local and global: at h = median pairwise distance the other mode still gets weight around `e^{-1}`, so it is neither local enough to fix the misaligned case nor global enough to keep V1's gain in the aligned case.

### Go/no-go rule and verdict

Rule (`toy_verdict.py`): a candidate **beats** a reference in a layout if its mean Q reached is higher by more than the larger seed std of the two, and its support is not lower by more than 0.02. Question: does one V1-local r, or V1-kernel, beat **both V0 and V1d in all three layouts**?

| candidate | alpha 0.3 | alpha 1 | alpha 3 |
|---|---|---|---|
| V1-local r = 0.05, 0.1, 0.25, 0.5, 1 | 0 / 3 layouts | 0 / 3 | 0 / 3 |
| V1-kernel | 0 / 3 | 0 / 3 | 0 / 3 |

**Verdict: NO.** No setting beats V0 and V1d in even one layout under this rule. Dropping the support condition doesn't change it: on Q alone, the only case above both V0 and V1d is V1-kernel at alpha 0.3 in the aligned layout (1.936 vs 1.934 and 1.934), which is within seed noise (std 0.006). Another near miss, V1-local r = 1 at alpha 3 in the aligned layout (1.420), is above V0 (1.398) but below V1d (1.464). So, per the plan, the per-step overhead was not measured, and no step-2 compute plan is proposed.

What the toy does show: the covariance-aware penalty can shape *where* the actor moves (along vs across a mode), and the local version fixes the multimodality problem of the global one. But in a Mahalanobis penalty normalised to trace d, that shaping comes with a much stronger lock across thin directions, and that costs more Q than it gains, at the same alpha. A fair test of the shape alone would compare variants at matched average penalty (or matched mean `||a_theta - a_omega||`) rather than at matched alpha; I did not run that.

## Jacobian check (diagnostic only; `jax.jacfwd` is never used in training)

For 256 noises per layout (seed 0), V1-local's `Sigma_loc(r) / r^2` is compared with `J J^T`, `J = d mu_omega / dz`. Error = median of `||Sigma_loc / r^2 - J J^T||_F / ||J J^T||_F`. "Shape" is the same after both are trace-normalised, which is all the penalty sees.

| r | aligned (K=2048 / K=16 + LW) | misaligned | banana | shape, K=2048 (al / mis / ban) |
|---|---|---|---|---|
| 0.01 | 0.02 / 0.32 | 0.02 / 0.33 | 0.02 / 0.33 | 0.002 / 0.002 / 0.006 |
| 0.05 | 0.03 / 0.33 | 0.03 / 0.32 | 0.03 / 0.31 | 0.003 / 0.002 / 0.004 |
| 0.1 | 0.06 / 0.34 | 0.04 / 0.34 | 0.05 / 0.35 | 0.008 / 0.004 / 0.011 |
| 0.25 | **0.25** / 0.44 | 0.14 / 0.37 | 0.19 / 0.44 | 0.03 / 0.02 / 0.08 |
| 0.5 | 0.62 / 0.60 | 0.60 / 0.51 | 0.61 / 0.60 | 0.07 / 0.09 / **0.28** |
| 1 | 0.80 / 0.76 | 0.92 / 0.79 | 0.87 / 0.80 | 0.14 / 0.19 / 0.48 |

* With many samples (K=2048) the match is within 2 to 6 % up to r = 0.1, so V1-local really is a derivative-free estimate of `J J^T`. **The two diverge (error > 25 %) between r = 0.25 and r = 0.5** in all three layouts (0.25 to 0.62 aligned, 0.14 to 0.60 misaligned, 0.19 to 0.61 banana). After trace normalisation the shape survives longer: it diverges at r about 0.5 for the banana and stays under 25 % up to r = 1 for the two Gaussian layouts.
* With the K=16 actually used in training, sampling noise dominates for small r: about 30 % raw error even at r = 0.01. Ledoit-Wolf adds a further bias towards isotropy (shape error 0.15 with shrinkage vs 0.02 to 0.04 without). That is why r = 0.05 and r = 0.1 behave identically in the toy.

## Status of step 2

Not launched. `train.py` (OGBench loop, published per-task hyperparameters, alpha multiplier, `metric_r`, the authors' evaluator, probes every 10k steps for Q of actor vs data, `||a_theta - a_omega||`, Sigma_n spectrum and condition number, the `g_eta` distribution, ms per step) is written but has not been run. The OGBench datasets are not downloaded.
