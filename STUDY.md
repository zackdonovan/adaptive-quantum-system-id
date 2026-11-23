# adaptive quantum system identification: guarded experiments (v2)

This is an independent v2 scientific comparison. The v1 project/results remain unchanged. The idealized qubit physics, parameter grid, action set, assumed likelihood, two physical resource caps and normalized error are inherited from v1. Slow noise is static over an individual shot, independent between shots. This is not a real-device result. See [Belliardo et al.](https://arxiv.org/abs/2312.16985) for prior model-aware quantum experiment design with RL, and [McMichael et al.](https://arxiv.org/abs/2105.02327) for Bayesian adaptive Ramsey design.

## what changed

- **Bayesian two-step rollout:** consider the three best affordable first actions under the same EIG-cost score as v1. For each candidate, sum over all nine possible 8-shot counts. For each count, update the exact grid belief and optimize EIG-cost over the entire affordable action menu for the next step. Respect both caps on both actions. Score first action by immediate EIG-cost plus expected next EIG-cost; replan after measuring. EIG-cost weights each entropy reduction by per-shot cost to the power 0.65. This is not total information divided by total cost, an exact normalized-error objective, or globally optimal policy. Shortlist affects the first action only. Full-menu two-step enumeration is available for verification.
- **Guarded RL residual:** paired stochastic reference is softmax of normalized EIG-cost with maximum logit 8. Learned logits add 0.35 × tanh(linear posterior/budget features). On any belief and permitted actions, the shift spans at most 0.70. If a softmax log-partition is formed while scaling that shift by t, its second derivative is the tilted variance (≤0.70²/4); integrating t × variance from zero to one gives KL(learned‖reference) ≤0.06125 nats. This prevents arbitrary departure from Bayesian support, not necessarily every bad policy. Training additionally penalizes KL and weight size. The score-function estimator uses final normalized error and an action-independent paired-reference baseline. Five independent learner initializations/action-randomness seeds use the same 480 training truths. The primary learned policy uses sampling like training; greedy deployment is diagnostic only. A matched stochastic Bayesian reference isolates the effect of learning from softening the Bayesian action rule.
- **Fair comparisons:** same hidden truth and common potential observation randomness by seed × time-step × action; policy randomness is separate and paired for matched stochastic policy comparisons. All policies use identical inference and reach at most the same hard limits. They need not use the same actual shot count or elapsed simulator time. Actual usage, policy-selection CPU time, action support and finite-grid calibration are reported. Timing is diagnostic only; multiprocess scheduling and host load may vary and are not device overhead.
- **Fresh evaluation:** see NEXT_EVAL_LOCK.md and SHA256 manifests. Source and learned weights were hashed before evaluating 500 disjoint seed pairs each for nominal, boundary-heavy and explicit envelope/pulse mismatch. Confidence intervals are paired trial bootstraps; five RL initializations are reported separately, not treated as independent truth data. No changes to simulator models or priors after seeing outcomes. The preregistered stress test label in code is `nonmarkov` but it denotes only an envelope/pulse mismatch, not simulated temporal noise memory.

## exact two-batch diagnostic

At the uniform grid prior, with 88 µs and 16 shots remaining, both lookahead and greedy EIG-cost select 1 µs Ramsey quadrature as their first action. The resulting expected terminal normalized MSE is .091390. Exact direct-MSE dynamic programming achieves .090192 and picks the same first action, implying little room for headroom at this independently motivated tight-budget state. The direct-MSE control selects its last action by terminal Bayes variance rather than entropy. This diagnostic is in-model and prior-expectation only, not a held-out treatment effect. See `diagnostic.json`.

## reproduce

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 python diagnostic.py
OPENBLAS_NUM_THREADS=1 python run_v2.py train
sha256sum -c SOURCE_SHA256SUMS
sha256sum -c WEIGHTS_SHA256SUMS
OPENBLAS_NUM_THREADS=1 python run_v2.py eval
```

## held-out results

| Regime (500 truths each) | Fixed | EIG | EIG-cost | Two-step | Paired two-step − EIG-cost [95% interval] |
|---|---:|---:|---:|---:|---:|
| nominal | .028124 | .021640 | .019180 | .018363 | −.000816 [−.002994, +.001273] |
| edge | .028107 | .020995 | .017145 | .016240 | −.000905 [−.003113, +.001219] |
| envelope/pulse mismatch | .026152 | .021319 | .016501 | .016609 | +.000108 [−.001706, +.001992] |

No paired interval establishes a two-step improvement. Two-step was ~8–9 times slower to choose an action on this CPU (~1.1 ms versus ~0.13 ms in nominal); timings are not synchronized device benchmarks. Guarded stochastic RL selected a median of 11 distinct actions per regime and never exceeded .0118 measured KL, but none of the five initializations clearly beat EIG-cost on nominal performance. One was clearly worse in mismatch. A postulated role for long-horizon planning remains untested when observations inform a changing latent state. The method should presently default to EIG-cost.

Uncertainty is **not calibrated**. Example: under nominal EIG-cost, nominal 90% marginal intervals cover detuning/slow width/fast rate/readout with observed frequencies 52.2%/88.6%/86.0%/68.2%. Two-step had 52.0%/91.4%/88.6%/67.6%. A plausible factor is coarse grid quantiles scored on continuous truth; isolate that from calibration of likelihood using grid-truth randomized rank checks and grid refinement before interpreting intervals as probabilities. All 57 summaries are bundled in outputs/metrics.json; running evaluation regenerates per-trial paired data in outputs/paired_trials.csv.
