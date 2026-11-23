# adaptive quantum system identification

How much does the choice of the next measurement help identify an unfamiliar qubit? This simulator compares a fixed Ramsey/echo schedule, Bayesian experiment design, and a small reinforcement-learning policy under identical shot and simulated-time limits.

The simulator draws eight binary readouts per batch. A shared grid posterior estimates frequency detuning, quasistatic frequency spread, dephasing rate, and readout error. Bayesian policies choose the next pulse and timing by expected information gain; the RL policy learns a bounded adjustment to the stochastic Bayesian action probabilities. Policies have at most 640 shots and 1,800 µs of simulated experiment time.

## results

Lower normalized MSE is better. Each row uses 500 held-out parameter draws, paired across all 19 policies (28,500 simulated trajectories total). The 95% interval is for the two-step minus cost-aware difference.

| test regime | fixed schedule | cost-aware Bayes | two-step Bayes | paired difference (95% interval) |
| --- | ---: | ---: | ---: | --- |
| nominal | .02812 | .01918 | .01836 | −.00082 [−.00299, +.00127] |
| near parameter bounds | .02811 | .01715 | .01624 | −.00090 [−.00311, +.00122] |
| pulse/envelope mismatch | .02615 | .01650 | .01661 | +.00011 [−.00171, +.00199] |

Cost-aware Bayes lowered nominal error by 32% relative to the fixed schedule. Neither two-step planning nor guarded RL demonstrated a reliable nominal improvement over cost-aware Bayes. The nominal 90% detuning interval of cost-aware Bayes covered only 52.2% of truths. The baseline is useful for action selection, not for calibrated uncertainty in this setup.

This is a synthetic benchmark. It uses no laboratory recordings, device control, or employer materials. The mismatch stress test changes the pulse/envelope likelihood; it is not a persistent-drift model.

## run

Python 3.11+ and NumPy 2.3.5. Start with the unit tests and a small diagnostic; full CPU evaluation takes longer and regenerates raw results using the bundled weights.

```sh
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 python diagnostic.py
sha256sum -c SOURCE_SHA256SUMS
sha256sum -c WEIGHTS_SHA256SUMS
OPENBLAS_NUM_THREADS=1 python run_v2.py eval --workers 2
```

Use `python run_v2.py train` to retrain the five initializations before evaluating. See [study details](STUDY.md), the [frozen evaluation plan](NEXT_EVAL_LOCK.md), and [all summary metrics](outputs/metrics.json). Keep the original summaries before rerunning if you want to compare machine-dependent timing.
