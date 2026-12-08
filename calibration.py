"""Terminal detuning bands, calibrated on independent nominal trajectories."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from experiment import run
from quantum import HIGH, LOW

CALIBRATION = range(710000, 710200)
SPAN = HIGH[0] - LOW[0]


def residual_radius(scores):
    scores = sorted(scores)
    if any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("invalid calibration residual")
    k = (9 * (len(scores) + 1) + 9) // 10
    return scores[k - 1] if k <= len(scores) else math.inf


def band(mean_mhz, radius):
    return (max(LOW[0], mean_mhz - radius * SPAN),
            min(HIGH[0], mean_mhz + radius * SPAN))


def calibrate(policy, init, out):
    weights = np.load(out / f"weights_{init}.npy") if policy in ("rl", "rl_greedy") else None
    scores = []
    for seed in CALIBRATION:
        r = run(seed, "nominal", policy, weights, policy_seed=init or 75881)
        scores.append(abs((r["mean"][0]-LOW[0])/SPAN - (r["theta"][0]-LOW[0])/SPAN))
    return residual_radius(scores)


def write_report(out, policies, starts, n):
    evaluation = {seed for start in starts for seed in range(start, start+n)}
    if evaluation.intersection(CALIBRATION):
        raise ValueError("calibration seeds overlap evaluation")
    radii = {(p, str(i) if i is not None else ""): calibrate(p, i, out) for p, i in policies}
    cells = {}
    with (out/"paired_trials.csv").open() as src, (out/"calibrated_detuning.csv").open("w", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["regime","policy","learner_init","truth_seed","lower_MHz","upper_MHz","covered"])
        for row in csv.DictReader(src):
            key = row["policy"], row["learner_init"]
            lo, hi = band(float(row["est_detuning_MHz"]), radii[key])
            covered = lo <= float(row["true_detuning_MHz"]) <= hi
            writer.writerow([row["regime"], *key, row["truth_seed"], lo, hi, int(covered)])
            label = "/".join(filter(None, (row["regime"], *key)))
            cell = cells.setdefault(label, dict(n=0,hits=0,raw_hits=0,width_sum_MHz=0.0,radius_normalized=radii[key]))
            cell["n"] += 1
            cell["hits"] += int(covered)
            cell["raw_hits"] += int(row["cover_detuning_MHz"])
            cell["width_sum_MHz"] += hi-lo
    for c in cells.values():
        c["mean_width_MHz"] = c.pop("width_sum_MHz")/c["n"]
    (out/"calibration.json").write_text(json.dumps(cells,indent=2)+"\n")
