"""Post hoc, exploratory: do the distance measures predict the SIZE of the change?

Spearman rho (state-bootstrap CI, same rule as src/analyze.py) of each primary
distance with |delta_dp| and |delta_eo| (2018, 15 states, seed 0).
Usage: python -m src.abs_delta   -> results/abs_delta_correlations.csv
"""
import os

import pandas as pd

import config
from src.confirm import MAIN_STATES, MODEL_NAMES, corr

d = pd.read_csv(os.path.join(config.RESULTS_DIR, "deltas.csv"))
s = pd.read_csv(os.path.join(config.RESULTS_DIR, "shift.csv"))
m = d.merge(s, on=["source", "target"])
m["abs_delta_dp"], m["abs_delta_eo"] = m.delta_dp.abs(), m.delta_eo.abs()
rows = []
for model in MODEL_NAMES:
    x = m[m.model == model].sort_values(["source", "target"]).reset_index(drop=True)
    for gap in ("abs_delta_dp", "abs_delta_eo"):
        for meas in ("cov_shift", "base_rate_shift", "yx_shift"):
            rows.append({"model": model, "gap": gap, "shift": meas, **corr(x, MAIN_STATES, meas, gap)})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(config.RESULTS_DIR, "abs_delta_correlations.csv"), index=False)
print(out[["model", "gap", "shift", "rho", "ci_low", "ci_high", "predictive"]].round(2).to_string())
