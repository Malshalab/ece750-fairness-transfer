"""Phase 4: which shift measures predict a fairness gap getting worse?

For every model x gap change (delta_dp, delta_eo) x shift measure, compute the
Spearman rank correlation (rho) over the 210 ordered state pairs.

Confidence intervals: bootstrap over STATES, not over pairs, because pairs
that share a state are not independent. Each of 1,000 rounds:
  1. draw 15 states from the state list with replacement;
  2. keep every pair (source, target) whose source and target were both drawn,
     counting duplicates: a pair appears count(source) x count(target) times;
  3. recompute rho on those rows.
The 95% CI is the 2.5th-97.5th percentile of the 1,000 rhos. All
combinations use the same 1,000 resamples.

A combination is flagged "predictive" when rho >= 0.5 and the CI excludes 0.
This is EXPLORATORY: many tests, no multiple-comparison correction.

Measure sets: "primary" = the spec's three measures; "secondary" = robustness
measures added at the student's request before any analysis; "posthoc" =
signed_base_rate_shift, added AFTER the Phase 4 results were seen. Results for
it must be reported as post-hoc.

Output: correlations.csv in config.results_dir().
Usage:  python -m src.analyze
"""

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from src.models import MODEL_NAMES

N_BOOT = 1_000
GAPS = ["delta_dp", "delta_eo"]
PRIMARY_SHIFTS = ["cov_shift", "base_rate_shift", "yx_shift"]           # from the spec
SECONDARY_SHIFTS = ["cov_shift_nopobp", "cov_shift_tvd", "cov_shift_tvd_nopobp",
                    "label_shift", "yx_disagree"]                       # robustness
POSTHOC_SHIFTS = ["signed_base_rate_shift"]   # added AFTER seeing the Phase 4 results
SHIFTS = PRIMARY_SHIFTS + SECONDARY_SHIFTS + POSTHOC_SHIFTS


def measure_set(shift):
    if shift in PRIMARY_SHIFTS:
        return "primary"
    if shift in SECONDARY_SHIFTS:
        return "secondary"
    return "posthoc"


def load_pairs():
    """One row per (source, target, model) with both gap changes and all shift measures."""
    rdir = config.results_dir()
    deltas = pd.read_csv(os.path.join(rdir, "deltas.csv"))
    shift = pd.read_csv(os.path.join(rdir, "shift.csv"))
    return deltas.merge(shift, on=["source", "target"], validate="many_to_one")


def bootstrap_row_indices(pairs, rng):
    """Row indices for one bootstrap round (a row repeats once per duplicate)."""
    drawn = rng.choice(config.STATES, size=len(config.STATES), replace=True)
    counts = pd.Series(drawn).value_counts()
    weight = (pairs["source"].map(counts).fillna(0)
              * pairs["target"].map(counts).fillna(0)).astype(int).to_numpy()
    return np.repeat(np.arange(len(pairs)), weight)


def analyze():
    data = load_pairs()
    rng = np.random.default_rng(config.SEED)

    # The same state resamples for every combination. Every model has the same
    # 210 pairs in the same order, so one set of indices fits all models.
    base_pairs = data[data.model == MODEL_NAMES[0]].reset_index(drop=True)[["source", "target"]]
    boot = [bootstrap_row_indices(base_pairs, rng) for _ in range(N_BOOT)]

    rows = []
    for model in MODEL_NAMES:
        d = data[data.model == model].reset_index(drop=True)
        assert d[["source", "target"]].equals(base_pairs)
        for gap in GAPS:
            for shift in SHIFTS:
                x, y = d[shift].to_numpy(), d[gap].to_numpy()
                rho = spearmanr(x, y).statistic
                boot_rho = np.array([spearmanr(x[i], y[i]).statistic for i in boot])
                boot_rho = boot_rho[~np.isnan(boot_rho)]
                lo, hi = np.percentile(boot_rho, [2.5, 97.5])
                rows.append({
                    "model": model, "gap": gap, "shift": shift,
                    "measure_set": measure_set(shift),
                    "rho": rho, "ci_low": lo, "ci_high": hi,
                    "ci_excludes_0": (lo > 0) or (hi < 0),
                    "predictive": (rho >= 0.5) and (lo > 0 or hi < 0),
                    "n_pairs": len(d), "n_boot_valid": len(boot_rho),
                })

    out = pd.DataFrame(rows)
    path = os.path.join(config.results_dir(), "correlations.csv")
    out.to_csv(path, index=False)
    print_tables(out)
    print(f"\nWrote {len(out)} rows to {path}")


def print_tables(out):
    """Readable tables: rows = shift measure, columns = model, one table per gap."""
    def cell(r):
        mark = " *" if r.predictive else (" +" if r.ci_excludes_0 else "")
        return f"{r.rho:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]{mark}"

    n_primary = int((out.measure_set == "primary").sum())
    print(f"EXPLORATORY ANALYSIS: {len(out)} correlations ({n_primary} primary), "
          "no correction for multiple tests.")
    print("Cell = Spearman rho [95% state-bootstrap CI].  "
          "* predictive (rho >= 0.5 and CI excludes 0)   + CI excludes 0 but rho < 0.5\n")
    for gap in GAPS:
        for mset, label in (("primary", "PRIMARY (spec)"),
                            ("secondary", "SECONDARY (robustness)"),
                            ("posthoc", "POST-HOC (added after seeing results)")):
            sub = out[(out.gap == gap) & (out.measure_set == mset)].copy()
            sub["cell"] = sub.apply(cell, axis=1)
            table = sub.pivot(index="shift", columns="model", values="cell")
            table = table.loc[[s for s in SHIFTS if s in table.index], MODEL_NAMES]
            print(f"--- {gap}: {label} ---")
            print(table.to_string())
            print()
    flagged = out[out.predictive]
    print(f"Predictive combinations: {len(flagged)} of {len(out)} "
          f"({int((flagged.measure_set == 'primary').sum())} of {n_primary} primary, "
          f"{int((flagged.measure_set == 'posthoc').sum())} post-hoc)")


if __name__ == "__main__":
    analyze()
