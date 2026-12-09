"""Sanity checks run at the end of each phase.

Usage:  python -m src.checks phase1
        python -m src.checks phase2
        python -m src.checks phase3   (after src.run_transfer and src.shift)
"""

import os
import sys
import time

import numpy as np
import pandas as pd

import config
from src.data import get_split
from src.models import MODEL_NAMES, get_model, evaluate, reweighing_weights


def phase1():
    """Train the baseline on CA and evaluate on CA plus 4 other states."""
    source = config.SANITY_SOURCE
    split = get_split(source)
    model = get_model(source, "baseline", split)

    rows = []
    for target in [source] + config.SANITY_TARGETS:
        t = split if target == source else get_split(target)
        row = {"source": source, "target": target}
        row.update(evaluate(model, t.X_test, t.y_test, t.a_test))
        row["pos_rate"] = t.y_test.mean()
        row["frac_group2"] = (t.a_test == 2).mean()
        rows.append(row)

    table = pd.DataFrame(rows)
    os.makedirs(config.results_dir(), exist_ok=True)
    table.to_csv(os.path.join(config.results_dir(), "phase1_sanity.csv"), index=False)
    print(table.to_string(index=False, float_format="%.3f"))


# Which gap each fix is designed to shrink.
TARGET_GAP = {"reweigh": "dp_gap", "expgrad": "eo_gap", "threshold": "eo_gap"}


def phase2():
    """Train all 4 models on CA; check each fix shrinks its gap on CA test."""
    source = config.SANITY_SOURCE
    split = get_split(source)

    w = reweighing_weights(split.a_train, split.y_train)
    print("Reweighing weights per (group, label) cell on", source, "train:")
    for g in (1, 2):
        for lab in (0, 1):
            cell = (split.a_train == g) & (split.y_train == lab)
            print(f"  group={g} y={lab}: n={cell.sum():5d}  weight={w[cell][0]:.3f}")
    print()

    rows = []
    for name in MODEL_NAMES:
        start = time.time()
        model = get_model(source, name, split)
        row = {"model": name}
        row.update(evaluate(model, split.X_test, split.y_test, split.a_test))
        row["seconds"] = time.time() - start
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")

    base = table.loc["baseline"]
    checks = []
    for name, gap in TARGET_GAP.items():
        checks.append(f"{name:9s} targets {gap}: {base[gap]:.3f} -> "
                      f"{table.loc[name, gap]:.3f}  "
                      f"{'REDUCED' if table.loc[name, gap] < base[gap] else 'NOT REDUCED'}")

    table.to_csv(os.path.join(config.results_dir(), "phase2_fixes.csv"))
    print(table.drop(columns="n_target").to_string(float_format="%.3f"))
    print()
    print("\n".join(checks))


SHIFT_COLS = ["cov_shift", "cov_shift_tvd", "cov_shift_nopobp", "cov_shift_tvd_nopobp",
              "base_rate_shift", "label_shift", "yx_shift", "yx_disagree"]
SMALL_CELL = 500   # warn if any (group, label) cell of a test split is smaller


def phase3():
    """Summary statistics and warnings for the transfer and shift results."""
    rdir = config.results_dir()
    deltas = pd.read_csv(os.path.join(rdir, "deltas.csv"))
    shift = pd.read_csv(os.path.join(rdir, "shift.csv"))
    names = config.GROUP_NAMES[config.PROTECTED]
    pd.set_option("display.width", 200)

    # 1. Group sizes in each state's test split.
    rows = []
    for state in config.STATES:
        sp = get_split(state)
        row = {"state": state, "n_test": len(sp.y_test)}
        for g in (1, 2):
            for lab in (0, 1):
                row[f"{names[g]}_y{lab}"] = int(((sp.a_test == g) & (sp.y_test == lab)).sum())
        rows.append(row)
    sizes = pd.DataFrame(rows).set_index("state")
    print("Test-split cell sizes (group x label):")
    print(sizes.to_string())

    # Conservative standard error of a gap between two proportions:
    # sqrt(0.25/n1 + 0.25/n2), using the cells each gap is computed on.
    # DP compares all of group 1 with all of group 2; EO is the worse of the
    # TPR gap (positives only) and FPR gap (negatives only), so use the
    # smaller of those two cell pairs.
    g1, g2 = names[1], names[2]
    n1 = sizes[f"{g1}_y0"] + sizes[f"{g1}_y1"]
    n2 = sizes[f"{g2}_y0"] + sizes[f"{g2}_y1"]
    se_dp = 0.5 * np.sqrt(1 / n1 + 1 / n2)
    se_eo = np.maximum(0.5 * np.sqrt(1 / sizes[f"{g1}_y1"] + 1 / sizes[f"{g2}_y1"]),
                       0.5 * np.sqrt(1 / sizes[f"{g1}_y0"] + 1 / sizes[f"{g2}_y0"]))
    noise = pd.DataFrame({"se_dp_gap": se_dp, "se_eo_gap": se_eo})
    print("\nConservative standard error of each state's gap estimate:")
    print(noise.T.to_string(float_format="%.4f"))

    # 2. Outcome summary per model.
    def summarise(col):
        g = deltas.groupby("model")[col]
        return pd.DataFrame({"mean": g.mean(), "sd": g.std(), "min": g.min(),
                             "median": g.median(), "max": g.max(),
                             "share_worse": g.apply(lambda x: (x > 0).mean())})
    for col in ("delta_dp", "delta_eo"):
        print(f"\n{col} (target gap minus source's own test gap), "
              f"{deltas.groupby('model').size().iloc[0]} pairs per model:")
        print(summarise(col).to_string(float_format="%.3f"))

    # Noise level of a delta = sqrt(se_source^2 + se_target^2).
    se_delta_dp = np.sqrt(se_dp[deltas.source].to_numpy() ** 2 + se_dp[deltas.target].to_numpy() ** 2)
    se_delta_eo = np.sqrt(se_eo[deltas.source].to_numpy() ** 2 + se_eo[deltas.target].to_numpy() ** 2)
    print(f"\nTypical noise in one delta (median conservative SE): "
          f"delta_dp {np.median(se_delta_dp):.3f}, delta_eo {np.median(se_delta_eo):.3f}")

    # 3. Shift measures.
    print("\nShift measures over all ordered pairs:")
    print(shift[SHIFT_COLS].describe().T.to_string(float_format="%.3f"))
    print("\nSpearman correlation between the shift measures:")
    print(shift[SHIFT_COLS].corr(method="spearman").to_string(float_format="%.2f"))

    # 4. Warnings.
    warnings = []
    cells = sizes.drop(columns="n_test")
    small = cells[cells.min(axis=1) < SMALL_CELL]
    if len(small):
        warnings.append(f"{len(small)} state(s) have a (group, label) test cell below "
                        f"{SMALL_CELL}: {list(small.index)}")
    capped = shift[shift.cov_n_min < config.SHIFT_SAMPLE]
    if len(capped):
        states = sorted(set(capped.source) | set(capped.target))
        warnings.append(f"{len(capped)} of {len(shift)} pairs used fewer than "
                        f"{config.SHIFT_SAMPLE} rows per group for cov_shift "
                        f"(smallest: {shift.cov_n_min.min()}); involves {states}")
    below = shift[(shift.cov_auc_g1 < 0.5) | (shift.cov_auc_g2 < 0.5)]
    if len(below):
        warnings.append(f"{len(below)} pairs have a domain-classifier AUC below 0.5 "
                        "in some group (states indistinguishable there)")
    for col, se in (("delta_eo", np.median(se_delta_eo)), ("delta_dp", np.median(se_delta_dp))):
        sd = deltas.groupby("model")[col].std()
        weak = sd[sd < 2 * se]
        if len(weak):
            warnings.append(f"{col}: spread across pairs is less than 2x the typical noise "
                            f"for {list(weak.index)} (sd vs noise {se:.3f}), so "
                            "correlations with shift will be hard to detect")
    if shift[SHIFT_COLS].isna().any().any() or deltas.isna().any().any():
        warnings.append("missing values in shift.csv or deltas.csv")

    print("\nWARNINGS:" if warnings else "\nNo warnings.")
    for w in warnings:
        print(" -", w)


if __name__ == "__main__":
    {"phase1": phase1, "phase2": phase2, "phase3": phase3}[sys.argv[1]]()
