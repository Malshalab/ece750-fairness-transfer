"""Phase 6: confirmatory checks C1-C4 (pre-registered in NOTES.md before running).

The original pipeline (run_transfer, shift, analyze) is not changed. This
script reuses its functions with different settings and writes only to
results/confirm/.

  C1a  signed_base_rate_shift out of sample: ACS 2019, same 15 states, seed 0
  C1b  signed_base_rate_shift out of sample: ACS 2018, next 10 states, seed 0
  C2   seeds 0-4 on the main 2018 study (seed 0 must reproduce deltas.csv)
  C3   label-free pred_base_rate_shift vs delta_eo (2018, seed 0)
  C4   temporal transfer: 2018 models tested on the same state's 2019 data
  C5   label-free pred_base_rate_shift vs delta_eo, out of sample (C1a, C1b, C2)
  C6   pass-through slope of delta_dp on signed_base_rate_shift (descriptive)
  R    repeatability of delta across seeds and years (descriptive, post hoc):
       python -m src.confirm reliability

Usage (from the project root):
  python -m src.confirm run --year 2018 --states main --seed 0
  python -m src.confirm run --year 2019 --states main --seed 0
  python -m src.confirm run --year 2018 --states next10 --seed 0
  python -m src.confirm run --year 2018 --states main --seed 1     (... to 4)
  python -m src.confirm temporal
  python -m src.confirm summarize
Each run is skipped if its output files already exist.
"""

import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import config
from src.analyze import N_BOOT, bootstrap_row_indices
from src.data import get_split, load_state
from src.models import MODEL_NAMES, evaluate, get_model

MAIN_STATES = list(config.STATES)
NEXT10_STATES = ["TN", "IN", "MO", "MD", "WI", "CO", "MN", "SC", "AL", "LA"]
STATE_SETS = {"main": MAIN_STATES, "next10": NEXT10_STATES}
OUT_DIR = os.path.join(config.RESULTS_DIR, "confirm")
GROUPS = (1, 2)


def set_run(year, states, seed):
    config.SURVEY_YEAR = str(year)
    config.STATES = list(states)
    config.SEED = int(seed)


def run_dir(year, states_key, seed):
    return os.path.join(OUT_DIR, f"{year}_{states_key}_s{seed}")


# ---------------------------------------------------------------- one run

def run(year, states_key, seed):
    """Transfer matrix + the seed-dependent shift measures for one setting."""
    out = run_dir(year, states_key, seed)
    if os.path.exists(os.path.join(out, "shift.csv")):
        print(f"skip {out} (already done)")
        return
    os.makedirs(out, exist_ok=True)
    states = STATE_SETS[states_key]
    set_run(year, states, seed)
    t0 = time.time()

    splits = {s: get_split(s) for s in states}
    print(f"[{out}] loaded {len(states)} states in {time.time() - t0:.0f}s", flush=True)

    rows = []
    for source in states:
        for name in MODEL_NAMES:
            model = get_model(source, name, splits[source])
            for target in states:
                t = splits[target]
                row = {"source": source, "target": target, "model": name}
                row.update(evaluate(model, t.X_test, t.y_test, t.a_test))
                rows.append(row)
        print(f"  {source} done ({time.time() - t0:.0f}s)", flush=True)
    transfer = pd.DataFrame(rows)
    transfer.to_csv(os.path.join(out, "transfer.csv"), index=False)
    deltas_from_transfer(transfer).to_csv(os.path.join(out, "deltas.csv"), index=False)

    # Shift measures that depend on the split or on the models.
    rates = {s: {g: splits[s].y_test[splits[s].a_test == g].mean() for g in GROUPS}
             for s in states}
    baseline = {s: get_model(s, "baseline", splits[s]) for s in states}
    # Source baseline's predicted-probability gap (M - F) on each state's test set.
    prob = {(s, t): baseline[s].predict_proba(splits[t].X_test)[:, 1]
            for s in states for t in states}

    def pred_gap(s, t):
        p, a = prob[(s, t)], splits[t].a_test
        return p[a == 1].mean() - p[a == 2].mean()

    srows = []
    for s in states:
        for t in states:
            if s == t:
                continue
            signed = (rates[t][1] - rates[t][2]) - (rates[s][1] - rates[s][2])
            srows.append({
                "source": s, "target": t,
                "base_rate_shift": abs(signed),
                "signed_base_rate_shift": signed,
                "yx_shift": np.mean(np.abs(prob[(s, t)] - prob[(t, t)])),
                "pred_base_rate_shift": pred_gap(s, t) - pred_gap(s, s),
            })
    pd.DataFrame(srows).to_csv(os.path.join(out, "shift.csv"), index=False)
    print(f"[{out}] finished in {time.time() - t0:.0f}s", flush=True)


def deltas_from_transfer(df):
    own = (df[df.source == df.target][["source", "model", "dp_gap", "eo_gap"]]
           .rename(columns={"dp_gap": "dp_source", "eo_gap": "eo_source"}))
    pairs = df[df.source != df.target].merge(own, on=["source", "model"])
    pairs["delta_dp"] = pairs["dp_gap"] - pairs["dp_source"]
    pairs["delta_eo"] = pairs["eo_gap"] - pairs["eo_source"]
    return pairs[["source", "target", "model", "dp_source", "dp_gap", "delta_dp",
                  "eo_source", "eo_gap", "delta_eo"]]


# ---------------------------------------------------------------- C4 temporal

def temporal():
    """2018 seed-0 models on the same state's full 2019 sample (all new people)."""
    path = os.path.join(OUT_DIR, "temporal.csv")
    if os.path.exists(path):
        print(f"skip {path}")
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for state in MAIN_STATES:
        set_run(2018, MAIN_STATES, 0)
        split = get_split(state)
        models = {name: get_model(state, name, split) for name in MODEL_NAMES}
        home = {name: evaluate(m, split.X_test, split.y_test, split.a_test)
                for name, m in models.items()}
        set_run(2019, MAIN_STATES, 0)
        X, y, a = load_state(state)
        for name, m in models.items():
            new = evaluate(m, X, y, a)
            rows.append({"state": state, "model": name,
                         "acc_2018": home[name]["accuracy"], "acc_2019": new["accuracy"],
                         "dp_2018": home[name]["dp_gap"], "dp_2019": new["dp_gap"],
                         "eo_2018": home[name]["eo_gap"], "eo_2019": new["eo_gap"],
                         "delta_dp": new["dp_gap"] - home[name]["dp_gap"],
                         "delta_eo": new["eo_gap"] - home[name]["eo_gap"],
                         "n_2019": len(y)})
        print(f"  temporal {state} done", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)


# ---------------------------------------------------------------- analysis

def corr(d, states, shift, gap, seed=0):
    """Spearman rho with the same state-bootstrap CI as src/analyze.py."""
    config.STATES = list(states)
    rng = np.random.default_rng(seed)
    pairs = d[["source", "target"]].reset_index(drop=True)
    x, y = d[shift].to_numpy(), d[gap].to_numpy()
    rho = spearmanr(x, y).statistic
    boot = []
    for _ in range(N_BOOT):
        idx = bootstrap_row_indices(pairs, rng)
        boot.append(spearmanr(x[idx], y[idx]).statistic)
    boot = np.array(boot)
    lo, hi = np.percentile(boot[~np.isnan(boot)], [2.5, 97.5])
    excl = lo > 0 or hi < 0
    return {"rho": rho, "ci_low": lo, "ci_high": hi, "ci_excludes_0": excl,
            "predictive": bool(rho >= 0.5 and excl)}


def slope(d, states, x_col, y_col, seed=0):
    """OLS slope and R^2 of y on x, with a state-bootstrap 95% CI for the slope."""
    config.STATES = list(states)
    rng = np.random.default_rng(seed)
    pairs = d[["source", "target"]].reset_index(drop=True)
    x, y = d[x_col].to_numpy(), d[y_col].to_numpy()
    b, a0 = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    boot = []
    for _ in range(N_BOOT):
        idx = bootstrap_row_indices(pairs, rng)
        if len(idx) > 2 and np.ptp(x[idx]) > 0:
            boot.append(np.polyfit(x[idx], y[idx], 1)[0])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"slope": b, "ci_low": lo, "ci_high": hi, "r2": r2}


def load_run(year, states_key, seed):
    out = run_dir(year, states_key, seed)
    deltas = pd.read_csv(os.path.join(out, "deltas.csv"))
    shift = pd.read_csv(os.path.join(out, "shift.csv"))
    return deltas.merge(shift, on=["source", "target"], validate="many_to_one")


def corr_table(data, states, shifts, gaps=("delta_dp", "delta_eo")):
    rows = []
    for model in MODEL_NAMES:
        d = data[data.model == model].sort_values(["source", "target"]).reset_index(drop=True)
        for gap in gaps:
            for shift in shifts:
                r = corr(d, states, shift, gap)
                rows.append({"model": model, "gap": gap, "shift": shift, **r})
    return pd.DataFrame(rows)


def summarize():
    os.makedirs(OUT_DIR, exist_ok=True)
    tables = []

    # Seed-0 reproduction check against the original pipeline.
    orig = pd.read_csv(os.path.join(config.RESULTS_DIR, "deltas.csv"))
    s0 = pd.read_csv(os.path.join(run_dir(2018, "main", 0), "deltas.csv"))
    m = orig.merge(s0, on=["source", "target", "model"], suffixes=("_o", "_n"))
    max_diff = max((m.delta_dp_o - m.delta_dp_n).abs().max(),
                   (m.delta_eo_o - m.delta_eo_n).abs().max())
    print(f"Seed-0 reproduction: {len(m)} rows matched, max |difference| = {max_diff:.2e}")

    # C1a / C1b: signed measure out of sample.
    for key, (year, sk) in {"C1a_2019_main": (2019, "main"),
                            "C1b_2018_next10": (2018, "next10")}.items():
        data = load_run(year, sk, 0)
        t = corr_table(data, STATE_SETS[sk],
                       ["signed_base_rate_shift", "base_rate_shift", "yx_shift",
                        "pred_base_rate_shift"])
        t.insert(0, "check", key)
        tables.append(t)

    # C3: label-free measure (2018, seed 0).
    data0 = load_run(2018, "main", 0)
    t = corr_table(data0, MAIN_STATES, ["pred_base_rate_shift"])
    t.insert(0, "check", "C3_2018_main_s0")
    tables.append(t)

    # C2: per-seed and seed-averaged.
    cov = pd.read_csv(os.path.join(config.RESULTS_DIR, "shift.csv"))[["source", "target", "cov_shift"]]
    seeds = [s for s in range(5) if os.path.exists(os.path.join(run_dir(2018, "main", s), "shift.csv"))]
    per_seed = []
    for s in seeds:
        d = load_run(2018, "main", s).merge(cov, on=["source", "target"])
        t = corr_table(d, MAIN_STATES,
                       ["cov_shift", "base_rate_shift", "yx_shift", "signed_base_rate_shift"])
        t.insert(0, "check", f"C2_seed{s}")
        tables.append(t)
        per_seed.append(d.assign(seed=s))
    allseeds = pd.concat(per_seed)
    num = ["delta_dp", "delta_eo", "base_rate_shift", "signed_base_rate_shift",
           "yx_shift", "pred_base_rate_shift"]
    avg = (allseeds.groupby(["source", "target", "model"])[num].mean().reset_index()
           .merge(cov, on=["source", "target"]))
    t = corr_table(avg, MAIN_STATES,
                   ["cov_shift", "base_rate_shift", "yx_shift", "signed_base_rate_shift",
                    "pred_base_rate_shift"])
    t.insert(0, "check", "C2_seed_mean")
    tables.append(t)
    seed_stats = (allseeds.groupby(["model", "seed"])[["delta_dp", "delta_eo"]].mean()
                  .groupby("model").agg(["mean", "std"]))
    seed_stats.to_csv(os.path.join(OUT_DIR, "seed_delta_means.csv"))

    out = pd.concat(tables, ignore_index=True)
    out.to_csv(os.path.join(OUT_DIR, "correlations.csv"), index=False)

    # C6: pass-through slope of delta_dp on signed_base_rate_shift.
    srows = []
    for label, d in (("2018_s0", data0), ("2018_seed_mean", avg)):
        for model in MODEL_NAMES:
            dm = d[d.model == model].sort_values(["source", "target"]).reset_index(drop=True)
            srows.append({"data": label, "model": model,
                          **slope(dm, MAIN_STATES, "signed_base_rate_shift", "delta_dp")})
    slopes = pd.DataFrame(srows)
    slopes.to_csv(os.path.join(OUT_DIR, "passthrough_slopes.csv"), index=False)

    # C4: temporal vs cross-state.
    temp = pd.read_csv(os.path.join(OUT_DIR, "temporal.csv"))
    rows = []
    for model in MODEL_NAMES:
        tm, cs = temp[temp.model == model], data0[data0.model == model]
        rows.append({"model": model,
                     "temporal_median_abs_dp": tm.delta_dp.abs().median(),
                     "cross_median_abs_dp": cs.delta_dp.abs().median(),
                     "temporal_median_abs_eo": tm.delta_eo.abs().median(),
                     "cross_median_abs_eo": cs.delta_eo.abs().median(),
                     "temporal_mean_dp": tm.delta_dp.mean(), "temporal_mean_eo": tm.delta_eo.mean(),
                     "temporal_acc_drop": (tm.acc_2018 - tm.acc_2019).mean()})
    c4 = pd.DataFrame(rows)
    c4["smaller_dp"] = c4.temporal_median_abs_dp < c4.cross_median_abs_dp
    c4["smaller_eo"] = c4.temporal_median_abs_eo < c4.cross_median_abs_eo
    c4.to_csv(os.path.join(OUT_DIR, "temporal_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    fmt = lambda r: f"{r.rho:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]" + (" *" if r.predictive else " +" if r.ci_excludes_0 else "")
    out["cell"] = out.apply(fmt, axis=1)
    for check, g in out.groupby("check", sort=False):
        print(f"\n=== {check} ===")
        print(g.pivot_table(index=["gap", "shift"], columns="model", values="cell",
                            aggfunc="first")[MODEL_NAMES].to_string())
    print("\n=== C2 mean delta per model across seeds (mean, SD over seeds) ===")
    print(seed_stats.round(4).to_string())
    print("\n=== C6 pass-through slope (delta_dp on signed_base_rate_shift) ===")
    print(slopes.round(3).to_string())
    print("\n=== C4 temporal vs cross-state ===")
    print(c4.round(4).to_string())


def reliability():
    """How repeatable is each pair's delta? Spearman between seeds (same pairs,
    different split/subsample/model seed) and between 2018 and 2019 (different
    people). Low repeatability would mean delta is mostly noise."""
    from itertools import combinations
    runs = {s: pd.read_csv(os.path.join(run_dir(2018, "main", s), "deltas.csv")) for s in range(5)}
    y19 = pd.read_csv(os.path.join(run_dir(2019, "main", 0), "deltas.csv"))
    rows = []
    for gap in ("delta_dp", "delta_eo"):
        for model in MODEL_NAMES:
            def col(df):
                return df[df.model == model].set_index(["source", "target"])[gap]
            def rho(a, b):
                j = pd.concat([col(a), col(b)], axis=1).dropna()
                return spearmanr(j.iloc[:, 0], j.iloc[:, 1]).statistic
            seed_r = [rho(runs[i], runs[j]) for i, j in combinations(range(5), 2)]
            rows.append({"gap": gap, "model": model,
                         "seed_to_seed_mean": np.mean(seed_r),
                         "seed_to_seed_min": np.min(seed_r), "seed_to_seed_max": np.max(seed_r),
                         "rho_2018_vs_2019": rho(runs[0], y19)})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "repeatability.csv"), index=False)
    print(out.round(2).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--year", default="2018")
    r.add_argument("--states", default="main", choices=list(STATE_SETS))
    r.add_argument("--seed", type=int, default=0)
    sub.add_parser("temporal")
    sub.add_parser("summarize")
    sub.add_parser("reliability")
    args = p.parse_args()
    if args.cmd == "run":
        run(args.year, args.states, args.seed)
    elif args.cmd == "temporal":
        temporal()
    elif args.cmd == "reliability":
        reliability()
    else:
        summarize()
