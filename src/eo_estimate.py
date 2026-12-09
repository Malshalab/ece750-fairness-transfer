"""Phase 7: label-free estimators of the change in EO gap (pre-registered in NOTES.md).

For model m trained in source S, with decisions yhat and the SOURCE baseline's
predicted probabilities p on a test set, treat p as a stand-in for the unknown
labels:
    TPR_g ~ sum(p * yhat) / sum(p)            within group g
    FPR_g ~ sum((1 - p) * yhat) / sum(1 - p)
    EO_hat = max(|TPR_M - TPR_F|, |FPR_M - FPR_F|)

  E1 eo_est_shift     EO_hat(T test) - EO_hat(S test). No labels used.
  E2 eo_est_shift_br  Same, after shifting p on the logit scale within each
                      group so its mean equals that group's true base rate in
                      the state concerned. Uses only aggregate base rates.

Usage:
  python -m src.eo_estimate --year 2019 --states next10     (H1, fresh)
  python -m src.eo_estimate --year 2019 --states main       (H2)
  python -m src.eo_estimate --year 2018 --states main
  python -m src.eo_estimate --year 2018 --states next10
  python -m src.eo_estimate --summary
Requires the matching `python -m src.confirm run ...` first (models and deltas).
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

import config
from src.confirm import (MODEL_NAMES, OUT_DIR, STATE_SETS, corr, run_dir, set_run)
from src.data import get_split
from src.models import get_model, predict

GROUPS = (1, 2)
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def match_base_rate(p, rate):
    """Shift p on the logit scale so that its mean equals `rate`."""
    z = logit(p)
    f = lambda d: (1 / (1 + np.exp(-(z + d)))).mean() - rate
    d = brentq(f, -20, 20)
    return 1 / (1 + np.exp(-(z + d)))


def eo_hat(p, yhat, a):
    tpr, fpr = {}, {}
    for g in GROUPS:
        m = a == g
        tpr[g] = (p[m] * yhat[m]).sum() / p[m].sum()
        fpr[g] = ((1 - p[m]) * yhat[m]).sum() / (1 - p[m]).sum()
    return max(abs(tpr[1] - tpr[2]), abs(fpr[1] - fpr[2]))


def compute(year, states_key, seed=0):
    out_path = os.path.join(run_dir(year, states_key, seed), "eo_estimators.csv")
    if os.path.exists(out_path):
        print(f"skip {out_path}")
        return
    states = STATE_SETS[states_key]
    set_run(year, states, seed)
    splits = {s: get_split(s) for s in states}
    rates = {s: {g: splits[s].y_test[splits[s].a_test == g].mean() for g in GROUPS}
             for s in states}

    est = {}   # (source, target, model) -> (EO_hat raw, EO_hat base-rate adjusted)
    for s in states:
        base = get_model(s, "baseline", splits[s])
        models = {m: get_model(s, m, splits[s]) for m in MODEL_NAMES}
        for t in states:
            sp = splits[t]
            p = base.predict_proba(sp.X_test)[:, 1]
            p_br = p.copy()
            for g in GROUPS:
                m_g = sp.a_test == g
                p_br[m_g] = match_base_rate(p[m_g], rates[t][g])
            for name, model in models.items():
                yhat = np.asarray(predict(model, sp.X_test, sp.a_test)).astype(float)
                est[(s, t, name)] = (eo_hat(p, yhat, sp.a_test), eo_hat(p_br, yhat, sp.a_test))
        print(f"  {s} done", flush=True)

    rows = []
    for (s, t, name), (raw, br) in est.items():
        if s == t:
            continue
        own_raw, own_br = est[(s, s, name)]
        rows.append({"source": s, "target": t, "model": name,
                     "eo_est_shift": raw - own_raw, "eo_est_shift_br": br - own_br})
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"wrote {out_path}")


def summary():
    sets = {"H1_2019_next10 (fresh)": (2019, "next10"), "H2_2019_main": (2019, "main"),
            "2018_main": (2018, "main"), "2018_next10": (2018, "next10")}
    rows = []
    for label, (year, sk) in sets.items():
        d = pd.read_csv(os.path.join(run_dir(year, sk, 0), "deltas.csv"))
        e = pd.read_csv(os.path.join(run_dir(year, sk, 0), "eo_estimators.csv"))
        d = d.merge(e, on=["source", "target", "model"], validate="one_to_one")
        for model in MODEL_NAMES:
            dm = d[d.model == model].sort_values(["source", "target"]).reset_index(drop=True)
            for meas in ("eo_est_shift", "eo_est_shift_br"):
                for gap in ("delta_eo", "delta_dp"):
                    r = corr(dm, STATE_SETS[sk], meas, gap)
                    rows.append({"data": label, "measure": meas, "gap": gap, "model": model, **r})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "eo_estimator_correlations.csv"), index=False)
    out["cell"] = out.apply(lambda r: f"{r.rho:+.2f} [{r.ci_low:+.2f},{r.ci_high:+.2f}]"
                            + (" *" if r.predictive else " +" if r.ci_excludes_0 else ""), axis=1)
    pd.set_option("display.width", 220)
    for (label, gap), g in out.groupby(["data", "gap"], sort=False):
        print(f"\n=== {label}: {gap} ===")
        print(g.pivot(index="measure", columns="model", values="cell")[MODEL_NAMES].to_string())
    v = out[out.gap == "delta_eo"].groupby(["data", "measure"]).predictive.sum()
    print("\nPredictive models (of 4) for delta_eo:\n", v.to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--year", default="2019")
    p.add_argument("--states", default="next10", choices=list(STATE_SETS))
    p.add_argument("--summary", action="store_true")
    args = p.parse_args()
    if args.summary:
        summary()
    else:
        compute(args.year, args.states)
