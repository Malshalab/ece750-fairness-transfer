"""Phase 3b: how different is each pair of states? Eight shift measures, plus one post-hoc measure.

Every measure is computed on the states' TEST splits, for every ordered pair
(source, target) with source != target. Each kind of shift is measured two
ways; the first one listed is the main measure from the project spec.

Covariate shift: do the two states contain different kinds of people?
  cov_shift        Within each protected group, train a LightGBM to tell source
                   rows from target rows; record the 5-fold cross-validated ROC
                   AUC (0.5 = indistinguishable, 1 = perfectly separable).
                   Mean over the two groups.
  cov_shift_tvd    Within each protected group, the total variation distance
                   between the two states' distributions of each feature
                   (0 = identical, 1 = no overlap), averaged over features.
                   Mean over the two groups. Looks at one feature at a time,
                   while the classifier also sees combinations of features.
  cov_shift_nopobp, cov_shift_tvd_nopobp
                   The same two measures without the place-of-birth feature
                   (POBP). POBP mostly records "born in this state", so it lets
                   the classifier separate almost any two states; these
                   versions measure differences in the rest of the profile.

Base-rate (label) shift: do the groups' high-income rates differ?
  base_rate_shift  |(p_t,1 - p_t,2) - (p_s,1 - p_s,2)|: how much the gap in
                   P(Y=1) between the two groups changes.
  label_shift      Mean over groups of |p_t,g - p_s,g|: how far each group's
                   P(Y=1) moves, whether or not the gap changes.
  signed_base_rate_shift
                   (p_t,1 - p_t,2) - (p_s,1 - p_s,2): base_rate_shift without
                   the absolute value, so it has a direction (> 0 = the target
                   state's group gap in P(Y=1) is larger). POST-HOC: added
                   after Phase 4 showed the gap changes are directional while
                   every other measure is symmetric.

Y|X shift: does the same profile map to income differently?
  yx_shift         On the target's test split, mean |p_source(x) - p_target(x)|,
                   using the two states' baseline models (probabilities).
  yx_disagree      On the target's test split, the fraction of people whose
                   0/1 prediction differs between the two baseline models.

Output: shift.csv in config.results_dir().
Usage:  python -m src.shift      (run src.run_transfer first: it trains the
                                  baseline models that yx_shift reuses)
"""

import os
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tqdm import tqdm

import config
from src.data import get_split
from src.models import get_model, make_lgbm

GROUPS = (1, 2)


def domain_auc(X_s, X_t):
    """Cross-validated ROC AUC of a classifier telling source rows (0) from target rows (1)."""
    X = pd.concat([X_s, X_t], ignore_index=True)
    d = np.r_[np.zeros(len(X_s)), np.ones(len(X_t))]
    cv = StratifiedKFold(config.SHIFT_CV_FOLDS, shuffle=True, random_state=config.SEED)
    return cross_val_score(make_lgbm(), X, d, cv=cv, scoring="roc_auc").mean()


def mean_tvd(X_s, X_t):
    """Average over features of 0.5 * sum_v |P_s(v) - P_t(v)|.

    All ACSIncome features are integer codes or whole numbers (age, hours),
    so each feature's distribution is just the share of rows at each value.
    A feature that has the same single value in both samples (e.g. SEX inside
    one sex group) carries no information and is skipped.
    """
    tvds = []
    for col in X_s.columns:
        p_s = X_s[col].value_counts(normalize=True)
        p_t = X_t[col].value_counts(normalize=True)
        if len(p_s) == 1 and len(p_t) == 1 and p_s.index[0] == p_t.index[0]:
            continue
        tvds.append(0.5 * p_s.subtract(p_t, fill_value=0).abs().sum())
    return float(np.mean(tvds))


def group_rows(split, g):
    return split.X_test[split.a_test == g]


def covariate_measures(splits, n_tvd):
    """The four covariate measures for every unordered pair (all symmetric)."""
    out = {}
    pairs = list(combinations(range(len(config.STATES)), 2))
    for i, j in tqdm(pairs, desc="covariate shift"):
        s, t = config.STATES[i], config.STATES[j]
        rng = np.random.default_rng([config.SEED, i, j])  # one fixed stream per pair
        aucs, aucs_np, tvds, tvds_np, ns = [], [], [], [], []
        for g in GROUPS:
            X_s, X_t = group_rows(splits[s], g), group_rows(splits[t], g)
            # Balanced sample: the same number of rows from each state.
            n = min(config.SHIFT_SAMPLE, len(X_s), len(X_t))
            X_s = X_s.iloc[rng.choice(len(X_s), n, replace=False)]
            X_t = X_t.iloc[rng.choice(len(X_t), n, replace=False)]
            # Same samples with and without POBP, so the two versions differ
            # only in that one feature.
            aucs.append(domain_auc(X_s, X_t))
            aucs_np.append(domain_auc(X_s.drop(columns="POBP"), X_t.drop(columns="POBP")))
            # TVD is inflated by small samples, so every pair uses the same
            # sample size n_tvd (the first n_tvd rows of the random draw).
            T_s, T_t = X_s.iloc[:n_tvd], X_t.iloc[:n_tvd]
            tvds.append(mean_tvd(T_s, T_t))
            tvds_np.append(mean_tvd(T_s.drop(columns="POBP"), T_t.drop(columns="POBP")))
            ns.append(n)
        out[(s, t)] = out[(t, s)] = {
            "cov_shift": np.mean(aucs), "cov_shift_tvd": np.mean(tvds),
            "cov_shift_nopobp": np.mean(aucs_np), "cov_shift_tvd_nopobp": np.mean(tvds_np),
            "cov_auc_g1": aucs[0], "cov_auc_g2": aucs[1], "cov_n_min": min(ns)}
    return out


def base_rates(split):
    """P(Y=1 | group) on a state's test split."""
    return {g: split.y_test[split.a_test == g].mean() for g in GROUPS}


def compute_shift():
    splits = {s: get_split(s) for s in tqdm(config.STATES, desc="loading states")}

    # Fixed TVD sample size: the smallest group in any state's test split, capped.
    n_tvd = min(config.SHIFT_SAMPLE,
                min((sp.a_test == g).sum() for sp in splits.values() for g in GROUPS))
    print(f"TVD sample size per group per state: {n_tvd}")

    cov = covariate_measures(splits, n_tvd)
    rates = {s: base_rates(splits[s]) for s in config.STATES}

    # Baseline models (cached by run_transfer) for the Y|X measures.
    baseline = {s: get_model(s, "baseline", splits[s]) for s in config.STATES}

    rows = []
    for s in config.STATES:
        for t in config.STATES:
            if s == t:
                continue
            p_s, p_t = rates[s], rates[t]
            X_t = splits[t].X_test
            prob_s = baseline[s].predict_proba(X_t)[:, 1]
            prob_t = baseline[t].predict_proba(X_t)[:, 1]
            row = {"source": s, "target": t}
            row.update(cov[(s, t)])
            row["signed_base_rate_shift"] = (p_t[1] - p_t[2]) - (p_s[1] - p_s[2])
            row["base_rate_shift"] = abs(row["signed_base_rate_shift"])
            row["label_shift"] = np.mean([abs(p_t[g] - p_s[g]) for g in GROUPS])
            row["yx_shift"] = np.mean(np.abs(prob_s - prob_t))
            row["yx_disagree"] = np.mean((prob_s >= 0.5) != (prob_t >= 0.5))
            rows.append(row)

    cols = ["source", "target",
            "cov_shift", "cov_shift_tvd",
            "cov_shift_nopobp", "cov_shift_tvd_nopobp",
            "base_rate_shift", "label_shift",
            "yx_shift", "yx_disagree",
            "signed_base_rate_shift",
            "cov_auc_g1", "cov_auc_g2", "cov_n_min"]
    out = pd.DataFrame(rows)[cols]
    path = os.path.join(config.results_dir(), "shift.csv")
    out.to_csv(path, index=False)
    print(f"Wrote {len(out)} rows to {path}")


if __name__ == "__main__":
    compute_shift()
