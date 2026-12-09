"""Training, caching and evaluating the four models.

All four use the same LightGBM configuration (make_lgbm):
  baseline   plain LightGBM, no fairness fix
  reweigh    LightGBM trained with Kamiran & Calders sample weights (pre-processing)
  expgrad    fairlearn ExponentiatedGradient with EqualizedOdds (in-training)
  threshold  fairlearn ThresholdOptimizer on the fitted baseline (post-processing)
"""

import os

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from fairlearn.metrics import (demographic_parity_difference,
                               equalized_odds_difference)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import EqualizedOdds, ExponentiatedGradient
from sklearn.metrics import accuracy_score

import config

MODEL_NAMES = ["baseline", "reweigh", "expgrad", "threshold"]


def make_lgbm():
    """The single LightGBM configuration used everywhere in the project.

    n_estimators=100 as specified; everything else is the LightGBM default.
    random_state fixes the seed; verbose=-1 only silences log output.
    """
    return LGBMClassifier(n_estimators=100, random_state=config.SEED, verbose=-1)


def reweighing_weights(a, y):
    """Kamiran & Calders (2012) weights: w(a, y) = P(A=a) P(Y=y) / P(A=a, Y=y).

    Each (sex, label) cell gets the weight that would make sex and label
    independent in the weighted training data. Computed on the data passed in
    (the source state's training rows).
    """
    w = np.empty(len(y), dtype=float)
    for group in np.unique(a):
        for label in (0, 1):
            cell = (a == group) & (y == label)
            p_a = np.mean(a == group)
            p_y = np.mean(y == label)
            p_ay = np.mean(cell)
            w[cell] = p_a * p_y / p_ay
    return w


# ---- one trainer per model; each takes (state, split) and returns a fitted model

def train_baseline(state, split):
    model = make_lgbm()
    model.fit(split.X_train, split.y_train)
    return model


def train_reweigh(state, split):
    model = make_lgbm()
    weights = reweighing_weights(split.a_train, split.y_train)
    model.fit(split.X_train, split.y_train, sample_weight=weights)
    return model


def train_expgrad(state, split):
    # fairlearn defaults otherwise: eps=0.01, max_iter=50.
    model = ExponentiatedGradient(make_lgbm(), constraints=EqualizedOdds())
    model.fit(split.X_train, split.y_train, sensitive_features=split.a_train)
    return model


def train_threshold(state, split):
    # Post-processing: reuse the cached baseline and pick group-specific
    # thresholds on the same source training rows.
    baseline = get_model(state, "baseline", split)
    model = ThresholdOptimizer(estimator=baseline,
                               constraints="equalized_odds",
                               prefit=True,
                               predict_method="predict_proba")
    model.fit(split.X_train, split.y_train, sensitive_features=split.a_train)
    return model


TRAINERS = {
    "baseline": train_baseline,
    "reweigh": train_reweigh,
    "expgrad": train_expgrad,
    "threshold": train_threshold,
}


# ---- caching

def model_path(state, name):
    # The protected attribute, N_TRAIN and SEED are in the file name, so
    # changing any of them retrains instead of loading a stale model.
    fname = f"{state}_{name}_{config.PROTECTED}_n{config.N_TRAIN}_s{config.SEED}.joblib"
    if config.SURVEY_YEAR != "2018":   # other years (Phase 6) get their own models
        fname = fname.replace(".joblib", f"_y{config.SURVEY_YEAR}.joblib")
    return os.path.join(config.MODEL_DIR, fname)


def get_model(state, name, split):
    """Load the model from disk if cached, otherwise train it and save it."""
    path = model_path(state, name)
    if os.path.exists(path):
        return joblib.load(path)
    model = TRAINERS[name](state, split)
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump(model, path)
    return model


# ---- prediction and metrics

def predict(model, X, a):
    """Hard 0/1 predictions.

    expgrad and threshold are randomized classifiers, so they get a fixed
    random_state. ThresholdOptimizer also needs the group of each row.
    """
    if isinstance(model, ThresholdOptimizer):
        return model.predict(X, sensitive_features=a, random_state=config.SEED)
    if isinstance(model, ExponentiatedGradient):
        return model.predict(X, random_state=config.SEED)
    return model.predict(X)


def evaluate(model, X, y, a):
    """Accuracy, demographic parity gap and equalized odds gap.

    Both gaps come from fairlearn. equalized_odds_difference is the larger of
    the TPR gap and the FPR gap between the two groups (fairlearn's default).
    """
    y_pred = predict(model, X, a)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "dp_gap": demographic_parity_difference(y, y_pred, sensitive_features=a),
        "eo_gap": equalized_odds_difference(y, y_pred, sensitive_features=a),
        "n_target": len(y),
    }
