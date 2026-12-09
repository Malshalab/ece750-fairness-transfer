"""Loading ACSIncome data per state and making the train/test split."""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from folktables import ACSDataSource, ACSIncome
from sklearn.model_selection import train_test_split

import config


def load_state(state):
    """Return (X, y, a) for one state.

    X: DataFrame of the 10 ACSIncome features (SEX and RAC1P stay features).
    y: int array, 1 if PINCP > 50,000.
    a: int array, protected group (1 or 2) for config.PROTECTED.
       SEX: 1 = male, 2 = female.  RAC1P: 1 = White, 2 = non-White.

    The processed table is cached in data/processed/<state>.pkl, so the large
    raw CSV only has to be parsed once.
    """
    path = os.path.join(config.DATA_DIR, "processed", f"{state}.pkl")
    if os.path.exists(path):
        df = pd.read_pickle(path)
    else:
        source = ACSDataSource(survey_year=config.SURVEY_YEAR,
                               horizon=config.HORIZON,
                               survey=config.SURVEY,
                               root_dir=config.DATA_DIR)
        raw = source.get_data(states=[state], download=True)
        features, label, _ = ACSIncome.df_to_pandas(raw)
        df = features.copy()
        df["label"] = label.iloc[:, 0].astype(int).to_numpy()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_pickle(path)

    y = df["label"].to_numpy()
    X = df.drop(columns="label")
    a = protected_group(X)
    return X, y, a


def protected_group(X):
    """Map the protected attribute in config.PROTECTED to groups 1 and 2."""
    if config.PROTECTED == "SEX":
        return X["SEX"].astype(int).to_numpy()
    if config.PROTECTED == "RAC1P":
        return np.where(X["RAC1P"] == 1, 1, 2)
    raise ValueError(f"Unknown protected attribute {config.PROTECTED}")


@dataclass
class Split:
    X_train: pd.DataFrame
    y_train: np.ndarray
    a_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    a_test: np.ndarray


def get_split(state):
    """Stratified 80/20 split, then subsample N_TRAIN rows from the train part.

    Test set = the 20% test split, plus (if config.TEST_ON_UNUSED_TRAIN) the
    train-split rows that were not picked for training. Neither is ever seen
    by the models. Both steps use config.SEED, so the split is identical on
    every run.
    """
    X, y, a = load_state(state)
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)

    if len(train_idx) > config.N_TRAIN:
        rng = np.random.default_rng(config.SEED)
        used = rng.choice(train_idx, size=config.N_TRAIN, replace=False)
        if config.TEST_ON_UNUSED_TRAIN:
            unused = np.setdiff1d(train_idx, used)
            test_idx = np.concatenate([test_idx, unused])
        train_idx = used

    return Split(X_train=X.iloc[train_idx].reset_index(drop=True),
                 y_train=y[train_idx],
                 a_train=a[train_idx],
                 X_test=X.iloc[test_idx].reset_index(drop=True),
                 y_test=y[test_idx],
                 a_test=a[test_idx])
