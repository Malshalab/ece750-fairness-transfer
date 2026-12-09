"""Loading ACSIncome data per state and making the train/test split."""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from folktables import ACSDataSource, ACSIncome
from sklearn.model_selection import train_test_split

import config


# From 2019 the ACS replaced RELP (codes 0-17) with RELSHIPP (codes 20-38).
# folktables' ACSIncome still expects RELP, so 2019 codes are mapped back using
# the 2018 and 2019 PUMS data dictionaries. Only loss: 2019 code 34 merges
# "roomer or boarder" (RELP 11) and "housemate or roommate" (RELP 12); it is
# mapped to 12. 2018 data is unaffected.
RELSHIPP_TO_RELP = {20: 0, 21: 1, 23: 1, 22: 13, 24: 13, 25: 2, 26: 3, 27: 4,
                    28: 5, 29: 6, 30: 7, 31: 8, 32: 9, 33: 10, 34: 12, 35: 14,
                    36: 15, 37: 16, 38: 17}


def load_state(state):
    """Return (X, y, a) for one state.

    X: DataFrame of the 10 ACSIncome features (SEX and RAC1P stay features).
    y: int array, 1 if PINCP > 50,000.
    a: int array, protected group (1 or 2) for config.PROTECTED.
       SEX: 1 = male, 2 = female.  RAC1P: 1 = White, 2 = non-White.

    The processed table is cached in data/processed/<state>.pkl, so the large
    raw CSV only has to be parsed once.
    """
    # 2018 (the main study) keeps its original cache name; other years get
    # their own file so they never load the wrong year's data.
    fname = f"{state}.pkl" if config.SURVEY_YEAR == "2018" else f"{state}_{config.SURVEY_YEAR}.pkl"
    path = os.path.join(config.DATA_DIR, "processed", fname)
    if os.path.exists(path):
        df = pd.read_pickle(path)
    else:
        source = ACSDataSource(survey_year=config.SURVEY_YEAR,
                               horizon=config.HORIZON,
                               survey=config.SURVEY,
                               root_dir=config.DATA_DIR)
        raw = source.get_data(states=[state], download=True)
        if "RELP" not in raw.columns and "RELSHIPP" in raw.columns:
            raw = raw.copy()
            raw["RELP"] = raw["RELSHIPP"].map(RELSHIPP_TO_RELP)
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
