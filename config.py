"""Project-wide settings. Change values here, not inside the scripts."""

import os

SEED = 0

# 15 most populous US states (2018). Edit this list to change the study.
STATES = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA",
          "NC", "MI", "NJ", "VA", "WA", "AZ", "MA"]

# folktables data source
SURVEY_YEAR = "2018"
HORIZON = "1-Year"
SURVEY = "person"
DATA_DIR = "data"

# Train/test split
TEST_SIZE = 0.2          # 80/20 split, stratified on the label
N_TRAIN = 20_000         # rows randomly subsampled from each state's train split
# Add the train-split rows NOT picked for training to the test set. The models
# never see them, and the extra rows cut the noise in every gap estimate.
TEST_ON_UNUSED_TRAIN = True

# Protected attribute. Main study: SEX. Robustness check: RAC1P (race).
# Override without editing this file:  PROTECTED=RAC1P python -m src.run_transfer
PROTECTED = os.environ.get("PROTECTED", "SEX")

# Every protected attribute is reduced to two groups, coded 1 and 2.
GROUP_NAMES = {
    "SEX": {1: "male", 2: "female"},          # ACS codes 1 and 2
    "RAC1P": {1: "White", 2: "non-White"},    # RAC1P == 1 vs all other codes
}

# Output folders
MODEL_DIR = "models"
RESULTS_DIR = "results"
FIGURES_DIR = "figures"


def results_dir():
    """results/ for the main SEX study, results/<attr>/ for other attributes."""
    if PROTECTED == "SEX":
        return RESULTS_DIR
    return os.path.join(RESULTS_DIR, PROTECTED.lower())


def figures_dir():
    if PROTECTED == "SEX":
        return FIGURES_DIR
    return os.path.join(FIGURES_DIR, PROTECTED.lower())


# Shift measures
SHIFT_SAMPLE = 5_000     # max rows per state per group for the covariate-shift measures
SHIFT_CV_FOLDS = 5

# Phase 1 sanity check
SANITY_SOURCE = "CA"
SANITY_TARGETS = ["TX", "FL", "NY", "PA"]
