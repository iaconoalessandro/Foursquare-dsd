"""Study boundaries and model search spaces. All UTC end dates are exclusive."""

from datetime import date

PILOT_CITY = "London"
STUDY_START = date(2012, 5, 1)
CV_START = date(2013, 5, 1)
TEST_START = date(2013, 8, 1)
TEST_END = date(2013, 9, 17)
KMEANS_MAX_ITER = 40
LONDON_K = 4
HOUR_SHARES = ["share_00_05", "share_06_11", "share_12_17", "share_18_23"]
MIN_CHECKINS, MIN_USERS, MIN_WEEKS = 100, 20, 26
MAX_PAIR_HOURS = 3
SEED = 42
FORECAST_DECIMALS = 9  # Remove machine-level noise in fractional check-in forecasts.
N_FOLDS = 5
N_TRIALS = 15
# Cross-city scoring must recover patterns below the local discovery threshold.
TRANSFER_SUPPORT = 1e-9


def gbt_space(trial):
    """We tune tree depth, the number of trees and the contribution of each new tree."""
    return {
        "maxDepth": trial.suggest_int("maxDepth", 2, 5),
        "maxIter": trial.suggest_categorical("maxIter", [15, 30, 50]),
        "stepSize": trial.suggest_float("stepSize", 0.03, 0.2, log=True),
    }


def mlp_space(trial):
    """We tune the hidden layer width and the training iteration limit."""
    return {
        "hidden": trial.suggest_categorical("hidden", [8, 16, 24]),
        "maxIter": trial.suggest_categorical("maxIter", [40, 80, 120]),
    }


def markov_space(trial):
    """We tune the time band width and the smoothing weight for broader counts."""
    return {
        "hours": trial.suggest_categorical("hours", [3, 6, 12, 24]),
        "alpha": trial.suggest_float("alpha", 1.0, 100.0, log=True),
    }
