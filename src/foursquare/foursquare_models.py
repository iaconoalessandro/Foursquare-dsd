"""Code used by the model notebooks (03 to 06).

It reads the Parquet tables written by 02, builds time blocks for validation, runs
the Optuna search and fits the final model. The main analysis uses London.
City comparisons also fit local models. In 04 and 05, each fold learns how to fill
missing values from earlier rows only. For a daily forecast, completed days within
the evaluation block can supply the previous day and previous week counts.
"""

import os
import warnings
from datetime import timedelta
from pathlib import Path
from statistics import mean, pstdev

import pandas as pd
from IPython.display import display
from pyspark.sql import functions as F

from .foursquare_urban import PROJECT_ROOT
from .settings import CV_START, PILOT_CITY, TEST_END, TEST_START


def prepared_directory():
    """Use the same Parquet folder for the writer in 02 and all four readers."""
    default = PROJECT_ROOT / "data" / "processed"
    return Path(os.environ.get("FOURSQUARE_OUTPUT_DIR", default)).expanduser().resolve()


def show_windows(n_folds):
    """Show the UTC limits before tuning. A row includes its start and excludes its end."""
    windows = temporal_windows(n_folds)
    display(pd.DataFrame(windows, columns=["validation_start_UTC", "end_exclusive_UTC"]))
    return windows


def read_prepared(spark, root, name):
    """Reads a Spark table produced by 02."""
    path = Path(root) / name
    if not (path / "_SUCCESS").is_file():
        raise FileNotFoundError(
            f"Spark table missing or incomplete: {path}. Run 02_preprocessing_foursquare.ipynb."
        )
    return spark.read.parquet(str(path))


def ordered_model_rows(rows, *keys):
    """Fix the order used by Spark's imputers, tree splits and neural network batches.

    Only used on the small prepared modelling tables in 04 and 05. A single
    partition also fixes the order of floating-point sums during fitting.
    """
    return rows.repartition(1).sortWithinPartitions(*keys)


def temporal_windows(n_folds):
    """Cuts the validation period in UTC blocks, one after the other."""
    days = (TEST_START - CV_START).days
    if not 1 <= n_folds <= days:
        raise ValueError("The number of folds must be between 1 and the number of validation days.")
    # Round each boundary down to a whole day. Adjacent blocks share a boundary.
    edges = []
    for i in range(n_folds + 1):
        offset = i * days // n_folds
        edges.append(CV_START + timedelta(days=offset))
    windows = []
    for i in range(n_folds):
        windows.append((edges[i], edges[i + 1]))
    return windows


def validation_rows(table, start, end, target_time, input_time=None):
    """Keep targets in [start, end). For pairs, the first visit must also be on or after start."""
    selected = table.filter(
        (F.col(target_time) >= F.lit(start)) & (F.col(target_time) < F.lit(end))
    )
    if input_time is not None:
        selected = selected.filter(F.col(input_time) >= F.lit(start))
    return selected


def prepare_folds(table, pipeline, windows, target_time, input_time):
    """Return pairs of training and validation tables, one pair per time block.

    Fit on the past to prevent leakage. Otherwise the median used to fill a missing
    value could depend on later observations. Reuse the two tables across trials.
    """
    folds = []
    try:
        for start, end in windows:
            train = table.filter(F.col(target_time) < F.lit(start))
            validation = validation_rows(table, start, end, target_time, input_time)
            transformer = pipeline.fit(train)
            train_features = transformer.transform(train).cache()
            validation_features = transformer.transform(validation).cache()
            folds.append((train_features, validation_features))
            if train_features.count() == 0 or validation_features.count() == 0:
                raise ValueError(f"Fold {start} to {end} is empty.")
        return folds
    except Exception:
        release_folds(folds)
        raise


def release_folds(folds):
    """Drop both cached tables for each time block to free local memory."""
    for train, validation in folds:
        train.unpersist(blocking=True)
        validation.unpersist(blocking=True)


def summarize_cv_scores(family, settings, scores):
    """Summarises the fold scores with the same columns for models and baselines."""
    summary_row = {
        "model": family,
        "parameters": settings,
        "cv_mean": mean(scores),
        "cv_std": pstdev(scores),
    }
    for fold_index, score_value in enumerate(scores, start=1):
        summary_row[f"fold_{fold_index}"] = score_value
    return summary_row


def compare_on_cv(
    table,
    pipeline,
    windows,
    target_time,
    input_time,
    families,
    fit_model,
    predict,
    score,
    direction,
    n_trials,
    seed,
):
    """Compare settings on the same time blocks for every model.

    The notebook supplies the data and dates. The model module supplies the steps
    to fit, predict and score. Optuna selects settings by mean score across blocks.
    Each block counts once, even when some blocks have more rows than others.
    The last training period ends before the test starts.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"^IProgress not found\.", module=r"^tqdm\.auto$")
        import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    summaries = []
    folds = prepare_folds(table, pipeline, windows, target_time, input_time)
    try:
        for family, search_space in families.items():
            # Optuna calls this function once for each set of parameters.
            # Each score comes from later rows than those used for training.
            def objective(trial, family=family, search_space=search_space):
                """Score one set of parameters and keep each block score for the report."""
                settings = search_space(trial)
                scores = []
                for train, validation in folds:
                    fitted_model = fit_model(family, settings, train)
                    scores.append(score(predict(fitted_model, validation)))
                trial.set_user_attr("fold_scores", scores)
                return mean(scores)

            study = optuna.create_study(
                direction=direction, sampler=optuna.samplers.TPESampler(seed=seed)
            )
            study.optimize(objective, n_trials=n_trials)
            scores = study.best_trial.user_attrs["fold_scores"]
            summaries.append(summarize_cv_scores(family, study.best_params, scores))
    finally:
        # Free the cache even if a trial fails.
        release_folds(folds)
    return summaries


def fit_final(table, pipeline, fit_model, family, settings, target_time):
    """Fit on training plus validation after choosing settings. Test rows stay outside the fit."""
    train = table.filter(F.col(target_time) < F.lit(TEST_START))
    transformer = pipeline.fit(train)
    return transformer, fit_model(family, settings, transformer.transform(train))
