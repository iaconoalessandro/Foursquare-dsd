"""Forecast one daily count per zone. The calendar in 02 provides the two past counts."""

from functools import partial

from pyspark.ml import Pipeline, Transformer
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.regression import GBTRegressor
from pyspark.sql import functions as F

from . import london_vs_cities
from .foursquare_models import (
    compare_on_cv,
    fit_final,
    summarize_cv_scores,
    validation_rows,
)
from .settings import FORECAST_DECIMALS, gbt_space

families = {"GBT Spark": gbt_space}

BASELINE_COLUMNS = {
    "Previous day": "daily_prediction",
    "Previous week": "weekly_prediction",
    "Always zero": "zero_prediction",
}


def regression_baselines(history, evaluation):
    """Add three reference forecasts to each evaluation row.

    Use yesterday or the same weekday last week when possible. For a missing
    count, try the typical value for this zone and weekday, then this zone across
    all days, then zero. Estimate both means from history alone.
    """
    city_zone = ["city", "h3_6"]
    weekday_keys = [*city_zone, "weekday_utc"]

    # Means of the earlier days, used when a lag value is missing.
    weekday_mean = history.groupBy(*weekday_keys).agg(F.avg("checkins").alias("weekday_mean"))
    zone_mean = history.groupBy(*city_zone).agg(F.avg("checkins").alias("zone_mean"))

    # Missing lags take the zone-weekday mean first, then the zone mean, then 0.
    fallback = F.coalesce("weekday_mean", "zone_mean", F.lit(0.0))
    with_means = evaluation.join(weekday_mean, weekday_keys, "left").join(
        zone_mean, city_zone, "left"
    )
    with_predictions = (
        with_means.withColumn("daily_prediction", F.coalesce("checkins_1_day_ago", fallback))
        .withColumn("weekly_prediction", F.coalesce("checkins_7_days_ago", fallback))
        .withColumn("zero_prediction", F.lit(0.0))
    )
    return with_predictions


def regression_metrics(predictions, family):
    """MAE and RMSE over all scored rows, and the share of rows whose real count is zero."""
    error = F.col("prediction") - F.col("checkins")
    totals = predictions.agg(
        F.count("*").alias("rows"),
        F.avg(F.abs(error)).alias("MAE"),
        F.sqrt(F.avg(error**2)).alias("RMSE"),
        F.avg((F.col("checkins") == 0).cast("double")).alias("zero_share"),
    ).first()
    return {"model": family, **totals.asDict()}


def fit_regressor(family, settings, train, seed):
    """Build the Spark regressor with the selected settings and fit earlier days only."""
    if family != "GBT Spark":
        raise ValueError(f"Unknown regression family: {family}")
    return GBTRegressor(labelCol="checkins", lossType="squared", seed=seed, **settings).fit(train)


def predict_regression(model, rows):
    """Keep fractional forecasts and clip negative counts at zero."""
    # Spark can differ in the last few floating-point digits even with fixed input.
    # Use the same precision in validation, the final test and cross-city scoring.
    forecast = F.greatest("prediction", F.lit(0.0))
    return model.transform(rows).withColumn("prediction", F.round(forecast, FORECAST_DECIMALS))


def mean_absolute_error(predictions):
    """Return one average error in check-ins per zone-day for the search."""
    return predictions.select(F.avg(F.abs(F.col("prediction") - F.col("checkins")))).first()[0]


LAG_COLUMNS = ["checkins_1_day_ago", "checkins_7_days_ago"]
WEEKDAYS = range(1, 8)  # Spark dayofweek uses Sunday = 1.


class CalendarIndicators(Transformer):
    """Record missing lags before imputation and give each UTC weekday its own flag."""

    def _transform(self, rows):
        flags = {}
        for lag in LAG_COLUMNS:
            flags[lag + "_missing"] = F.col(lag).isNull().cast("double")
        for day in WEEKDAYS:
            flags[f"weekday_{day}"] = (F.col("weekday_utc") == day).cast("double")
        return rows.withColumns(flags)


def feature_pipeline():
    """Use training medians for unknown past counts. Keep observed zeros."""
    filled_lags = [column + "_filled" for column in LAG_COLUMNS]
    missing_flags = [column + "_missing" for column in LAG_COLUMNS]
    week_flags = [f"weekday_{day}" for day in WEEKDAYS]
    return Pipeline(stages=[
        CalendarIndicators(),
        Imputer(inputCols=LAG_COLUMNS, outputCols=filled_lags, strategy="median"),
        VectorAssembler(
            inputCols=[*filled_lags, *missing_flags, *week_flags], outputCol="features"
        ),
    ])


def validate_baselines(london_days, windows):
    """Compare all three rules on exactly the same future days. Recompute fallback means each time."""
    baseline_scores = {name: [] for name in BASELINE_COLUMNS}
    for start, end in windows:
        history = london_days.filter(F.col("utc_day") < F.lit(start))
        validation = validation_rows(london_days, start, end, "utc_day")
        references = regression_baselines(history, validation)
        for name, column in BASELINE_COLUMNS.items():
            predictions = references.withColumn("prediction", F.col(column))
            baseline_scores[name].append(regression_metrics(predictions, name)["MAE"])
    results = []
    for name, scores in baseline_scores.items():
        results.append(summarize_cv_scores(name, {}, scores))
    return results


def tune_gbt(london_days, features_pipeline, windows, trials, seed):
    """Fit each feature pipeline on earlier days within its block. Minimise the mean MAE.
    The seed controls both the search and the training of each tree ensemble."""
    # partial fixes the seed while the search changes the model settings.
    cv_results = compare_on_cv(
        table=london_days,
        pipeline=features_pipeline,
        windows=windows,
        target_time="utc_day",
        input_time=None,
        families=families,
        fit_model=partial(fit_regressor, seed=seed),
        predict=predict_regression,
        score=mean_absolute_error,
        direction="minimize",
        n_trials=trials,
        seed=seed,
    )
    return cv_results


def forecast(london_days, features_pipeline, best, test, seed):
    """Refit using all earlier days, then apply those transformations to the test days."""
    transformer, model = fit_final(
        london_days,
        features_pipeline,
        partial(fit_regressor, seed=seed),
        best["model"],
        best["parameters"],
        "utc_day",
    )
    predicted = predict_regression(model, transformer.transform(test))
    return predicted


def baseline_metrics(references):
    """Read each prediction column in turn, using the same real counts for all three rules."""
    results = []
    for name, column in BASELINE_COLUMNS.items():
        predictions = references.withColumn("prediction", F.col(column))
        results.append(regression_metrics(predictions, name))
    return results


def compare_cities(known_days, features_pipeline, best, seed):
    """Use london_vs_cities.py to compare London and local fits with the same settings."""

    return london_vs_cities.compare_regression(
        known_days,
        features_pipeline,
        partial(fit_regressor, seed=seed),
        predict_regression,
        regression_metrics,
        best["model"],
        best["parameters"],
    )
