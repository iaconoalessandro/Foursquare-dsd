"""Compare the London results with local results in Paris, Madrid and Milan.

Notebook 03 compares centres on each city's zones.
Notebooks 04 and 05 compare models with the same settings on each city's test rows.
Notebook 06 compares top patterns on the sessions used to rank them.
Each row reports one city and metric. The first rows compare London with itself.
"""

import pandas as pd
from pyspark.sql import functions as F

from .foursquare_models import (
    PILOT_CITY,
    TEST_END,
    TEST_START,
    fit_final,
    validation_rows,
)
from .settings import TRANSFER_SUPPORT
from .foursquare_urban import CITY_NAMES


def compare_with_london(fit, score, metrics, lower_is_better=()):
    """Produce one row per city and metric.

    fit(city) learns from that city's data. score(model, city) evaluates a fitted
    model in the chosen city. Use the same London fit for every comparison.
    A positive difference favours London for scores, a negative one for errors.
    A tie gives False in london_model_better.
    """
    london_model = fit(PILOT_CITY)
    rows = []
    for city in CITY_NAMES:
        london_scores = score(london_model, city)
        own_scores = london_scores if city == PILOT_CITY else score(fit(city), city)
        sample_size = {}
        if "test_pairs" in london_scores:
            sample_size["test_pairs"] = london_scores["test_pairs"]
        for metric in metrics:
            difference = london_scores[metric] - own_scores[metric]
            if metric in lower_is_better:
                london_wins = difference < 0
            else:
                london_wins = difference > 0
            rows.append(
                {
                    "city": city,
                    "metric": metric,
                    **sample_size,
                    "london_model": london_scores[metric],
                    "own_model": own_scores[metric],
                    "difference": difference,
                    "london_model_better": london_wins,
                }
            )
    return pd.DataFrame(rows)


def by_city(table, city):
    """Keep the original row type and restrict the data to one city."""
    return table.filter(F.col("city") == city)


def compare_clustering(profiles, k, seed, score):
    """K-Means with the same k: London centres against centres learned on each city's own zones."""
    from .clustering import fit_zones

    def fit(city):
        """Learn the centres from the profiles of one city."""
        return fit_zones(by_city(profiles, city), k, seed)

    def zone_scores(model, city):
        """Measure how close the city zones are to these centres."""
        return score(model, by_city(profiles, city))

    return compare_with_london(
        fit, zone_scores, ("SSE_per_zone", "silhouette"), lower_is_better={"SSE_per_zone"}
    )


def compare_supervised(
    table,
    pipeline,
    fit_model,
    predict,
    measure,
    family,
    settings,
    target_time,
    input_time,
    metrics,
    lower_is_better=(),
):
    """Same family and settings, trained before the test period, scored on each city's test rows."""

    def fit(city):
        """Fit both feature preparation and model on the city history."""
        return fit_final(by_city(table, city), pipeline, fit_model, family, settings, target_time)

    def test_scores(fitted, city):
        """Use the same future rows for the London model and the local model."""
        transformer, model = fitted
        test = validation_rows(by_city(table, city), TEST_START, TEST_END, target_time, input_time)
        scores = measure(predict(model, transformer.transform(test)), family)
        if input_time is not None:
            scores["test_pairs"] = scores["rows"]
        return scores

    return compare_with_london(fit, test_scores, metrics, lower_is_better)


def compare_regression(table, pipeline, fit_model, predict, measure, family, settings):
    """Compare daily errors per zone. Lower MAE and RMSE are better."""
    return compare_supervised(
        table,
        pipeline,
        fit_model,
        predict,
        measure,
        family,
        settings,
        "utc_day",
        None,
        ("MAE", "RMSE"),
        lower_is_better={"MAE", "RMSE"},
    )


def compare_classification(table, pipeline, fit_model, predict, measure, family, settings):
    """Compare accuracy and macro F1 on pairs with both visits in the test window."""
    return compare_supervised(
        table,
        pipeline,
        fit_model,
        predict,
        measure,
        family,
        settings,
        "next_ts",
        "utc_ts",
        ("accuracy", "F1_macro"),
    )


def compare_patterns(sessions, max_length=3, top=10, *, include_details=False):
    """The London top PrefixSpan patterns against each city's own top patterns, on that city's sessions.

    mean_support averages the individual session shares of the selected patterns.
    share_in_city_top is the fraction of these patterns also in the local top list.
    """
    from pyspark.ml.fpm import PrefixSpan

    supports = {}

    def support_in(city):
        """Count each pattern once per session and save the result for reuse."""
        # We use a low support threshold to score rare London patterns in other cities.
        if city not in supports:
            city_sessions = by_city(sessions, city)
            total = city_sessions.count()
            miner = PrefixSpan(sequenceCol="sequence", minSupport=TRANSFER_SUPPORT, maxPatternLength=max_length)
            found = (
                miner.findFrequentSequentialPatterns(city_sessions)
                .filter(F.size("sequence") >= 2)
                .collect()
            )
            # Each step contains just one category. Count a session once per pattern.
            supports[city] = {}
            for row in found:
                pattern = " -> ".join(step[0] for step in row.sequence)
                supports[city][pattern] = row.freq / total
        return supports[city]

    def fit(city):
        """Break ties by category sequence so each city has a repeatable top list."""
        city_support = support_in(city)
        return sorted(city_support, key=lambda pattern: (-city_support[pattern], pattern))[:top]

    def pattern_scores(patterns, city):
        """Measure average support and the fraction also in the local top list."""
        city_support = support_in(city)
        # A pattern missing in this city contributes zero to the average.
        total_support = sum(city_support.get(pattern, 0.0) for pattern in patterns)
        common_patterns = set(patterns).intersection(fit(city))
        return {
            "mean_support": total_support / len(patterns),
            "share_in_city_top": len(common_patterns) / len(patterns),
        }

    summary = compare_with_london(
        fit, pattern_scores, ("mean_support", "share_in_city_top")
    ).rename(columns={
        "london_model": "london_patterns",
        "own_model": "local_patterns",
        "london_model_better": "london_list_higher",
    })
    if not include_details:
        return summary

    # Use exactly the same rankings and unrounded supports as the summary.
    details = []
    for pattern in fit(PILOT_CITY):
        row = {"pattern": pattern}
        for city in CITY_NAMES:
            row[city] = support_in(city).get(pattern, 0.0)
            row[f"in_{city}_top"] = pattern in fit(city)
        details.append(row)
    return summary, pd.DataFrame(details)
