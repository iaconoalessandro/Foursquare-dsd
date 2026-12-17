"""We refit models on two layouts of the prepared data from notebook 02.

We use the settings that originally exposed prediction drift so the test
continues to cover those cases when the tuning results change.
"""

import unittest
from functools import partial

from pyspark.sql import functions as F

from foursquare import classification, pattern_mining, regression
from foursquare.foursquare_models import (
    fit_final, ordered_model_rows, prepared_directory, read_prepared, validation_rows,
)
from foursquare.foursquare_urban import start_spark
from foursquare.settings import PILOT_CITY, SEED, TEST_END, TEST_START


class ModelReproducibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = start_spark("Model reproducibility", threads=3, partitions=7)
        cls.addClassCleanup(cls.spark.stop)
        cls.pairs = read_prepared(cls.spark, prepared_directory(), "transitions_all_cities")

    def test_daily_forecasts(self):
        slots = read_prepared(self.spark, prepared_directory(), "zone_slots")
        best = {"model": "GBT Spark", "parameters": {
            "maxDepth": 4, "maxIter": 30, "stepSize": 0.11084226623806215,
        }}

        def forecasts(rows):
            ordered = ordered_model_rows(rows, "city", "h3_6", "utc_day")
            london = ordered.filter(F.col("city") == PILOT_CITY).filter(
                "has_global_data and checkins is not null"
            )
            test = validation_rows(london, TEST_START, TEST_END, "utc_day")
            result = regression.forecast(london, regression.feature_pipeline(), best, test, SEED)
            return result.select("h3_6", "utc_day", "prediction").collect()

        expected = forecasts(slots)
        self.assertTrue(expected)
        self.assertEqual(expected, forecasts(slots.repartition(7, "utc_day")))

    def test_next_classes(self):
        inputs = self.pairs.filter(F.col("label").isin(classification.LABELS)).select(
            "city", "utc_ts", "next_ts", "label", "current_group", "current_hour", "current_weekend"
        )
        cases = {"MLP": {"hidden": 16, "maxIter": 40},
                 "Markov": {"hours": 3, "alpha": 85.97392498054096}}

        def predictions(rows):
            ordered = ordered_model_rows(rows, *rows.columns)
            london = ordered.filter(F.col("city") == PILOT_CITY)
            test = validation_rows(london, TEST_START, TEST_END, "next_ts", "utc_ts")
            transformer, model = fit_final(
                london, classification.feature_pipeline(),
                partial(classification.fit_classifier, seed=SEED), family, settings, "next_ts",
            )
            result = model.transform(transformer.transform(test))
            # We sort the rows because Markov joins can change their order. Duplicate rows still count.
            return sorted(result.select(
                "label", "current_group_clean", "hour_filled", "weekend_filled",
                "hour_missing", "weekend_missing", "prediction",
            ).collect())

        for family, settings in cases.items():
            with self.subTest(model=family):
                expected = predictions(inputs)
                self.assertTrue(expected)
                self.assertEqual(expected, predictions(inputs.repartition(7, "utc_ts")))

    def test_sequences(self):
        pairs = self.pairs.filter(F.col("next_ts") < TEST_START).filter("current_group != 'Unknown'")

        def mine(rows):
            sessions = pattern_mining.build_sessions(rows)
            self.addCleanup(sessions.unpersist)
            london = sessions.filter(F.col("city") == PILOT_CITY)
            patterns = pattern_mining.frequent_patterns(london, london.count(), 0.01, 3)
            self.addCleanup(patterns.unpersist)
            return sorted(sessions.collect()), sorted(patterns.collect())

        expected = mine(pairs)
        self.assertTrue(expected[1])
        self.assertEqual(expected, mine(pairs.repartition(7, "utc_ts")))


if __name__ == "__main__":
    unittest.main()
