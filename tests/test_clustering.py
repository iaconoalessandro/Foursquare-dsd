"""Integration checks with the prepared training profiles from notebook 02."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pyspark.sql import functions as F

from foursquare import clustering
from foursquare.foursquare_models import prepared_directory, read_prepared
from foursquare.foursquare_urban import start_spark
from foursquare.settings import HOUR_SHARES, LONDON_K, PILOT_CITY, SEED


class LondonClusters(unittest.TestCase):
    def test_layout_independence(self):
        spark = start_spark("London cluster reproducibility", threads=3, partitions=5)
        self.addCleanup(spark.stop)
        spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "false")
        profiles = read_prepared(spark, prepared_directory(), "zone_profiles")
        zones = clustering.valid_profiles(profiles, HOUR_SHARES).filter(F.col("city") == PILOT_CITY)

        def fit(rows):
            model = clustering.fit_zones(rows, LONDON_K, SEED)
            return clustering.london_labels(model.transform(rows)), model.summary.trainingCost

        labels, cost = fit(zones)
        self.assertEqual(len(labels), zones.count())
        for layout in (zones.repartition(1).sortWithinPartitions(F.desc("h3_7")),
                       zones.repartition(7, "h3_7")):
            other, other_cost = fit(layout)
            pd.testing.assert_series_equal(labels, other)
            self.assertEqual(cost, other_cost)

    def test_reference_check(self):
        labels = pd.Series([0, 1, 2, 3], index=pd.Index(list("abcd"), name="h3_7"),
                           name="prediction")
        with TemporaryDirectory() as folder:
            reference = Path(folder) / "03_london.csv"
            clustering.check_london_labels(labels, reference)
            labels.to_csv(reference)
            clustering.check_london_labels(labels.iloc[::-1], reference)
            # Swapping two IDs preserves the histogram but changes the zone mapping.
            for wrong in (labels.replace({0: 1, 1: 0}), labels.iloc[:-1], labels.rename(index={"a": "x"})):
                with self.assertRaises(ValueError):
                    clustering.check_london_labels(wrong, reference)


if __name__ == "__main__":
    unittest.main()
