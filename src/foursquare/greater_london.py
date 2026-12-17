"""Rebuild the aggregate behind the Greater London extension in 08.

Run as a module with src on PYTHONPATH. Only the rebuild needs Shapely.
"""
import h3
from pyspark.sql import functions as F

from . import foursquare_urban as urban
from . import preprocessing as prep
from .settings import MAX_PAIR_HOURS, STUDY_START, TEST_START, TEST_END

MAP_DATA = urban.PROJECT_ROOT / "data/maps/london"
# Spark dayofweek starts with Sunday = 1. Hours are local, end excluded.
WEEKDAYS = [2, 3, 4, 5, 6]
SHIFTS = {
    "Mon–Fri 07–10": (WEEKDAYS, 7, 10),
    "Mon–Fri 16–19": (WEEKDAYS, 16, 19),
    "Fri–Sat 19–24": ([6, 7], 19, 24),
}


def shift_for(local_day, hour):
    day = F.dayofweek(local_day)
    shift = F.lit(None).cast("string")
    for name, (days, start, end) in SHIFTS.items():
        inside = day.isin(days) & (hour >= start) & (hour < end)
        shift = F.when(inside, name).otherwise(shift)
    return shift


def london_catalogue(spark):
    """Test actual venue coordinates against the borough union before assigning H3."""
    import shapely

    city = shapely.from_geojson((MAP_DATA / "boundary.geojson").read_text())
    shapely.prepare(city)
    west, south, east, north = city.bounds
    raw = urban.read_urban_table(spark, urban.data_directory(), "POIs")
    centres = urban.read_urban_table(spark, urban.data_directory(), "Cities")
    centres = centres.filter(F.col("city").isin(*urban.CITY_NAMES))
    clean, cached = prep.clean_catalogue(prep.normalize_categories(raw), centres)
    candidates = clean.filter(
        (F.col("country") == "GB") & F.col("lon").between(west, east)
        & F.col("lat").between(south, north)
    )
    rows = []
    for venue in candidates.toLocalIterator():
        if shapely.intersects_xy(city, venue.lon, venue.lat):
            cell = h3.latlng_to_cell(venue.lat, venue.lon, 7)
            rows.append((venue.venue_id, "London", venue.category, cell))
    cached.unpersist()
    return spark.createDataFrame(rows, "venue_id string, city string, category string, h3_7 string")


def rebuild(spark):
    """Preserve intervening visits outside London when identifying consecutive pairs."""
    venues = london_catalogue(spark).cache()
    events, valid_ids = prep.read_events(spark, urban.data_directory())
    # Select users cheaply before parsing timestamps, then keep their complete event streams.
    local_users = events.join(F.broadcast(venues.select("venue_id")), "venue_id", "left_semi")
    history = urban.events_for_city_users(events, local_users)
    in_period = history.filter(valid_ids & (F.col("utc_ts") >= STUDY_START) & (F.col("utc_ts") < TEST_END))
    instants = urban.group_instants(in_period).cache()
    local_time = F.from_utc_timestamp("utc_ts", "Europe/London")
    visits = instants.filter(F.col("utc_ts") < TEST_START).join(F.broadcast(venues), "venue_id")
    counts = (
        visits.withColumn("local_day", F.to_date(local_time))
        .withColumn("shift", shift_for(F.col("local_day"), F.hour(local_time))).filter("shift is not null")
        .groupBy("shift", "h3_7").count().withColumnRenamed("count", "checkins")
    )
    adjacent = urban.pairs_in_same_city(instants, venues)
    changed = adjacent.filter(f"gap_hours > 0 and gap_hours <= {MAX_PAIR_HOURS} and h3_7 != next_h3_7")
    movements = (
        prep.add_categories(changed).filter("label is not null")
        .withColumn("local_day", F.to_date(local_time))
        .withColumn("shift", shift_for(F.col("local_day"), F.col("current_hour"))).filter("shift is not null")
    )
    development = F.col("next_ts") < TEST_START
    test = F.col("utc_ts") >= TEST_START
    signal = movements.groupBy("shift", "h3_7").agg(
        F.countDistinct(F.when(development, F.col("user_id"))).alias("users"),
        F.count_if(development).alias("pairs"),
        F.count_if(test).alias("later_pairs"),
    )
    result = counts.join(signal, ["shift", "h3_7"], "full").fillna(0).orderBy("shift", "h3_7")
    summary = result.toPandas()
    assert (summary.users <= summary.pairs).all() and (summary.pairs <= summary.checkins).all()
    assert set(summary["shift"]) == set(SHIFTS)
    print(summary.groupby("shift")[["checkins", "pairs", "later_pairs"]].sum())
    summary.to_csv(MAP_DATA / "movement.csv", index=False)


if __name__ == "__main__":
    session = urban.start_spark("Greater London mobility", threads=6, partitions=36)
    session.conf.set("spark.sql.execution.arrow.pyspark.enabled", "false")
    try:
        rebuild(session)
    finally:
        session.stop()
