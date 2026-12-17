"""Exploratory summaries for notebook 01. Work on the raw files before cleaning them in 02."""

import pandas as pd
from pyspark.sql import Window
from pyspark.sql import functions as F

from .settings import STUDY_START, TEST_START
from .foursquare_urban import (
    category_group,
    city_timezone,
    count_rows_matching,
    index_urban_pois,
    urban_venues,
    with_utc,
    zone_activity_counts,
    zone_file,
)


def missing_values(tables):
    """Count nulls in one aggregation per table. Return one row per column with the table size."""
    quality_rows = []
    for name, table in tables.items():
        measures = [F.count("*").alias("rows")]
        for column in table.columns:
            empty = count_rows_matching(F.col(column).isNull())
            measures.append(empty.alias(column))
        totals = table.agg(*measures).first().asDict()
        rows = totals.pop("rows")
        for column, empty in totals.items():
            quality_rows.append({"file": name, "rows": rows, "column": column, "empty": empty})
    return pd.DataFrame(quality_rows)


def check_venue_matches(checkins, pois):
    """Count matches per venue first. Weight each result by its number of events.
    The left join also keeps events whose venue is missing from the catalogue."""
    poi_rows_per_id = pois.groupBy("venue_id").agg(F.count("*").alias("poi_rows"))
    match = (
        F.when(F.col("poi_rows").isNull(), "no POI")
        .when(F.col("poi_rows") > 1, "several POI rows")
        .otherwise("exactly one POI")
    )
    visits = checkins.groupBy("venue_id").count()
    counts = visits.join(poi_rows_per_id, "venue_id", "left")
    (counts.groupBy(match.alias("match")).agg(F.sum("count").alias("checkins")).show())


def index_venues(pois, centres, scratch):
    """Index one row per nearby venue. Store the file until the final Spark action."""
    nearby = urban_venues(pois, centres)
    return index_urban_pois(nearby, zone_file(scratch)).cache()


def city_visits(raw, venues, start, end):
    """Join visits to city venues. For the EDA, remove only repeated user, venue and time keys.
    Notebook 02 also checks conflicts across venues."""
    urban = (
        with_utc(raw.join(F.broadcast(venues), "venue_id"))
        .filter((F.col("utc_ts") >= start) & (F.col("utc_ts") < end))
        .dropDuplicates(["user_id", "venue_id", "utc_ts"])
        .select("user_id", "city", "category", "utc_ts", F.col("h3_7").alias("h3_cell"))
    ).cache()
    return urban


def describe_local_activity(urban):
    """Keep one row per event. Use Monday as day 1 and Sunday as day 7.
    The local clock describes activity. UTC still determines event order."""
    local_ts = F.from_utc_timestamp("utc_ts", city_timezone(default="Europe/Madrid"))
    urban_local = (
        urban.withColumn("local_day", F.to_date(local_ts))
        .withColumn("local_hour", F.hour(local_ts))
        .withColumn("weekday", F.pmod(F.dayofweek(local_ts) - 2, F.lit(7)) + 1)  # 1 = Monday
        .withColumn("category_class", category_group(F.col("category")))
    ).cache()
    return urban_local


def top_training_zones(urban_local, train_end, enough_activity, limit):
    """Rank eligible zones within a city using training counts. Break ties with the zone ID."""
    zone_rank = Window.partitionBy("city").orderBy(F.desc("train_checkins"), "h3_cell")
    top_zones = (
        urban_local.filter(F.col("utc_ts") < train_end)
        .groupBy("city", "h3_cell")
        .agg(*zone_activity_counts("train_"))
        .filter(enough_activity)
        .withColumn("zone_rank", F.row_number().over(zone_rank))
        .filter(F.col("zone_rank") <= limit)
    )
    return top_zones


def daily_quantiles(urban_local, top_zones, zone_events, zone_table):
    """For each selected zone include observed local dates fully inside development.
    Fill absent counts with zero before estimating the median and 90th percentile."""
    # Convert both midnights independently because DST can change the day length.
    start = F.to_utc_timestamp(F.col("local_day").cast("timestamp"), city_timezone())
    end = F.to_utc_timestamp(F.date_add("local_day", 1).cast("timestamp"), city_timezone())
    dates = urban_local.groupBy("city", "local_day").count()
    complete = (start >= F.lit(STUDY_START)) & (end <= F.lit(TEST_START))
    dates.filter(~complete).orderBy("city", "local_day").show()
    city_dates = dates.filter(complete).select("city", "local_day")
    city_dates.groupBy("city").count().orderBy("city").show()
    zone_day_counts = zone_events.groupBy("city", "h3_cell", "local_day").count()
    zone_days = (
        top_zones.select("city", "h3_cell")
        .join(city_dates, "city")
        .join(zone_day_counts, ["city", "h3_cell", "local_day"], "left")
        .fillna({"count": 0})
    )
    zone_quantiles = (
        zone_days.groupBy("city", "h3_cell")
        .agg(
            F.percentile_approx("count", 0.5).alias("median"),
            F.percentile_approx("count", 0.9).alias("p90"),
        )
        .toPandas()
    )

    daily_zone_summary = zone_table[["city", "h3_cell", "zone_label"]].merge(
        zone_quantiles, on=["city", "h3_cell"]
    )
    return daily_zone_summary


def transition_lift(short_pairs, minimum_pairs):
    """Calculate P(next class B given A) divided by P(next class B) within each city.
    Compute all denominators before filtering rare pairs. The chart uses log base 2."""
    pair_counts = short_pairs.groupBy(
        "city",
        category_group(F.col("first_category")).alias("first_group"),
        category_group(F.col("next_category")).alias("next_group"),
    ).agg(F.count("*").alias("pairs"))

    # Calculate totals before applying the minimum count so rare pairs still contribute.
    city_pairs = pair_counts.groupBy("city").agg(F.sum("pairs").alias("city_pairs"))
    first_totals = pair_counts.groupBy("city", "first_group").agg(
        F.sum("pairs").alias("first_group_pairs")
    )
    next_totals = pair_counts.groupBy("city", "next_group").agg(
        F.sum("pairs").alias("next_group_pairs")
    )
    lift = (F.col("pairs") / F.col("first_group_pairs")) / (
        F.col("next_group_pairs") / F.col("city_pairs")
    )
    lift_table = (
        pair_counts.join(city_pairs, "city")
        .join(first_totals, ["city", "first_group"])
        .join(next_totals, ["city", "next_group"])
        .withColumn("lift", lift)
        .filter(F.col("pairs") >= minimum_pairs)
        .withColumn("log_lift", F.log2("lift"))
    ).toPandas()
    return city_pairs, lift_table


def peak_hours(class_counts, city_names):
    """Find the highest hourly share for four classes. Each hour has its own total."""
    hour_shares = class_counts.pivot_table(
        index=["city", "local_hour"], columns="category_class", values="count", fill_value=0
    )
    hour_shares = 100 * hour_shares.div(hour_shares.sum(axis=1), axis=0)
    peaks = []
    for city in city_names:
        for group in ["Transport", "Work", "Food", "Nightlife"]:
            city_group = hour_shares.loc[city, group]
            peaks.append(
                {
                    "city": city,
                    "class": group,
                    "peak_hour": city_group.idxmax(),
                    "share_pct": round(city_group.max(), 1),
                }
            )
    summary = pd.DataFrame(peaks).pivot(
        index="class", columns="city", values=["peak_hour", "share_pct"]
    )
    return summary.astype({("peak_hour", city): int for city in city_names})


def ranked_zone_labels(top_zones):
    """Share one training rank between hourly and daily charts."""
    zone_table = top_zones.orderBy("city", "zone_rank").toPandas()
    zone_table["zone_label"] = zone_table["zone_rank"].map(lambda rank: f"H3-{rank:02d}")
    return zone_table


def leading_transitions(lift_table):
    """Rank the visible transitions within each city by lift."""
    ranked = lift_table.sort_values("lift", ascending=False)
    leaders = ranked.groupby("city").head(2)
    return leaders[["city", "first_group", "next_group", "pairs", "lift"]].round(2)
