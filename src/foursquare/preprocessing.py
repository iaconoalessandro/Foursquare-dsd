"""Build the five study tables in notebook 02.

Read raw strings before correcting them. Keep one row per user and second
until we know which visits are consecutive. Only the small reports go to pandas.
"""

from datetime import date

import pandas as pd
from pyspark import StorageLevel
from pyspark.sql import Window
from pyspark.sql import functions as F

from .foursquare_urban import (
    category_group,
    city_timezone,
    count_rows_matching,
    events_for_city_users,
    group_instants,
    index_urban_pois,
    pairs_in_same_city,
    read_tsv,
    urban_venues,
    with_utc,
    zone_activity_counts,
    zone_file,
)


def period_for(event_time, train_end, validation_end):
    """Assign the first day of a new period to that period. Input is already in scope."""
    return (
        F.when(event_time < train_end, "train")
        .when(event_time < validation_end, "validation")
        .otherwise("test")
    )


def category_is_usable(column_name):
    """Checks that the label contains readable text."""
    category = F.col(column_name)
    has_text = F.trim(category) != ""
    has_control_characters = category.rlike(r"[\x00-\x1F\x7F]")
    return F.coalesce(has_text & ~has_control_characters, F.lit(False))


def offset_minutes(utc_time, local_time):
    """Minutes between UTC and local time at that moment (DST included)."""
    # The UTC session reads both clocks on one scale, so subtraction gives the offset.
    return ((F.unix_timestamp(local_time) - F.unix_timestamp(utc_time)) / 60).cast("int")


def offset_status():
    """Check missing and conflicting file values before comparing the two offsets."""
    return (
        F.when(F.col("utc_offset_local").isNull(), "to_verify")
        .when(F.col("offset_conflict"), "conflict_resolved")
        .when(F.col("utc_offset").isNull(), "missing_rebuilt")
        .when(F.col("utc_offset") != F.col("utc_offset_local"), "corrected")
        .otherwise("consistent")
    )


def read_events(spark, data_dir):
    """Read one raw visit per row. Keep the offset as text so a bad number stays visible.
    Convert the time back to text to catch invalid weekdays. We expect a positive user ID
    with no leading zero and a venue ID of 24 lowercase hexadecimal digits."""
    raw_checkins = read_tsv(
        spark,
        data_dir,
        "Checkins",
        "user_id string, venue_id string, timestamp_raw string, utc_offset_raw string",
    )

    # Printing the date back and comparing it with the text also checks the weekday and the +0000 part.
    utc_pattern = "EEE MMM dd HH:mm:ss '+0000' yyyy"
    checkins_with_timestamps = (
        with_utc(raw_checkins)
        .withColumn(
            "utc_ts",
            F.when(F.date_format("utc_ts", utc_pattern) == F.col("timestamp_raw"), F.col("utc_ts")),
        )
        .withColumn(
            "utc_offset",
            F.when(
                F.col("utc_offset_raw").rlike(r"^[+-]?[0-9]+\z"),
                F.col("utc_offset_raw").try_cast("int"),
            ),
        )
    )
    valid_ids = F.col("user_id").rlike(r"^[1-9][0-9]*\z") & F.col("venue_id").rlike(
        r"^[0-9a-f]{24}\z"
    )
    return checkins_with_timestamps, valid_ids


def daily_quality(checkins_with_timestamps, valid_ids):
    """Group raw events by UTC day, including one group for unreadable dates.
    Keep daily counts for the calendar and a single total row for the cleaning report."""
    global_days = (
        checkins_with_timestamps.groupBy(F.to_date("utc_ts").alias("utc_day")).agg(
            F.count("*").alias("global_checkins"),
            count_rows_matching(F.coalesce(valid_ids, F.lit(False))).alias("checkins_with_ids"),
            count_rows_matching(F.col("utc_offset_raw").isNull()).alias("missing_offset"),
            count_rows_matching(
                F.col("utc_offset_raw").isNotNull() & F.col("utc_offset").isNull()
            ).alias("invalid_offset"),
        )
    ).cache()

    global_quality = global_days.agg(
        F.sum("global_checkins").alias("rows_read"),
        F.sum(F.when(F.col("utc_day").isNull(), F.col("global_checkins")).otherwise(0)).alias(
            "unreadable_utc"
        ),
        F.sum(F.col("global_checkins") - F.col("checkins_with_ids")).alias("invalid_ids"),
        F.sum("missing_offset").alias("missing_offset"),
        F.sum("invalid_offset").alias("non_integer_offset"),
    ).first()
    print(global_quality.asDict())

    if global_quality.unreadable_utc:
        checkins_with_timestamps.filter(F.col("utc_ts").isNull()).select("timestamp_raw").show(
            10, truncate=False
        )
    return global_days, global_quality


def resolve_instants(checkins_with_timestamps, valid_ids):
    """Keep one row per user and second. Min and max agree when all visits name one venue.
    Conflicting venues leave a gap in the sequence. Conflicting offsets can be rebuilt later.
    The full history is reused several times, so store it on disk."""
    user_instants = (
        group_instants(
            checkins_with_timestamps.filter(valid_ids & F.col("utc_ts").isNotNull()),
            F.count("*").alias("raw_rows"),
            F.countDistinct(F.struct("venue_id", "timestamp_raw", "utc_offset_raw")).alias(
                "unique_raw_rows"
            ),
            F.min("timestamp_raw").alias("timestamp_raw"),
            F.min("utc_offset").alias("min_offset"),
            F.max("utc_offset").alias("max_offset"),
        )
        .withColumn(
            "offset_conflict", F.coalesce(F.col("min_offset") != F.col("max_offset"), F.lit(False))
        )
        .withColumn("utc_offset", F.when(~F.col("offset_conflict"), F.col("min_offset")))
        .drop("min_offset", "max_offset")
        .persist(StorageLevel.DISK_ONLY)
    )
    return user_instants


def audit_instants(user_instants):
    """Reconcile valid rows. Count each exact copy once before counting conflicting visits."""
    dedup_audit = user_instants.agg(
        F.sum("raw_rows").alias("valid_rows"),
        F.sum(F.col("raw_rows") - F.col("unique_raw_rows")).alias("exact_duplicates_removed"),
        count_rows_matching(F.col("ambiguous")).alias("ambiguous_instants_removed"),
        F.sum(F.when(F.col("ambiguous"), F.col("unique_raw_rows")).otherwise(0)).alias(
            "ambiguous_rows_after_dedup"
        ),
        F.sum(F.when(~F.col("ambiguous"), F.col("unique_raw_rows") - 1).otherwise(0)).alias(
            "merged_versions_of_same_event"
        ),
        count_rows_matching(~F.col("ambiguous")).alias("clean_global_events"),
    ).first()
    print(dedup_audit.asDict())

    assert dedup_audit.valid_rows == (
        dedup_audit.exact_duplicates_removed
        + dedup_audit.ambiguous_rows_after_dedup
        + dedup_audit.merged_versions_of_same_event
        + dedup_audit.clean_global_events
    )
    return dedup_audit


def cleaning_report(global_quality, dedup_audit):
    """Compare the published size with the local file, then show losses for each cleaning step."""
    README_DECLARED_ROWS = 33_278_683
    reconciliation_rows = [
        ("0. Total declared in the TIST2015 README", README_DECLARED_ROWS, 0, README_DECLARED_ROWS),
        (
            "1. Rows in the local TSV (gap before cleaning)",
            README_DECLARED_ROWS,
            README_DECLARED_ROWS - global_quality.rows_read,
            global_quality.rows_read,
        ),
        (
            "2. Drop unreadable UTC timestamps",
            global_quality.rows_read,
            global_quality.unreadable_utc,
            dedup_audit.valid_rows,
        ),
        (
            "3. Drop exact copies (same 4 raw fields)",
            dedup_audit.valid_rows,
            dedup_audit.exact_duplicates_removed,
            dedup_audit.valid_rows - dedup_audit.exact_duplicates_removed,
        ),
        (
            "4. Drop rows where a user has several POIs in the same second",
            dedup_audit.valid_rows - dedup_audit.exact_duplicates_removed,
            dedup_audit.ambiguous_rows_after_dedup,
            dedup_audit.clean_global_events,
        ),
    ]
    cleaning_summary_df = pd.DataFrame(
        reconciliation_rows, columns=["Step", "Rows_before", "Rows_excluded", "Rows_after"]
    )
    return cleaning_summary_df


def normalize_categories(raw_pois):
    """Correct three known label issues and show how many catalogue rows each rule affects.
    We treat Caf followed by one or more SUB control characters as Café."""
    spaced_category = F.trim(F.regexp_replace("category", r" {2,}", " "))
    # Match the whole label so other words beginning with Caf stay unchanged.
    corrupted_cafe = spaced_category.rlike(r"^Caf\x1a+$")
    normalized_category = (
        F.when(spaced_category == "Trails", "Trail")
        .when(corrupted_cafe, "Café")
        .otherwise(spaced_category)
    )
    raw_pois.agg(
        count_rows_matching(F.col("category") != spaced_category).alias(
            "categories_with_fixed_spaces"
        ),
        count_rows_matching(F.col("category") == "Ramen /  Noodle House").alias(
            "ramen_with_double_space"
        ),
        count_rows_matching(spaced_category == "Trails").alias("normalised_trails"),
        count_rows_matching(corrupted_cafe).alias("restored_cafe"),
    ).show()

    normalized_pois = raw_pois.withColumn("category", normalized_category)
    return normalized_pois


def clean_catalogue(normalized_pois, centres):
    """Remove exact copies in the four countries. A left anti join excludes every ID with conflicting details.
    Return the cached unique rows too, so the caller can release them after indexing."""
    countries = [row.country for row in centres.select("country").distinct().collect()]
    candidate_pois = normalized_pois.filter(F.col("country").isin(*countries)).filter(
        "venue_id is not null"
    )

    unique_poi_rows = candidate_pois.dropDuplicates().cache()

    conflicting_pois = unique_poi_rows.groupBy("venue_id").count().filter("count > 1")

    clean_pois = unique_poi_rows.join(conflicting_pois.select("venue_id"), "venue_id", "left_anti")

    print(
        f"Identical POI copies in the four countries: {candidate_pois.count() - unique_poi_rows.count():,}"
    )

    print(f"Conflicting POI IDs in the four countries: {conflicting_pois.count():,}")

    invalid_coordinates = (
        "lat is null or lon is null or lat not between -90 and 90 or lon not between -180 and 180"
    )

    print(
        f"POIs with missing or out-of-range coordinates: {clean_pois.filter(invalid_coordinates).count():,}"
    )
    return clean_pois, unique_poi_rows


def city_catalogue(clean_pois, centres, scratch):
    """Keep one row per venue within 15 km. H3 maps coordinates to zone IDs.
    Check the join key before attaching these fields to millions of visits."""
    city_venues = urban_venues(clean_pois, centres)

    indexed = index_urban_pois(city_venues, zone_file(scratch))
    venues = (
        indexed.join(centres.select("city", "country"), "city").withColumn(
            "category_usable", category_is_usable("category")
        )
    ).cache()
    assert venues.count() == venues.select("venue_id").distinct().count()
    return venues


def clean_city_visits(scoped_events, train_end, validation_end):
    """Keep urban visits. Read local hours from the city clock, including daylight saving.
    Use UTC for time splits because a local hour can repeat when clocks change."""
    # Append the two named cells in the published Parquet column order.
    other_fields = [name for name in scoped_events.columns if name not in ("h3_6", "h3_7")]
    checkins_clean = (
        scoped_events.filter(F.col("city").isNotNull())
        .select(*other_fields, "h3_6", "h3_7")
        .withColumn("local_timezone", city_timezone())
        .withColumn("local_ts", F.from_utc_timestamp("utc_ts", F.col("local_timezone")))
        .withColumn("utc_offset_local", offset_minutes("utc_ts", "local_ts"))
        .withColumn("offset_status", offset_status())
        .withColumn("local_day", F.to_date("local_ts"))
        .withColumn("local_hour", F.hour("local_ts"))
        .withColumn("weekend", F.dayofweek("local_ts").isin(1, 7))
        .drop("local_ts")
        .withColumn("period", period_for(F.col("utc_ts"), train_end, validation_end))
    ).cache()
    return checkins_clean


def check_locations(checkins_clean):
    """Each city visit needs both zone IDs and a local clock. The user and time must still be unique."""
    missing_features = "h3_6 is null or h3_7 is null or utc_offset_local is null"
    assert checkins_clean.filter(missing_features).count() == 0
    assert checkins_clean.count() == checkins_clean.select("user_id", "utc_ts").distinct().count()


def zone_activity(train_events, enough_activity):
    """Create one profile per zone. In each six-hour band, average 1 for a match and 0 otherwise.
    Weekend visits overlap the time bands, so weekend share is a separate feature."""
    hour_share_columns = []
    for first_hour in range(0, 24, 6):
        last_hour = first_hour + 5
        in_band = F.col("local_hour").between(first_hour, last_hour)
        share_name = f"share_{first_hour:02d}_{last_hour:02d}"
        hour_share_columns.append(F.avg(in_band.cast("double")).alias(share_name))

    zone_support = (
        train_events.groupBy("city", "h3_7")
        .agg(
            *zone_activity_counts(),
            *hour_share_columns,
            F.avg(F.col("weekend").cast("double")).alias("share_weekend"),
        )
        .withColumn("eligible", enough_activity)
    ).cache()
    return zone_support


def study_calendar(spark, global_days, start, train_end, validation_end, test_end):
    """Make one row per UTC date, including missing dates. The end date is exclusive.
    A left join keeps every calendar day even if no user checked in anywhere."""
    first_day = date.fromisoformat(start)

    day_count = (date.fromisoformat(test_end) - first_day).days
    dates_in_study = spark.range(day_count).select(
        F.date_add(F.lit(first_day), F.col("id").cast("int")).alias("utc_day")
    )
    recorded_global_days = global_days.select("utc_day", "global_checkins")
    calendar = (
        dates_in_study.join(recorded_global_days, "utc_day", "left")
        .withColumn("has_global_data", F.col("global_checkins").isNotNull())
        .withColumn("period", period_for(F.col("utc_day"), train_end, validation_end))
    )
    return calendar, day_count


def daily_history(eligible_daily_zones, calendar, checkins_per_zone_and_day, day_count):
    """Cross each eligible zone with every date, then attach observed counts.
    Zero means no recorded visits to this zone on a day with records elsewhere.
    Null means the file has no records anywhere on that UTC date.
    With one row per date, lag 7 always reads the same weekday one week earlier."""
    daily_window = Window.partitionBy("city", "h3_6").orderBy("utc_day")

    calendar_per_zone = eligible_daily_zones.crossJoin(calendar.drop("global_checkins"))
    daily_counts_on_calendar = calendar_per_zone.join(
        checkins_per_zone_and_day, ["city", "h3_6", "utc_day"], "left"
    )
    counts_or_missing = daily_counts_on_calendar.withColumn(
        "checkins", F.when(F.col("has_global_data"), F.coalesce("count", F.lit(0)))
    ).drop("count")
    zone_slots = (
        counts_or_missing.withColumn("weekday_utc", F.dayofweek("utc_day"))
        .withColumn("checkins_1_day_ago", F.lag("checkins", 1).over(daily_window))
        .withColumn("checkins_7_days_ago", F.lag("checkins", 7).over(daily_window))
    ).cache()

    assert zone_slots.count() == eligible_daily_zones.count() * day_count

    assert zone_slots.filter("has_global_data != (checkins is not null)").count() == 0
    return zone_slots


def next_visits(checkins_clean, user_instants, venues, start, train_end, validation_end, test_end):
    """Find adjacent visits in UTC order. The semi join keeps all rows for users seen in our cities.
    An outside visit or an ambiguous second must break the chain. The arrival sets the split."""
    events_in_period = user_instants.filter(
        (F.col("utc_ts") >= start) & (F.col("utc_ts") < test_end)
    ).select("user_id", "utc_ts", "venue_id")
    events_for_urban_users = events_for_city_users(events_in_period, checkins_clean)
    pairs_with_gap = pairs_in_same_city(events_for_urban_users, venues)
    pairs = (
        pairs_with_gap.filter("gap_hours > 0").withColumn(
            "period", period_for(F.col("next_ts"), train_end, validation_end)
        )
    ).cache()
    return pairs


def compare_gaps(pairs):
    """For each time limit, divide zone changes by all pairs within that limit.
    Use development only, so the test cannot influence the choice."""
    changed_zone = F.col("h3_7") != F.col("next_h3_7")
    measures = [F.count("*").alias("same_city_pairs")]
    for hours in (1, 3, 6):
        within_limit = F.col("gap_hours") <= hours
        total = count_rows_matching(within_limit)
        changes = count_rows_matching(within_limit & changed_zone)
        percentage = F.round(100 * changes / total, 1)
        measures.append(total.alias(f"pairs_{hours}h"))
        measures.append(percentage.alias(f"pct_cell_change_{hours}h"))
    development = pairs.filter("period != 'test'")
    return development.groupBy("city").agg(*measures)


def add_categories(short_pairs):
    """Use the first visit for all inputs. Missing or damaged starting types become Unknown.
    A readable label with no matching rule gives null. Count null targets before filtering."""
    pairs_with_local_time = (
        short_pairs.withColumn("current_local_ts", F.from_utc_timestamp("utc_ts", city_timezone()))
        .withColumn("current_hour", F.hour("current_local_ts"))
        .withColumn("current_weekend", F.dayofweek("current_local_ts").isin(1, 7))
    )
    classified_pairs = pairs_with_local_time.withColumn(
        "current_group",
        F.when(
            category_is_usable("first_category"), category_group(F.col("first_category"))
        ).otherwise("Unknown"),
    ).withColumn(
        "label",
        F.when(category_is_usable("next_category"), category_group(F.col("next_category"))),
    )
    return classified_pairs


def show_label_counts(classified_pairs):
    """Count usable targets by period, then combine training and validation for comparison with 01."""
    pair_reconciliation = (
        classified_pairs.groupBy("city", "period")
        .agg(
            F.count("*").alias("pairs_up_to_3h"),
            count_rows_matching(F.col("label").isNull()).alias("unusable_targets"),
            count_rows_matching(F.col("label").isNotNull()).alias("pairs_with_usable_label"),
        )
        .orderBy("city", "period")
    )
    pair_reconciliation.show(20)

    dev_reconciliation = (
        classified_pairs.filter("period != 'test'")
        .groupBy("city")
        .agg(
            F.count("*").alias("dev_up_to_3h"),
            count_rows_matching(F.col("label").isNull()).alias("dev_unusable_targets"),
            count_rows_matching(F.col("label").isNotNull()).alias("dev_usable_label"),
        )
        .orderBy("city")
    )
    print("Train + validation: pairs up to 3 hours apart, and how many keep a usable label")
    dev_reconciliation.show()


def save_tables(tables, output_dir):
    """Write each Spark table to its own directory. Read it back and check column types and row count."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for table_name, dataframe in tables.items():
        destination = output_dir / table_name
        expected_count = dataframe.count()
        dataframe.write.mode("overwrite").parquet(str(destination))
        saved = dataframe.sparkSession.read.parquet(str(destination))
        assert saved.dtypes == dataframe.dtypes
        saved_count = saved.count()
        assert saved_count == expected_count
        print(f"{table_name:<24} {saved_count:>9,} rows")
    print(f"Output folder: {output_dir}")
