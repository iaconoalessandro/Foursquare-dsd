"""Code used by all the Foursquare notebooks (EDA, preprocessing and models).

It reads the TSV files of TIST2015, starts a local Spark session in UTC, assigns
POIs within 15 km of a selected centre in the same country, adds the
H3 cells and builds pairs of consecutive check-ins of the same user.
"""

import csv
import os
from pathlib import Path

from pyspark import __version__ as pyspark_version
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from .category_fallback import classify_unlisted

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CITY_NAMES = {"London": "London", "Paris": "Paris", "Madrid": "Madrid", "Milan": "Milan"}


def data_directory():
    """Find the raw TSV files from the project root or use a custom input folder."""
    default = PROJECT_ROOT / "data" / "raw" / "dataset_TIST2015"
    return Path(os.environ.get("FOURSQUARE_DATA_DIR", default)).expanduser().resolve()


def prepare_windows_hadoop():
    """Makes the Hadoop tools needed to write Parquet available to Spark on Windows."""
    if os.name != "nt":
        return
    hadoop_dir = os.environ.get("HADOOP_HOME")
    if not hadoop_dir and os.environ.get("LOCALAPPDATA"):
        installed = Path(os.environ["LOCALAPPDATA"]) / "DDAM" / "hadoop" / "hadoop-3.5.0"
        if (installed / "bin" / "winutils.exe").is_file():
            hadoop_dir = str(installed)
            os.environ["HADOOP_HOME"] = hadoop_dir
    if hadoop_dir:
        os.environ["PATH"] = str(Path(hadoop_dir) / "bin") + os.pathsep + os.environ["PATH"]


def start_spark(name, threads, partitions):
    """Starts Spark locally. UTC gives every notebook the same time reference."""
    prepare_windows_hadoop()
    builder = (
        SparkSession.builder.master(f"local[{threads}]")
        .appName(name)
        # Local tasks share the driver heap. Aggregations over all check-ins
        # can exhaust 1 GB with 16 concurrent tasks.
        .config("spark.driver.memory", "4g")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", str(partitions))
        .config("spark.ui.showConsoleProgress", "false")
    )
    # In Spark 4.2.0 the zero-metrics filter can call isZero() when a cache
    # accumulator is still being initialised (SPARK-57547).
    heartbeat_filter = "spark.executor.heartbeat.dropZeroAccumulatorUpdates"
    needs_heartbeat_workaround = pyspark_version.split("+", 1)[0] == "4.2.0"
    if needs_heartbeat_workaround:
        builder.config(heartbeat_filter, "false")

    spark = builder.getOrCreate()
    if needs_heartbeat_workaround and spark.sparkContext.getConf().get(heartbeat_filter) != "false":
        raise RuntimeError(
            "Restart the kernel to apply the fix to the Spark session that is already running."
        )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def city_timezone(default=None):
    """Maps each city to its time zone, which also handles daylight saving time."""
    city = F.col("city")
    return (
        F.when(city == "London", "Europe/London")
        .when(city == "Paris", "Europe/Paris")
        .when(city == "Madrid", "Europe/Madrid")
        .when(city == "Milan", "Europe/Rome")
        .otherwise(default)
    )


def read_tsv(spark, directory, suffix, schema):
    """Reads one of the three tab-separated files."""
    path = directory / f"dataset_TIST2015_{suffix}.txt"
    return spark.read.option("sep", "\t").option("quote", "").schema(schema).csv(str(path))


URBAN_SCHEMAS = {
    "Checkins": "user_id string, venue_id string, timestamp_raw string, utc_offset int",
    "Cities": (
        "city string, city_lat double, city_lon double, country string, "
        "country_name string, city_type string"
    ),
    "POIs": "venue_id string, lat double, lon double, category string, country string",
}


def read_urban_table(spark, directory, name):
    """Use the catalogue types for the EDA. Notebook 02 reads raw offsets as text."""
    return read_tsv(spark, directory, name, URBAN_SCHEMAS[name])


def eligible_zone(checkins, users, weeks, prefix=""):
    """Require all three minimums, including equality. Counts come from training only."""
    return (
        (F.col(prefix + "checkins") >= checkins)
        & (F.col(prefix + "users") >= users)
        & (F.col(prefix + "weeks") >= weeks)
    )


def count_rows_matching(condition):
    """Counts the rows where the condition is true."""
    return F.count(F.when(condition, 1))


def zone_activity_counts(prefix=""):
    """Counts check-ins, users and UTC weeks in a zone (the last two without repeats)."""
    return [
        F.count("*").alias(prefix + "checkins"),
        F.countDistinct("user_id").alias(prefix + "users"),
        F.countDistinct(F.date_trunc("week", "utc_ts")).alias(prefix + "weeks"),
    ]


def with_utc(events, text_column="timestamp_raw"):
    """Parse UTC after skipping the weekday. Notebook 02 also checks the weekday against the date."""
    # Spark counts from 1. Skip the three-letter weekday and its space.
    text_without_weekday = F.substring(text_column, 5, 40)
    return events.withColumn(
        "utc_ts", F.try_to_timestamp(text_without_weekday, F.lit("MMM dd HH:mm:ss Z yyyy"))
    )


def urban_venues(pois, centres):
    """Gives each POI the nearest city centre of its country, if it is 15 km away or less."""
    # centres has four rows, so broadcasting it avoids a shuffle.
    same_country_pois = pois.join(F.broadcast(centres), "country")

    # A cheap box of about 17 km first, so the Haversine below runs on far fewer rows.
    valid_coords_pois = same_country_pois.filter(
        F.col("lat").between(-90, 90) & F.col("lon").between(-180, 180)
    )
    nearby_box_pois = valid_coords_pois.filter(
        (F.abs(F.col("lat") - F.col("city_lat")) <= 0.15)
        & (F.abs(F.col("lon") - F.col("city_lon")) <= 0.25)
    )

    return nearest_venues(nearby_box_pois)


def nearest_venues(nearby_box_pois):
    """Measure distance on a sphere. Each candidate row links a venue and a centre.

    Haversine uses latitude and longitude in radians. A box alone would keep
    points near its corners even when they are over 15 km from the centre.
    The final rank leaves at most one city per venue, so joining cannot add visits.
    """
    latitude_difference = F.radians(F.col("lat") - F.col("city_lat"))
    longitude_difference = F.radians(F.col("lon") - F.col("city_lon"))
    haversine_value = F.pow(F.sin(latitude_difference / 2), 2) + (
        F.cos(F.radians("lat"))
        * F.cos(F.radians("city_lat"))
        * F.pow(F.sin(longitude_difference / 2), 2)
    )
    earth_diameter_km = 12742
    distance_km = earth_diameter_km * F.asin(F.sqrt(haversine_value))
    pois_in_radius = nearby_box_pois.withColumn("distance_km", distance_km).filter(
        "distance_km <= 15"
    )

    # A POI near two centres goes to the closer one. The extra sort keys make ties repeatable.
    priority_window = Window.partitionBy("venue_id").orderBy(
        "distance_km", "city", "lat", "lon", "category"
    )
    nearest_city_pois = (
        pois_in_radius.withColumn("priority", F.row_number().over(priority_window))
        .filter("priority = 1")
        .select("venue_id", "city", "lat", "lon", "distance_km", "category")
    )
    return nearest_city_pois


def index_urban_pois(venues, path):
    """Adds the H3 cells of the city POIs (in Python, via a temporary TSV) and reads them back in Spark."""
    # Convert each venue once, even if it has thousands of visits.
    # H3 assigns a cell ID to a point. The higher the level, the smaller the cell.
    # Stream one row at a time. Keep the file until Spark has finished reading it.
    import h3

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in venues.toLocalIterator():
            cells = [h3.latlng_to_cell(row.lat, row.lon, level) for level in (6, 7)]
            writer.writerow(list(row) + cells)
    schema = (
        "venue_id string, city string, lat double, lon double, distance_km double, "
        "category string, h3_6 string, h3_7 string"
    )
    return (
        venues.sparkSession.read.option("sep", "\t")
        .option("quote", "")
        .schema(schema)
        .csv(str(path))
    )


CLASS_LABELS = {
    "Transport": "Transport",
    "Food": "Food",
    "Nightlife": "Nightlife",
    "Shopping & Services": "Shopping",
    "Work & Study": "Work",
    "Home & Lodging": "Home",
    "Public space & Outdoors": "Outdoors",
    "Leisure & Culture": "Leisure",
}


def category_group(category):
    """Look up the approved labels. Never use visit counts or outcomes as inputs."""
    path = PROJECT_ROOT / "docs/category_study/category_grouping_proposed.csv"
    lookup = {}
    with path.open(encoding="utf-8", newline="") as catalogue:
        for row in csv.DictReader(catalogue):
            key = row["category"].lower()
            if key in lookup:
                raise ValueError(f"Duplicate venue category: {key}")
            lookup[key] = CLASS_LABELS[row["proposed_class"]]

    # Spark embeds the small dictionary in the query. No per-event Python calls.
    text = F.lower(category)
    # create_map expects alternating category names and class names.
    entries = []
    for category, group in lookup.items():
        entries.extend([F.lit(category), F.lit(group)])
    known_class = F.element_at(F.create_map(*entries), text)
    return F.coalesce(known_class, classify_unlisted(text))


def events_for_city_users(events, urban):
    """Keep the entire history of each urban user, including trips elsewhere."""
    urban_users = urban.select("user_id").distinct()
    return events.join(F.broadcast(urban_users), "user_id", "left_semi")


def group_instants(events, *audit_fields):
    """Collapse a user-second to one venue. A conflict leaves a gap in the sequence."""
    timestamps = events.groupBy("user_id", "utc_ts").agg(
        # Different extremes prove that this instant has conflicting venues.
        F.min("venue_id").alias("first_venue"),
        F.max("venue_id").alias("last_venue"),
        *audit_fields,
    )
    return (
        timestamps.withColumn("ambiguous", F.col("first_venue") != F.col("last_venue"))
        .withColumn("venue_id", F.when(~F.col("ambiguous"), F.col("first_venue")))
        .drop("first_venue", "last_venue")
    )


def consecutive_pairs(raw, urban, venues, start, end):
    """Pairs each check-in with the user's next one (UTC order) and keeps pairs in the same city."""
    # EDA only checks ID presence. Notebook 02 also validates their format.
    events = with_utc(events_for_city_users(raw, urban))
    in_period = events.filter((F.col("utc_ts") >= start) & (F.col("utc_ts") < end))
    return pairs_in_same_city(group_instants(in_period), venues)


def pairs_in_same_city(unique_instants, venues):
    """Return one row per adjacent pair in the same city, including its UTC gap.

    Each input row is one user at one second. A missing venue still occupies
    its place in time. For London, unknown, London we get no London pair.
    """
    # Left join: check-ins outside the cities and the null rows above must stay as gaps.
    venue_lookup = venues.select("venue_id", "city", "category", "h3_7")
    sequence = unique_instants.join(F.broadcast(venue_lookup), "venue_id", "left")

    # Order by UTC: local time repeats an hour when the clocks go back.
    user_window = Window.partitionBy("user_id").orderBy("utc_ts")
    zone = F.col("h3_7")
    next_events = sequence.select(
        "user_id",
        "city",
        zone.alias("h3_7"),
        F.col("category").alias("first_category"),
        F.lead("utc_ts").over(user_window).alias("next_ts"),
        "utc_ts",
        F.lead("city").over(user_window).alias("next_city"),
        F.lead(zone).over(user_window).alias("next_h3_7"),
        F.lead("category").over(user_window).alias("next_category"),
    )
    same_city_pairs = next_events.filter("city = next_city")
    pairs_with_gap = same_city_pairs.withColumn(
        "gap_hours",
        (F.col("next_ts").cast("long") - F.col("utc_ts").cast("long")) / 3600,
    )
    return pairs_with_gap


def zone_file(scratch):
    """Use a separate temporary file for each run of the EDA or preprocessing."""
    return Path(scratch.name) / "pois_h3.tsv"
