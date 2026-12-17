"""Small shared operations for the two London planning notebooks."""

import gzip
import json

import h3
import pandas as pd
from pyspark.sql import functions as F

from .foursquare_models import PILOT_CITY, prepared_directory, read_prepared

ZONE_NAMES = {
    "87194ad32ffffff": "Waterloo / Holborn",
    "87194ad30ffffff": "City / Aldgate",
    "87195da4dffffff": "King's Cross",
    "87195da49ffffff": "West End",
    "87194ad36ffffff": "Clerkenwell",
    "87195da4bffffff": "Hyde Park",
    "87194ad16ffffff": "Victoria / Belgravia",
    "87194ad34ffffff": "Shoreditch",
    "87195da48ffffff": "Marylebone",
    "87194ad14ffffff": "Westminster / Lambeth",
}


def area(cell):
    """Short map reference only. Retain the H3 key for areas without a label."""
    return ZONE_NAMES.get(cell, cell)


def london_pairs(spark):
    """Return all London check-ins and the original pairs with both endpoints restored."""
    root = prepared_directory()
    visits = read_prepared(spark, root, "checkins_clean").filter(F.col("city") == PILOT_CITY)
    pairs = read_prepared(spark, root, "transitions_all_cities").filter(F.col("city") == PILOT_CITY)
    origins = visits.select(
        "user_id", "utc_ts", "local_day", "h3_7", F.col("period").alias("start_period")
    )
    destinations = visits.select(
        "user_id", F.col("utc_ts").alias("next_ts"), F.col("h3_7").alias("destination")
    )
    located = (
        pairs.join(origins, ["user_id", "utc_ts"], "left")
        .join(destinations, ["user_id", "next_ts"], "left")
        .cache()
    )
    assert located.count() == pairs.count(), "An endpoint matched more than once."
    assert not located.filter("h3_7 is null or destination is null").take(1)
    return visits, located


def read_inventory(folder):
    """Read TfL point snapshots. Station coordinates are lat, lon, GeoJSON reverses them."""
    with gzip.open(folder / "BikePoint.json.gz") as source:
        stations = pd.DataFrame(json.load(source))[["commonName", "lat", "lon"]]
    stations = stations.rename(columns={"commonName": "station"})
    stations = stations.loc[~stations.station.duplicated(keep=False)].copy()
    stations["h3_7"] = [h3.latlng_to_cell(row.lat, row.lon, 7) for row in stations.itertuples()]

    with gzip.open(folder / "cycle_parking.json.gz") as source:
        sites = []
        for feature in json.load(source)["features"]:
            fields = feature["properties"]
            lon, lat = feature["geometry"]["coordinates"]
            sites.append((fields["FEATURE_ID"], lat, lon, fields["PRK_CPT"], fields["SVDATE"]))
    parking = pd.DataFrame(sites, columns=["site", "lat", "lon", "spaces", "survey"])
    assert parking.site.is_unique and parking.spaces.dropna().ge(0).all()
    return stations, parking


def station_days(journeys, start, end, windows):
    """Count each endpoint on its own local date. Return one active station-day per window."""
    endpoints = []
    for side, sign in [("Start", -1), ("End", 1)]:
        endpoint = journeys.select(
            F.col(f"{side} station").alias("station"),
            F.to_timestamp(f"{side} date", "yyyy-MM-dd HH:mm").alias("stamp"),
            F.lit(sign).alias("change"),
        )
        endpoints.append(endpoint)
    events = endpoints[0].unionByName(endpoints[1]).withColumn("day", F.to_date("stamp"))
    assert not events.filter("stamp is null or station is null").take(1)
    weekdays = events.filter(
        (F.col("day") >= start) & (F.col("day") < end) & F.dayofweek("day").between(2, 6)
    )
    # Each source time is a London wall clock string. Do not shift it a second time.
    hour = F.hour("stamp")
    window = F.lit(None).cast("string")
    for title, (first, stop) in windows.items():
        window = F.when((hour >= first) & (hour < stop), title).otherwise(window)
    return (
        weekdays.withColumn("window", window).filter("window is not null")
        .groupBy("station", "day", "window")
        .agg(F.count_if(F.col("change") == -1).alias("departures"),
             F.count_if(F.col("change") == 1).alias("arrivals"))
        .withColumn("net", F.col("arrivals") - F.col("departures"))
    )


def nearby_parking(centre, inventory, radius):
    """Select surveyed sites by great-circle distance in metres."""
    distances = [
        h3.great_circle_distance((centre.lat, centre.lon), (p.lat, p.lon), unit="m")
        for p in inventory.itertuples()
    ]
    return inventory.loc[[distance <= radius for distance in distances]]


def allocate(weights, fleet):
    """Largest remainders with a deterministic H3 tie break. Index must be unique."""
    assert weights.index.is_unique and weights.ge(0).all() and weights.sum() > 0
    # Integer division keeps exact ties. Stable sorting preserves ascending H3 order.
    numerator = weights.sort_index() * fleet
    assigned = (numerator // weights.sum()).astype(int)
    remainders = (numerator % weights.sum()).sort_values(ascending=False, kind="stable")
    extras = remainders.index[:fleet - assigned.sum()]
    assigned.loc[extras] += 1
    assert assigned.sum() == fleet
    return assigned


def tie_sensitivity(zones, fleet, metric, rule):
    """Bound held-out overlap across tied last seats after the plan is fixed."""
    total = zones[metric].sum()
    base, remainder = divmod(zones[metric] * fleet, total)
    seats = fleet - base.sum()
    if not seats:
        return
    cutoff = remainder.nlargest(seats).min()
    tied = remainder == cutoff
    available = int(seats - (remainder > cutoff).sum())
    if available == tied.sum():
        return
    # An extra car adds at most 1/fleet of overlap, capped by the unserved share.
    observed = zones.later_pairs / zones.later_pairs.sum()
    fixed = (base + (remainder > cutoff).astype(int)) / fleet
    overlap = pd.concat([observed, fixed], axis=1).min(axis=1).sum()
    gain = (observed - fixed)[tied].clip(0, 1 / fleet)
    winners = zones.loc[tied & (zones[rule] > base), "h3_7"]
    assert len(winners) == available
    return dict(rule=rule, tied=int(tied.sum()), seats=available,
                remainder=cutoff / total, awarded=", ".join(winners),
                low_pct=100 * (overlap + gain.nsmallest(available).sum()),
                high_pct=100 * (overlap + gain.nlargest(available).sum()))
