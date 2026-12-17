"""Build sequences of visits from adjacent pairs and find common ordered patterns."""

from pyspark.ml.fpm import PrefixSpan
from pyspark.sql import Window
from pyspark.sql import functions as F


def number_sessions(dev_pairs):
    """Within one user and city, compare the start of each pair with the previous arrival.
    Start a session on the first row and whenever the two times differ."""
    user_city = Window.partitionBy("city", "user_id").orderBy("utc_ts")
    up_to_current_pair = user_city.rowsBetween(Window.unboundedPreceding, Window.currentRow)

    with_session_breaks = dev_pairs.withColumn(
        "previous_arrival", F.lag("next_ts").over(user_city)
    ).withColumn(
        "starts_session", F.when(F.col("utc_ts") == F.col("previous_arrival"), 0).otherwise(1)
    )
    chained_pairs = with_session_breaks.withColumn(
        "session_id", F.sum("starts_session").over(up_to_current_pair)
    )
    return chained_pairs


def build_sessions(dev_pairs):
    """Sort the pairs in each session by time. For A to B and B to C, record A, B, C once each.
    Each inner list has one category because each visit is one event.
    A session with n visits must account for n minus one input pairs."""
    chained_pairs = number_sessions(dev_pairs)
    session_pairs = chained_pairs.groupBy("city", "user_id", "session_id").agg(
        F.sort_array(F.collect_list(F.struct("utc_ts", "current_group", "label"))).alias("pairs")
    )

    # Categories visited: the first check-in, then the end of every pair.
    session_categories = session_pairs.withColumn(
        "categories",
        F.concat(
            F.array(F.col("pairs")[0]["current_group"]),
            F.transform("pairs", lambda pair: pair["label"]),
        ),
    )

    # PrefixSpan wants the ordered list, one item per check-in.
    sessions = session_categories.select(
        "city",
        "user_id",
        "session_id",
        F.size("categories").alias("checkins"),
        F.transform("categories", lambda category: F.array(category)).alias("sequence"),
    ).cache()

    # Sessions rebuilt must give back the same number of pairs.
    assert sessions.agg(F.sum(F.col("checkins") - 1)).first()[0] == dev_pairs.count(), (
        "Rebuilt pairs do not match the input pairs."
    )
    return sessions


def frequent_patterns(london_sessions, n_sessions, min_support, max_length):
    """PrefixSpan extends frequent prefixes in time order. Matching steps may have gaps.
    Divide by all London sessions, including short ones. Return one row per frequent sequence.
    The notebook filters the result by length before displaying the two rankings."""
    miner = PrefixSpan(sequenceCol="sequence", minSupport=min_support, maxPatternLength=max_length)
    ordered_patterns = (
        miner.findFrequentSequentialPatterns(london_sessions)
        .select(
            F.size("sequence").alias("length"),
            F.concat_ws(" -> ", F.transform("sequence", lambda step: step[0])).alias("sequence"),
            F.col("freq").alias("sessions"),
            F.round(F.col("freq") / n_sessions, 4).alias("support"),
        )
        .cache()
    )
    return ordered_patterns
