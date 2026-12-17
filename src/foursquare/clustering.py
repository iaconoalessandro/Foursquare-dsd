"""Fit and check groups of zones with similar time profiles. One input row is one zone."""

import pandas as pd
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Window
from pyspark.sql import functions as F

from .settings import KMEANS_MAX_ITER, LONDON_K


def valid_profiles(raw_profiles, hour_shares):
    """Reject missing or impossible shares. The weekend can overlap any hour band.
    Use the same order of the five features for every city."""
    shares = [*hour_shares, "share_weekend"]
    invalid_profile = F.lit(False)
    for column in shares:
        invalid_profile = (
            invalid_profile
            | F.col(column).isNull()
            | F.isnan(column)
            | ~F.col(column).between(0, 1)
        )
    hour_sum = sum(F.col(column) for column in hour_shares)
    invalid_profile = invalid_profile | (F.abs(hour_sum - 1) > 1e-8)

    print(
        "Profiles dropped (missing or invalid shares):",
        raw_profiles.filter(invalid_profile).count(),
    )
    assembler = VectorAssembler(inputCols=shares, outputCol="features")
    profiles = assembler.transform(raw_profiles.filter(~invalid_profile)).cache()
    return profiles


def cluster_scores(model, zones):
    """Score each zone against the centre assigned by the fitted clustering algorithm."""
    evaluator = ClusteringEvaluator(distanceMeasure="squaredEuclidean")
    assignments = model.transform(zones)

    # Store centres in a Spark array so Spark can calculate distances without a Python UDF.
    centre_vectors = []
    for centre in model.clusterCenters():
        coordinates = [F.lit(float(value)) for value in centre]
        centre_vectors.append(F.array(*coordinates))
    centre_table = F.array(*centre_vectors)

    point = vector_to_array("features")
    # Both the prediction and Spark array brackets use zero-based positions.
    assigned_centre = centre_table[F.col("prediction")]
    squared_terms = []
    for index in range(model.numFeatures):
        difference = point[index] - assigned_centre[index]
        squared_terms.append(difference * difference)
    squared_distance = sum(squared_terms)

    summary = (
        assignments.select("prediction", squared_distance.alias("squared_dist"))
        .agg(
            F.count("*").alias("zones"),
            F.countDistinct("prediction").alias("clusters_found"),
            F.sum("squared_dist").alias("SSE"),
            F.avg("squared_dist").alias("SSE_per_zone"),
        )
        .first()
        .asDict()
    )
    has_valid_silhouette = 1 < summary["clusters_found"] < summary["zones"]
    summary["silhouette"] = evaluator.evaluate(assignments) if has_valid_silhouette else None
    return summary


def choose_fold_k(sse_by_k):
    """We select the interior k with the largest gap between the endpoint line and the SSE curve."""
    first_k, first_sse = sse_by_k[0]
    last_k, last_sse = sse_by_k[-1]
    slope = (last_sse - first_sse) / (last_k - first_k)
    best_gap = float("-inf")
    for candidate_k, candidate_sse in sse_by_k[1:-1]:
        sse_on_line = first_sse + slope * (candidate_k - first_k)
        gap_below_line = sse_on_line - candidate_sse
        if gap_below_line > best_gap:
            best_gap = gap_below_line
            selected_k = candidate_k
    return selected_k


def assign_folds(london_zones, seed, n_folds):
    """Sort by a repeatable hash of the zone and seed. Assign folds in turn to balance their sizes."""
    fold_order = Window.partitionBy("city").orderBy(F.xxhash64("h3_7", F.lit(seed)), "h3_7")
    fold_zones = london_zones.withColumn(
        "fold", F.pmod(F.row_number().over(fold_order) - 1, F.lit(n_folds))
    ).cache()
    return fold_zones


def fit_zones(zones, k, seed, *, bisecting=False):
    """Give seeded Spark sampling the same row order and partition on every fit."""
    # Only the small zone table is serialised. Event processing stays distributed.
    ordered = zones.repartition(1).sortWithinPartitions("city", "h3_7")
    if bisecting:
        estimator = BisectingKMeans(k=k, seed=seed, maxIter=KMEANS_MAX_ITER,
                                    minDivisibleClusterSize=1.0)
    else:
        estimator = KMeans(k=k, seed=seed, maxIter=KMEANS_MAX_ITER)
    return estimator.fit(ordered)


def london_labels(assignments):
    """Return one integer label per eligible H3 cell in a portable order."""
    rows = assignments.select("h3_7", "prediction").orderBy("h3_7").toPandas()
    labels = rows.set_index("h3_7", verify_integrity=True).prediction
    if labels.index.hasnans or labels.isna().any() or set(labels) != set(range(LONDON_K)):
        raise ValueError("Expected complete London zone IDs and all configured clusters.")
    return labels.astype("int64")


def check_london_labels(labels, reference):
    """Check all keys and exact group IDs, including zones outside the taxi pilot."""
    if not reference.exists():
        print("No 03 export available. Using the independent fit without a comparison.")
        return
    saved = pd.read_csv(reference, dtype={"h3_7": str, "prediction": "int64"})
    expected = saved.set_index("h3_7", verify_integrity=True).prediction
    missing = expected.index.difference(labels.index)
    extra = labels.index.difference(expected.index)
    shared = labels.index.intersection(expected.index)
    changed = labels.loc[shared] != expected.loc[shared]
    if len(missing) or len(extra) or changed.any():
        raise ValueError(
            f"London clusters differ from 03: {len(missing)} missing, {len(extra)} extra, "
            f"{changed.sum()} changed IDs. Check the input profiles and rerun 03 and 08."
        )
    print(f"Verified against 03 · all {len(labels)} H3 cells and cluster IDs match.")


def validate_clusters(fold_zones, n_folds, candidates, seed, *, bisecting=False, fixed_k=None):
    """We fit each candidate on the training folds and select k using training SSE.
    Each row reports the held-out scores. When fixed_k is supplied, we also
    score that fit on the same held-out fold."""
    cv_rows = []
    for fold in range(n_folds):
        train_zones = fold_zones.filter(F.col("fold") != fold)
        validation_zones = fold_zones.filter(F.col("fold") == fold)
        models = {}
        errors = []
        for k in candidates:
            model = fit_zones(train_zones, k, seed, bisecting=bisecting)
            if len(model.clusterCenters()) != k:
                raise ValueError(f"Fold {fold + 1}: fewer than {k} centres fitted")
            models[k] = model
            errors.append((k, model.summary.trainingCost))
        chosen_k = choose_fold_k(errors)
        scores = cluster_scores(models[chosen_k], validation_zones)
        if fixed_k is not None:
            reference = scores if chosen_k == fixed_k else cluster_scores(models[fixed_k], validation_zones)
            scores = {**scores, "fixed_k": fixed_k, "fixed_groups": reference["clusters_found"],
                      "fixed_SSE_per_zone": reference["SSE_per_zone"],
                      "fixed_silhouette": reference["silhouette"]}
        cv_rows.append({"fold": fold + 1, "k": chosen_k, **scores})
    return pd.DataFrame(cv_rows)


def elbow_table(london_zones, candidates, seed):
    """Return total squared error and group sizes for each k using all London zones."""
    sse_rows = []
    for k in candidates:
        model = fit_zones(london_zones, k, seed)
        sse_rows.append((k, model.summary.trainingCost, list(model.summary.clusterSizes)))

    sse_table = pd.DataFrame(sse_rows, columns=["k", "SSE", "zones_per_cluster"])
    return sse_table


def dominant_band_counts(assignments, hour_shares):
    """Count zones by busiest band, using the first band in a tie."""
    dominant_band = F.array_position(F.array(*hour_shares), F.greatest(*hour_shares))
    return assignments.groupBy("prediction", dominant_band.alias("dominant_band_1_to_4")).count().orderBy(
        "prediction", "dominant_band_1_to_4"
    )


def profile_means(assignments, hour_shares):
    """Each zone contributes once to its group mean."""
    profile_summary = (
        assignments.groupBy("prediction")
        .agg(
            F.count("*").alias("zones"),
            *[F.avg(column).alias(column) for column in [*hour_shares, "share_weekend"]],
        )
        .orderBy("prediction")
        .toPandas()
        .set_index("prediction")
    )
    return profile_summary


def top_categories(city_events, with_clusters):
    """Compare the four leading categories of each cluster with the full city.
    The city denominator includes visits outside the selected zones. Rank after calculating shares."""
    city_category_counts = city_events.groupBy("category").count()
    city_total_window = Window.partitionBy(F.lit(1))
    city_category = city_category_counts.withColumn(
        "city_share_pct", 100 * F.col("count") / F.sum("count").over(city_total_window)
    ).drop("count")

    cluster_categories = with_clusters.groupBy("prediction", "category").agg(
        F.count("*").alias("events"),
        F.countDistinct("venue_id").alias("venues"),
    )
    category_total_window = Window.partitionBy("prediction")
    category_rank_window = Window.partitionBy("prediction").orderBy(F.desc("events"), "category")

    top_cluster_categories = (
        cluster_categories.withColumn(
            "cluster_share_pct", 100 * F.col("events") / F.sum("events").over(category_total_window)
        )
        .withColumn("rank", F.row_number().over(category_rank_window))
        .filter("rank <= 4")
        .join(city_category, "category")
        .orderBy("prediction", "rank")
    )
    return top_cluster_categories
