"""Predict the next venue type from the starting type, local hour and weekend flag.

Every row represents two consecutive visits. Only the first provides inputs.
Keep the class order fixed across folds, baselines, predictions and plots.
"""

from dataclasses import dataclass
from functools import partial

from pyspark.ml import Pipeline, Transformer
from pyspark.ml.classification import MultilayerPerceptronClassifier
from pyspark.ml.feature import (
    Imputer,
    StringIndexerModel,
    VectorAssembler,
)
from pyspark.sql import DataFrame, functions as F

from . import london_vs_cities
from .foursquare_models import (
    compare_on_cv,
    fit_final,
    summarize_cv_scores,
    validation_rows,
)
from .foursquare_urban import CLASS_LABELS
from .settings import markov_space, mlp_space

LABELS = list(CLASS_LABELS.values())
CURRENT_GROUPS = [*LABELS, "Unknown"]


families = {"MLP": mlp_space, "Markov": markov_space}


def label_index():
    """Give each class its fixed position from 0 to 7, even if a fold lacks one class."""

    return StringIndexerModel.from_labels(LABELS, inputCol="label", outputCol="label_id")


class PreparePairInputs(Transformer):
    """Flag missing inputs before the training-only imputers fill them."""

    def _transform(self, rows):
        group = F.col("current_group")
        hour = F.col("current_hour")
        weekend = F.col("current_weekend")
        valid_hour = hour.between(0, 23)
        return rows.withColumns({
            "current_group_clean": F.when(group.isin(CURRENT_GROUPS), group).otherwise("Unknown"),
            "hour_num": F.when(valid_hour, hour).cast("double"),
            "weekend_num": weekend.cast("double"),
            "hour_missing": (hour.isNull() | ~valid_hour).cast("double"),
            "weekend_missing": weekend.isNull().cast("double"),
        })


# The vector positions must follow LABELS, even when a fold lacks a category.
GROUP_FLAGS = {group: f"group_{index}" for index, group in enumerate(CURRENT_GROUPS)}


class EncodePairInputs(Transformer):
    """Make one indicator per starting group and put the hour on a clock face."""

    def _transform(self, rows):
        indicators = []
        for group, flag in GROUP_FLAGS.items():
            belongs_to_group = F.col("current_group_clean") == group
            indicators.append(belongs_to_group.cast("double").alias(flag))

        angle = 2 * F.pi() * F.col("hour_filled") / 24
        return rows.select(
            "city", "label", "current_group_clean", "hour_filled", "weekend_filled",
            "hour_missing", "weekend_missing", *indicators,
            F.sin(angle).alias("hour_sin"), F.cos(angle).alias("hour_cos"),
        )


def feature_pipeline():
    """Fit on earlier pairs only. Keep the answer outside the feature vector."""
    feature_cols = [
        *GROUP_FLAGS.values(), "hour_sin", "hour_cos", "weekend_filled",
        "hour_missing", "weekend_missing",
    ]
    return Pipeline(stages=[
        PreparePairInputs(),
        Imputer(inputCols=["hour_num"], outputCols=["hour_filled"], strategy="median"),
        Imputer(inputCols=["weekend_num"], outputCols=["weekend_filled"], strategy="mode"),
        EncodePairInputs(),
        label_index(),
        VectorAssembler(inputCols=feature_cols, outputCol="features"),
    ])


def confusion_metrics(rows):
    """Read counts by true and predicted class, including classes with no matches.

    For each class, the row total is the real number of examples and the column
    total is the number of predictions. Their intersection counts correct answers.
    A zero denominator gives a score of zero. Average all eight F1 scores equally.
    """
    counts = {}
    for row in rows:
        actual_class = int(row.label_id)
        predicted_class = int(row.prediction)
        counts[(actual_class, predicted_class)] = row["count"]
    # Rows of the confusion matrix are true classes. Columns are predictions.
    total = sum(counts.values())
    per_class = []
    for index, label in enumerate(LABELS):
        true_positive = counts.get((index, index), 0)
        support = sum(counts.get((index, other), 0) for other in range(len(LABELS)))
        predicted = sum(counts.get((other, index), 0) for other in range(len(LABELS)))
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        # Equivalent to the harmonic mean of precision and recall.
        f1 = 2 * true_positive / (support + predicted) if support + predicted else 0.0
        per_class.append(
            {"class": label, "support": support, "precision": precision, "recall": recall, "F1": f1}
        )
    correct_predictions = sum(
        counts.get((class_id, class_id), 0) for class_id in range(len(LABELS))
    )
    accuracy = correct_predictions / total if total else None
    macro = sum(item["F1"] for item in per_class) / len(LABELS)
    return total, accuracy, macro, per_class


def macro_f1(predictions):
    """Collect at most eight times eight counts. Every class has equal weight."""
    small_matrix = predictions.groupBy("label_id", "prediction").count().collect()
    _, _, score, _ = confusion_metrics(small_matrix)
    return score


def classification_metrics(predictions, family):
    """Summarise the predictions of one model on one set of pairs."""
    counts = predictions.groupBy("label_id", "prediction").count().collect()
    total, accuracy, macro, _ = confusion_metrics(counts)
    return {"model": family, "rows": total, "accuracy": accuracy, "F1_macro": macro}


BASELINE_COLUMNS = {
    "Most frequent class": "majority_prediction",
    "Same current category": "same_group_prediction",
}


def classification_baselines(history, evaluation):
    """Adds the two baselines, from the training data of the case and the first check-in."""
    # Most common class in training.
    majority = history.groupBy("label").count().orderBy(F.desc("count"), "label").first().label
    majority_id = F.lit(LABELS.index(majority))

    # Next = current category (0 to 7). If it is Unknown, use the most common class.
    label_positions = F.array(*[F.lit(label) for label in LABELS])
    current_id = F.array_position(label_positions, F.col("current_group")) - 1
    return (
        label_index()
        .transform(evaluation)
        .withColumn("majority_prediction", majority_id)
        .withColumn(
            "same_group_prediction", F.when(current_id >= 0, current_id).otherwise(majority_id)
        )
    )


def validate_baselines(london_pairs, windows):
    """Train before the cut and score only pairs with both visits in the future block."""
    baseline_scores = {name: [] for name in BASELINE_COLUMNS}
    for start, end in windows:
        history = london_pairs.filter(F.col("next_ts") < F.lit(start))
        validation = validation_rows(london_pairs, start, end, "next_ts", "utc_ts")
        references = classification_baselines(history, validation)
        for name, column in BASELINE_COLUMNS.items():
            predictions = references.withColumn("prediction", F.col(column))
            baseline_scores[name].append(macro_f1(predictions))
    results = []
    for name, scores in baseline_scores.items():
        results.append(summarize_cv_scores(name, {}, scores))
    return results


markov_keys = ["current_group_clean", "hour_band", "is_weekend"]
label_counts = [f"visits_{index}" for index in range(len(LABELS))]


def markov_context(rows, hours):
    """Group hours into equal bands. A context is a starting group, band and weekend flag."""
    return rows.withColumn("hour_band", F.floor(F.col("hour_filled") / hours)).withColumn(
        "is_weekend", F.col("weekend_filled").cast("int")
    )


@dataclass
class MarkovModel:
    """Keep the two training count tables and the overall probabilities together."""

    by_context: DataFrame
    by_group: DataFrame
    prior: list
    settings: dict

    def transform(self, rows):
        return predict_markov(self, rows)


def fit_markov(train, settings):
    """Count arrivals at three levels, from a detailed context to the whole training set.
    Only the eight overall totals need to leave Spark. Each count table stays distributed.
    """
    context = markov_context(train, settings["hours"])
    counters = []
    group_counters = []
    for index, name in enumerate(label_counts):
        count = F.count_if(F.col("label_id") == index)
        counters.append(count.alias(name))
        group_counters.append(count.alias(f"group_{name}"))
    counts_by_context = context.groupBy(*markov_keys).agg(
        F.count("*").alias("local_total"), *counters
    )
    counts_by_starting_group = context.groupBy("current_group_clean").agg(
        F.count("*").alias("group_total"),
        *group_counters,
    )
    prior_counts = context.agg(*counters).first()
    total = sum(prior_counts)
    prior = [count / total for count in prior_counts]
    return MarkovModel(counts_by_context, counts_by_starting_group, prior, settings)


def predict_markov(model, rows):
    """Estimate a probability for each possible arrival. Give alpha extra observations
    to the broader distribution. With zero local observations, it supplies the whole estimate.
    The first maximum in the fixed class order wins a tie.
    """
    settings = model.settings
    with_counts = (
        markov_context(rows, settings["hours"])
        .join(F.broadcast(model.by_context), markov_keys, "left")
        .join(F.broadcast(model.by_group), "current_group_clean", "left")
    )
    alpha = settings["alpha"]

    scores = []
    # First smooth the starting group with the city average, then the context with the group.
    for name, global_probability in zip(label_counts, model.prior):
        group_count = F.coalesce(F.col(f"group_{name}"), F.lit(0))
        group_total = F.coalesce(F.col("group_total"), F.lit(0))
        group_probability = (group_count + alpha * global_probability) / (group_total + alpha)
        local_count = F.coalesce(F.col(name), F.lit(0))
        local_total = F.coalesce(F.col("local_total"), F.lit(0))
        context_probability = (local_count + alpha * group_probability) / (local_total + alpha)
        scores.append(context_probability)

    return with_counts.withColumn("markov_scores", F.array(*scores)).withColumn(
        "prediction", F.expr("array_position(markov_scores, array_max(markov_scores)) - 1")
    )


def fit_classifier(family, settings, train, seed):
    """Fits one classifier. The MLP input size is read from the features vector."""
    if family == "Markov":
        return fit_markov(train, settings)
    n_features = train.first()["features"].size
    return MultilayerPerceptronClassifier(
        labelCol="label_id",
        layers=[n_features, settings["hidden"], len(LABELS)],
        maxIter=settings["maxIter"],
        seed=seed,
    ).fit(train)


def predict_classification(model, rows):
    """Both the fitted network and Markov counts transform one row per pair."""
    return model.transform(rows)


def tune_models(london_pairs, features_pipeline, windows, trials, seed):
    """Return the best configuration per family by mean validation macro F1.
    A pair crossing the start of a validation period stays out of that period."""
    # partial fixes the seed while the search changes the model settings.
    cv_results = compare_on_cv(
        table=london_pairs,
        pipeline=features_pipeline,
        windows=windows,
        target_time="next_ts",
        input_time="utc_ts",
        families=families,
        fit_model=partial(fit_classifier, seed=seed),
        predict=predict_classification,
        score=macro_f1,
        direction="maximize",
        n_trials=trials,
        seed=seed,
    )
    return cv_results


def evaluate_models(london_pairs, features_pipeline, cv_results, test, references, seed):
    """Score both rules and both models on the same London pairs. Keep the fitted models for error analysis."""
    test_rows = []
    for name, column in BASELINE_COLUMNS.items():
        predictions = references.withColumn("prediction", F.col(column))
        test_rows.append(classification_metrics(predictions, name))

    fitted_models = {}
    fit_model = partial(fit_classifier, seed=seed)
    for row in cv_results:
        family = row["model"]
        transformer, model = fit_final(
            london_pairs, features_pipeline, fit_model, family, row["parameters"], "next_ts"
        )
        fitted_models[family] = (transformer, model)
        predictions = predict_classification(model, transformer.transform(test))
        test_rows.append(classification_metrics(predictions, family))
    return fitted_models, test_rows


def compare_cities(pairs, features_pipeline, row, seed):
    """Compare the London model with local fits on the same city test pairs. Keep London settings."""

    return london_vs_cities.compare_classification(
        pairs,
        features_pipeline,
        partial(fit_classifier, seed=seed),
        predict_classification,
        classification_metrics,
        row["model"],
        row["parameters"],
    )


def real_transition_tables(dataset):
    """Count observed transitions. Each percentage uses all pairs from one starting class.
    An empty row stays at zero. Unknown can appear only as a starting row.
    """
    grouped = (
        dataset.withColumn(
            "current_group_clean",
            F.when(F.col("current_group").isin(*LABELS), F.col("current_group")).otherwise(
                "Unknown"
            ),
        )
        .groupBy("current_group_clean", "label")
        .count()
        .toPandas()
    )
    counts_df = (
        grouped.pivot(index="current_group_clean", columns="label", values="count")
        .reindex(index=CURRENT_GROUPS, columns=LABELS, fill_value=0)
        .fillna(0)
        .astype(int)
    )
    row_pct_df = counts_df.div(counts_df.sum(axis=1).replace(0, 1), axis=0) * 100
    return counts_df, row_pct_df


def error_counts(fitted_model, test):
    """Count real and predicted classes for the model selected in validation."""
    transformer, model = fitted_model
    predictions = predict_classification(model, transformer.transform(test))
    return predictions.groupBy("label_id", "prediction").count().collect()


def best_validation_result(results):
    """Select the highest mean validation macro F1 among the supplied models. Keep the first on a tie."""
    best = results[0]
    for result in results[1:]:
        if result["cv_mean"] > best["cv_mean"]:
            best = result
    return best
