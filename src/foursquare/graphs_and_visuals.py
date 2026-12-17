"""Charts for the Foursquare notebooks. Spark groups large tables before plotting.

Each plot uses small tables or selects a small subset in Spark. A figure is the
whole image and an axis is one panel. A pivot turns counts into a grid, like a
pivot table in a spreadsheet.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display

from .foursquare_urban import CLASS_LABELS

BLUE = "#245B83"
TEAL = "#087C7B"
ORANGE = "#B45E31"
HOURS = range(24)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
CATEGORY_GROUPS = list(CLASS_LABELS.values())


def configure_chart_style(font_size=10):
    """Applies the same style to every chart in the notebook."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"figure.dpi": 130, "axes.titleweight": "bold", "font.size": font_size})


def show_chart(figure, title):
    """Writes the shared title above the panels and shows the figure."""
    figure.suptitle(title, x=0.02, ha="left", weight="bold")
    plt.show()


def plot_panels(rows, columns, size, **layout_options):
    """Create one figure with a fixed grid of panels."""
    return plt.subplots(rows, columns, figsize=size, layout="constrained", **layout_options)


def count_matrix_for_city(counts, city, row, column, row_order, column_order):
    """Put the counts of one city in a grid. Give absent combinations a count of zero."""
    city_counts = counts[counts["city"] == city]
    matrix = city_counts.pivot(index=row, columns=column, values="count")
    return matrix.reindex(index=row_order, columns=column_order).fillna(0)


def row_percentages(counts):
    """Divides each row by its total. For example, 3 out of 12 becomes 25%."""
    return counts.div(counts.sum(axis="columns"), axis="index") * 100


def plot_global_checkin_coverage(daily_series, moving_average, monthly_coverage):
    """Check-ins per day and the share of days with data in each month."""
    month_labels = monthly_coverage.index.strftime("%Y-%m")
    figure, axes = plot_panels(2, 1, (11, 6), gridspec_kw={"height_ratios": [1.6, 0.85]})
    axes[0].plot(
        daily_series.index, daily_series, color="#9CB3C5", marker=".", markersize=3, linewidth=0.9, label="Check-ins per day"
    )
    axes[0].plot(
        moving_average.index,
        moving_average,
        color=BLUE,
        linewidth=2.2,
        label="7-day moving average",
    )
    axes[0].legend(title="")
    axes[0].set(
        title="Check-ins per day and 7-day moving average",
        xlabel="Date (UTC)",
        ylabel="Check-ins per day",
    )
    axes[1].bar(month_labels, monthly_coverage, color=TEAL)
    axes[1].set(
        title="Days in the month with at least one check-in anywhere",
        xlabel=f"Observed dates only (UTC) · first month from {daily_series.index[0]:%d %b} · last through {daily_series.index[-1]:%d %b}",
        ylabel="Days with data (%)",
        ylim=(0, 105),
    )
    axes[1].tick_params(axis="x", labelrotation=45)
    show_chart(figure, "Whole dataset: check-ins per day and days with data")


def plot_weekly_checkin_profiles_by_city(weekly_counts, city_names):
    """Weekday-hour shares, with one colour scale for all cities."""
    weekly_shares = {}
    city_totals = {}
    for city in city_names:
        matrix = count_matrix_for_city(
            weekly_counts, city, "weekday", "local_hour", range(1, 8), HOURS
        )
        city_totals[city] = int(matrix.to_numpy().sum())
        weekly_shares[city] = 100 * matrix / city_totals[city]
    upper_colour = max(matrix.to_numpy().max() for matrix in weekly_shares.values())
    figure, axes = plot_panels(1, 4, (17, 4))
    for axis, (city, label) in zip(axes, city_names.items()):
        sns.heatmap(
            weekly_shares[city],
            vmin=0,
            vmax=upper_colour,
            cmap="YlGnBu",
            xticklabels=3,
            yticklabels=WEEKDAYS,
            cbar=city == list(city_names)[-1],
            cbar_kws={"label": "Share of the city's check-ins (%)"},
            ax=axis,
        )
        axis.set(title=f"{label}: {city_totals[city]:,} check-ins", xlabel="Local hour", ylabel="")
        axis.tick_params(axis="y", labelrotation=0)
    show_chart(figure, "Check-ins by weekday and local hour (share of the city total)")


def plot_hourly_class_mix(class_counts, city_names):
    """Share of each of the eight classes in the check-ins of every local hour, one panel per city."""
    colours = sns.color_palette("tab10", n_colors=len(CATEGORY_GROUPS))
    figure, axes = plot_panels(1, 4, (17, 4.2), sharey=True)
    figure.get_layout_engine().set(w_pad=0.18)
    for axis, (city, label) in zip(axes, city_names.items()):
        matrix = count_matrix_for_city(
            class_counts, city, "local_hour", "category_class", HOURS, CATEGORY_GROUPS
        )
        shares = row_percentages(matrix)
        axis.stackplot(
            HOURS,
            [shares[group] for group in CATEGORY_GROUPS],
            labels=CATEGORY_GROUPS,
            colors=colours,
        )
        axis.set(
            title=label,
            xlabel="Local hour",
            xlim=(0, 23),
            ylim=(0, 100),
            xticks=[0, 4, 8, 12, 16, 20, 23],
        )
    axes[0].set_ylabel("Share of the hour's check-ins (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), title="Class")
    show_chart(figure, "Which kind of place people check in at, hour by hour")


def plot_busiest_zone_profiles(zone_shares_by_city, support_by_city, minimum_checkins):
    """Hourly profile of the busiest H3 zones of each city. Grey: fewer check-ins than the minimum."""
    maximum_share = max(shares.to_numpy().max() for shares in zone_shares_by_city.values())
    figure, axes = plot_panels(1, len(zone_shares_by_city), (17, 4.6))
    for axis, (city, shares) in zip(axes, zone_shares_by_city.items()):
        axis.set_facecolor("#E2E5E8")
        sns.heatmap(
            shares,
            mask=support_by_city[city] < minimum_checkins,
            cmap="YlGnBu",
            vmin=0,
            vmax=maximum_share,
            xticklabels=3,
            cbar=city == list(zone_shares_by_city)[-1],
            cbar_kws={"label": "Share of the zone's check-ins (%)"},
            ax=axis,
        )
        axis.set(title=city, xlabel="Local hour", ylabel="")
        axis.tick_params(axis="y", labelrotation=0)
    show_chart(
        figure,
        f"Hourly profile of the 10 busiest H3-7 zones (grey: fewer than {minimum_checkins} check-ins)",
    )


def plot_zone_daily_quantiles(daily_zone_summary, city_names):
    """Normal day (median) and busy day (P90) of check-ins in each of the busiest zones."""
    figure, axes = plot_panels(1, 4, (17, 4.4), sharex=True)
    for axis, (city, label) in zip(axes, city_names.items()):
        zones = daily_zone_summary[daily_zone_summary["city"] == city].set_index("zone_label")
        axis.hlines(zones.index, zones["median"], zones["p90"], color="#A6B4BF", linewidth=2)
        axis.scatter(zones["median"], zones.index, color=BLUE, s=30, label="Median", zorder=3)
        axis.scatter(zones["p90"], zones.index, color=ORANGE, s=30, label="P90", zorder=3)
        axis.set(title=label, xlabel="Check-ins per day")
        axis.invert_yaxis()
    axes[0].legend(title="")
    show_chart(figure, "Check-ins per day in the busiest H3-7 zones: normal day and busy day")


def category_matrix(city_lift, measure):
    """Use the same eight rows and columns for counts and colours."""
    matrix = city_lift.pivot(index="first_group", columns="next_group", values=measure)
    return matrix.reindex(index=CATEGORY_GROUPS, columns=CATEGORY_GROUPS)


def plot_category_transition_lift(lift_table, city_names, colour_limit, min_pairs):
    """log2 of the lift of each pair of classes (colour) and the number of pairs (text)."""
    figure, axes = plot_panels(2, 2, (13, 10.5))
    for axis, (city, label) in zip(axes.flat, city_names.items()):
        city_lift = lift_table[lift_table["city"] == city]

        sns.heatmap(
            category_matrix(city_lift, "log_lift"),
            annot=category_matrix(city_lift, "pairs").fillna(0).astype(int),
            fmt="d",
            cmap="vlag",
            vmin=-colour_limit,
            vmax=colour_limit,
            center=0,
            linewidths=0.5,
            cbar_kws={"label": r"$\log_2(\mathrm{lift})$"},
            ax=axis,
        )
        axis.set(title=label, xlabel="Next category", ylabel="Starting category")
        axis.tick_params(axis="x", labelrotation=35)
        axis.tick_params(axis="y", labelrotation=0)
    show_chart(
        figure, f"Next class within 3 hours · red exceeds chance · blank cells have fewer than {min_pairs} pairs"
    )


def plot_pair_checks(threshold_summary, class_support, max_pair_hours, city_names):
    """Plot the number of pairs by time limit and the class shares within each London split."""
    city_results = threshold_summary.toPandas().set_index("city")

    label_counts = class_support.toPandas().pivot(index="label", columns="period", values="pairs")

    label_counts = label_counts.reindex(columns=["train", "validation"], fill_value=0).fillna(0)

    label_counts = label_counts.sort_index().sort_values("train", ascending=False, kind="stable")
    labels = label_counts.index

    with plt.style.context("seaborn-v0_8-whitegrid"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
        for city, colour in zip(city_names, ["#245B83", "#087C7B", "#B45E31", "#6C6895"]):
            city_pair_counts = city_results.loc[city]
            axes[0].plot(
                [1, 3, 6],
                [city_pair_counts.pairs_1h, city_pair_counts.pairs_3h, city_pair_counts.pairs_6h],
                marker="o", markersize=11 if city == "Paris" else 5,
                markerfacecolor="none" if city == "Paris" else colour,
                linewidth=2,
                color=colour,
                label=f"{city_names[city]} ({int(city_pair_counts.pairs_1h):,})",
            )
        axes[0].axvline(max_pair_hours, color="#6C7680", linewidth=1, linestyle=":")
        axes[0].set(
            title="Pairs by maximum time gap", ylim=(0, None),
            xlabel="Maximum gap between check-ins (hours)",
            ylabel="Pairs in train + validation",
            xticks=[1, 3, 6],
        )
        axes[0].legend(title="Pairs at 1 hour", frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, -.02), ncol=2)
        for split, shift, colour in [("train", -0.17, "#245B83"), ("validation", 0.17, "#B45E31")]:
            counts = label_counts[split]
            shares = 100 * counts / counts.sum()
            axes[1].barh(
                [idx + shift for idx in range(len(labels))],
                shares,
                height=0.31,
                color=colour,
                label=split.capitalize(),
            )
        axes[1].set(
            title="London: classes of the next check-in",
            yticks=range(len(labels)),
            yticklabels=labels,
            xlabel="Share of pairs (%)",
        )
        axes[1].invert_yaxis()
        axes[1].legend(frameon=False)
        fig.suptitle(
            "Pairs for classification: time limit and class balance",
            x=0.01,
            ha="left",
            weight="bold",
        )
        plt.show()


def plot_calendar(daily):
    """Fill gaps in the daily index and leave them blank in both lines.
    Count missing dates separately from events with unreadable timestamps."""
    unreadable = daily.loc[daily["utc_day"].isna(), "count"].sum()
    daily = daily.dropna(subset=["utc_day"])
    daily["utc_day"] = pd.to_datetime(daily["utc_day"])

    # Full calendar, so a day with no check-ins becomes a gap.
    calendar_days = pd.date_range(daily["utc_day"].min(), daily["utc_day"].max())
    daily_series = daily.set_index("utc_day")["count"].reindex(calendar_days)
    print(
        f"{calendar_days[0].date()} to {calendar_days[-1].date()}: no data on {daily_series.isna().sum()} "
        f"of {len(calendar_days)} days, {unreadable:,} unreadable timestamps"
    )

    plot_global_checkin_coverage(
        daily_series,
        daily_series.rolling(7, min_periods=7).mean(),
        daily_series.notna().resample("MS").mean() * 100,
    )


def plot_top_zones(zone_table, hourly_zone_counts, city_names, minimum_checkins):
    """Each row sums to 100 percent before cells with little data are hidden."""
    support_by_city, shares_by_city = {}, {}
    for city in city_names:
        city_zones = zone_table[zone_table["city"] == city]
        support = count_matrix_for_city(
            hourly_zone_counts, city, "h3_cell", "local_hour", city_zones["h3_cell"], range(24)
        )
        support.index = city_zones["zone_label"]
        support_by_city[city], shares_by_city[city] = support, row_percentages(support)
    plot_busiest_zone_profiles(shares_by_city, support_by_city, minimum_checkins)


def plot_elbow(sse_table, candidates):
    """Draw training error at each candidate number of groups."""
    _, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(sse_table["k"], sse_table["SSE"], marker="o")
    ax.set(
        title="London: K-Means elbow curve, SSE by number of clusters",
        xlabel="Number of clusters k",
        ylabel="SSE (zones used for the fit)",
        xticks=candidates,
        ylim=(0, None),
    )
    plt.show()


def plot_cluster_map(assignments, profile_summary, hour_shares, k, city):
    """Use matching colours for the H3 boundaries and the mean profiles.
    H3 returns latitude first. The horizontal map axis needs longitude first."""
    import h3
    from matplotlib.patches import Polygon

    shares = [*hour_shares, "share_weekend"]
    # Only the cells on the map and the cluster means go to pandas.
    map_rows = assignments.select("h3_7", "prediction").toPandas()
    colors = sns.color_palette("colorblind", n_colors=k)
    _, (map_ax, chart_ax) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for row in map_rows.itertuples(index=False):
        boundary = [(lon, lat) for lat, lon in h3.cell_to_boundary(row.h3_7)]
        map_ax.add_patch(Polygon(boundary, fc=colors[row.prediction], ec="white", lw=0.5))
    map_ax.autoscale()
    map_ax.set_aspect(1.5)
    map_ax.set(
        title=f"{city}: H3-7 zones by K-Means cluster", xlabel="Longitude", ylabel="Latitude"
    )

    for cluster_id, row in profile_summary.iterrows():
        chart_ax.plot(
            range(4),
            row[hour_shares] * 100,
            marker="o",
            color=colors[cluster_id],
            label=f"Cluster {cluster_id}",
        )
        chart_ax.scatter(4, row["share_weekend"] * 100, marker="D", color=colors[cluster_id])
    chart_ax.axvline(3.5, color="#aaaaaa", linestyle=":")
    chart_ax.set_xticks(range(5), ["00–05", "06–11", "12–17", "18–23", "Weekend"])
    chart_ax.set(
        title="Mean local time profile and separate weekend share",
        ylabel="Share of the zone's check-ins (%)",
        ylim=(0, max(52, profile_summary[shares].max().max() * 110)),
    )
    chart_ax.legend(ncol=2, loc="lower right", fontsize=8)
    plt.show()


def plot_forecast(predicted, test_references, example_zone, model_name, baseline_columns, city):
    """Join the actual counts and forecasts for one zone. Leave gaps on days without data."""
    from pyspark.sql import functions as F

    # Rebuild the daily index between the first and last scored dates to show gaps.
    zone_prediction = predicted.filter(F.col("h3_6") == example_zone).select(
        "utc_day", "checkins", "prediction"
    )
    zone_references = test_references.filter(F.col("h3_6") == example_zone).select(
        "utc_day",
        "daily_prediction",
        "weekly_prediction",
    )
    series = zone_prediction.join(zone_references, "utc_day").orderBy("utc_day").toPandas()
    series["utc_day"] = pd.to_datetime(series["utc_day"])
    series = series.set_index("utc_day").asfreq("D")
    plot_labels = {column: name for name, column in baseline_columns.items()}
    figure, axes = plot_panels(3, 1, (11, 7), sharex=True, sharey=True)
    for axis, column in zip(axes, ["prediction", "daily_prediction", "weekly_prediction"]):
        axis.plot(series.index, series.checkins, color=BLUE, label="Observed")
        axis.plot(series.index, series[column], color=ORANGE, linestyle="--",
                  label=plot_labels.get(column, model_name))
        axis.set_ylabel("Check-ins")
        axis.legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Test day (UTC)")
    show_chart(figure, f"{city} · busiest development zone {example_zone} · daily forecasts")


def show_transitions(test_counts_df, test_row_pct_df, labels):
    """Show the next class by starting class. Only non-empty rows sum to 100% before rounding.
    The summary lists the most common next class for each of the eight known starts."""
    test_with_totals = test_counts_df.copy()
    test_with_totals["Origin_total"] = test_with_totals.sum(axis=1)
    print(f"London test ({int(test_counts_df.values.sum()):,} pairs), counts:")
    display(test_with_totals)
    print("London test, % of each starting category (non-empty rows sum to 100 before rounding):")
    display(test_row_pct_df.round(1))

    total_test_pairs = int(test_counts_df.values.sum())
    same_class = sum(int(test_counts_df.loc[label, label]) for label in labels)
    print(
        f"Same class again: {same_class:,} of {total_test_pairs:,} pairs ({100 * same_class / total_test_pairs:.1f}%)."
    )
    print("Most common next class from each start (% of the row):")
    display(
        test_row_pct_df.loc[labels]
        .agg(["idxmax", "max"], axis=1)
        .rename(columns={"idxmax": "next", "max": "%"})
    )

    # Counts on the left, row percentages on the right.
    _, (ax_cnt, ax_pct) = plt.subplots(1, 2, figsize=(17, 6), layout="constrained")
    sns.heatmap(test_counts_df, annot=True, fmt="d", cmap="Blues", ax=ax_cnt)
    for axis in (ax_cnt, ax_pct):
        axis.tick_params(axis="y", labelrotation=0)
    ax_cnt.set(
        title=f"London test: pairs by category (n = {total_test_pairs:,})",
        ylabel="Category of the first check-in",
        xlabel="Category of the next check-in",
    )
    sns.heatmap(test_row_pct_df, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax_pct)
    ax_pct.set(
        title="London test: % of each starting category (non-empty rows sum to 100 before rounding)",
        ylabel="Category of the first check-in",
        xlabel="Category of the next check-in",
    )
    plt.show()


def show_confusion(counts, labels, chosen_family, city):
    """Use the same class order for both axes. Off-diagonal cells count wrong predictions."""
    confusion = pd.DataFrame(0, index=labels, columns=labels)
    for row in counts:
        confusion.loc[labels[int(row.label_id)], labels[int(row.prediction)]] = row["count"]

    _, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.tick_params(axis="y", labelrotation=0)
    ax.set(
        title=f"{city}: confusion matrix of {chosen_family} on the test pairs",
        ylabel="Real category",
        xlabel="Predicted category",
    )
    plt.show()

    errors = [row for row in counts if row.label_id != row.prediction]
    if errors:
        largest_error = max(errors, key=lambda row: row["count"])
        print(
            f"Most common error: {labels[int(largest_error.label_id)]} -> "
            f"{labels[int(largest_error.prediction)]} ({largest_error['count']} pairs)."
        )
