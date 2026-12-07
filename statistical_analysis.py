"""Part 3: Do responders and non-responders differ? (melanoma, miraclib, PBMC)

Run with:  python statistical_analysis.py   (after python load_data.py)

How I compare them:
  1. Keep only melanoma patients treated with miraclib, and only PBMC samples.
  2. For each patient and population, take the change in percentage from
     day 0 to day 14. Day 0 is before treatment, so the drug can't have done
     anything yet. Looking at the change is what actually measures the drug's
     effect, and each patient is their own control, so differences people
     already had before treatment cancel out.
     It also leaves one value per patient. Samples from the same person
     aren't independent, so counting them separately would make the p-values
     look smaller than they should be (pseudoreplication).
  3. For each population, compare the changes in responders vs.
     non-responders with a two-sided Mann-Whitney U test. It works on ranks
     instead of means, so it doesn't assume the changes are normally distributed.
  4. Five populations means five tests, so I correct the p-values with
     Benjamini-Hochberg (controls the false discovery rate). A population
     only counts as significant if its ADJUSTED p-value is below 0.05.

I also run the comparison the assignment literally asks for: the relative
frequencies themselves, using each patient's average over days 0, 7 and 14
(one value per patient). That one includes day 0, before the drug could do
anything, so it dilutes the difference, but it answers the question as written.

Outputs:
  - the `responder_comparison` table (change from day 0) and the
    `frequency_comparison` table (relative frequencies) in the database
  - outputs/responders_boxplot.png: relative frequency of every sample
  - outputs/responders_change_boxplot.png: each patient's change from day 0
"""

import os

import matplotlib
matplotlib.use("Agg")  # only draw to files, no window (needed on servers like Codespaces)
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import mannwhitneyu

from cell_frequencies import get_frequency_table
from load_data import connect

OUTPUT_FOLDER = "outputs"
BOXPLOT_FILES = {"frequency": "responders_boxplot.png",
                 "change": "responders_change_boxplot.png"}
ALPHA = 0.05
TIME_COLUMN = "time_from_treatment_start"

# (response value, legend label, color). Red and charcoal to match the dashboard.
GROUPS = [("yes", "Responders", "#FF3534"), ("no", "Non-responders", "#3A3D4A")]


def get_analysis_data(connection):
    """The Part 2 frequency table plus subject info, filtered to melanoma / miraclib / PBMC."""
    frequencies = get_frequency_table(connection)
    metadata = pd.read_sql_query(
        """
        SELECT samples.sample, samples.subject, samples.sample_type,
               samples.time_from_treatment_start,
               subjects.condition, subjects.treatment, subjects.response
        FROM samples
        JOIN subjects ON samples.subject = subjects.subject
        """,
        connection,
    )
    data = pd.merge(frequencies, metadata, on="sample")

    # Each comparison gives a True/False column, and & keeps rows where all three are True.
    keep = (
        (data["condition"] == "melanoma") &
        (data["treatment"] == "miraclib") &
        (data["sample_type"] == "PBMC")
    )
    return data[keep].reset_index(drop=True)


def change_from_baseline(data):
    """One row per (subject, population): the percentage at day 0, at the last day, and the change.

    The last day is the latest timepoint in the data (day 14 here). Anyone
    missing either timepoint is left out, since there's no change to measure.
    """
    keys = ["subject", "response", "population"]
    last_day = data[TIME_COLUMN].max()

    # .mean() only matters if someone ever has two samples on the same day.
    start = data[data[TIME_COLUMN] == 0].groupby(keys, as_index=False)["percentage"].mean()
    start = start.rename(columns={"percentage": "day_0"})
    end = data[data[TIME_COLUMN] == last_day].groupby(keys, as_index=False)["percentage"].mean()
    end = end.rename(columns={"percentage": "last_day"})

    # merge only keeps subjects that are in both tables, i.e. have both timepoints.
    changes = pd.merge(start, end, on=keys)
    changes["change"] = changes["last_day"] - changes["day_0"]
    return changes


def average_per_subject(data):
    """One mean percentage per (subject, population).

    response never changes for a subject, so grouping by it too just keeps the column.
    """
    return data.groupby(["subject", "response", "population"], as_index=False)["percentage"].mean()


def benjamini_hochberg(p_values):
    """Benjamini-Hochberg adjusted p-values, returned in the same order they came in.

      1. Rank the p-values from smallest (rank 1) to largest (rank m).
      2. adjusted = p * m / rank
      3. Walk from the largest rank down, keeping a running minimum, so a
         smaller p-value never ends up with a bigger adjusted value. Starting
         the running minimum at 1 also caps everything at 1.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])  # positions, smallest p first

    adjusted = [0.0] * m
    running_min = 1.0
    for rank in range(m, 0, -1):  # m, m-1, ..., 1
        i = order[rank - 1]
        running_min = min(running_min, p_values[i] * m / rank)
        adjusted[i] = running_min
    return adjusted


def compare_groups(table, value_column, alpha=ALPHA):
    """Mann-Whitney U, responders vs. non-responders, for each population, then Benjamini-Hochberg.

    `table` has one row per (subject, population). Returns one row per population:
    group sizes (in subjects), each group's median, the raw and adjusted p-values,
    and whether it's significant.
    """
    rows = []
    for population in table["population"].unique():
        group = table[table["population"] == population]
        responders = group[group["response"] == "yes"][value_column]
        non_responders = group[group["response"] == "no"][value_column]
        p_value = mannwhitneyu(responders, non_responders, alternative="two-sided").pvalue

        rows.append({
            "population": population,
            "n_responders": len(responders),
            "n_non_responders": len(non_responders),
            "responder_median": responders.median(),
            "non_responder_median": non_responders.median(),
            "p_value": p_value,
        })

    results = pd.DataFrame(rows)
    results["p_adjusted"] = benjamini_hochberg(list(results["p_value"]))
    results["significant"] = results["p_adjusted"] < alpha
    return results


def compare_changes(changes, alpha=ALPHA):
    """Compare the day 0 -> last day change (percentage points) in responders vs. non-responders."""
    results = compare_groups(changes, "change", alpha)
    return results.rename(columns={"responder_median": "responder_median_change",
                                   "non_responder_median": "non_responder_median_change"})


def compare_responders(connection, alpha=ALPHA):
    """The main Part 3 comparison (change from day 0), straight from the database."""
    changes = change_from_baseline(get_analysis_data(connection))
    return compare_changes(changes, alpha)


def compare_frequencies(connection, alpha=ALPHA):
    """The comparison as the assignment words it: each patient's average relative frequency."""
    per_subject = average_per_subject(get_analysis_data(connection))
    return compare_groups(per_subject, "percentage", alpha)


def save_comparison(connection):
    """Runs both comparisons and saves them for the dashboard. Returns the main (change) one."""
    results = compare_responders(connection)
    # "replace" so running it again doesn't duplicate rows.
    results.to_sql("responder_comparison", connection, if_exists="replace", index=False)
    compare_frequencies(connection).to_sql("frequency_comparison", connection,
                                           if_exists="replace", index=False)
    connection.commit()
    return results


def build_boxplot_figure(data, population_order, title=None, value_column="change",
                         ylabel="Change from day 0 (percentage points)"):
    """One small boxplot per population, responders next to non-responders.

    `data` needs population and response columns plus `value_column`. By default
    that's each subject's change from day 0, but it also works on the per-sample
    rows with value_column="percentage".

    Every panel gets its own y-axis because the populations sit at really
    different levels (B cells ~10%, CD4 T cells ~30%), and a shared axis would
    squash the differences I care about.
    """
    n = len(population_order)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 4.6), sharey=False)
    if n == 1:
        axes = [axes]  # with one panel, plt.subplots gives back a single Axes instead of a list

    for ax, population in zip(axes, population_order):
        values = []
        for response, _, _ in GROUPS:
            mask = (data["population"] == population) & (data["response"] == response)
            values.append(data[mask][value_column])

        # patch_artist=True draws filled boxes so I can color them.
        boxes = ax.boxplot(values, patch_artist=True, widths=0.6,
                           medianprops={"color": "white", "linewidth": 2},
                           flierprops={"marker": "o", "markersize": 3,
                                       "markerfacecolor": "#9A9A9A", "markeredgecolor": "none"},
                           whiskerprops={"color": "#6B6B6B"}, capprops={"color": "#6B6B6B"})
        for box, (_, _, color) in zip(boxes["boxes"], GROUPS):
            box.set_facecolor(color)
            box.set_edgecolor(color)

        if value_column == "change":
            ax.axhline(0, color="#B0B0B0", linewidth=1, linestyle="--")  # 0 = no change
        ax.set_title(population, fontsize=11, fontweight="bold", color="#111111")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Resp.", "Non-resp."], fontsize=9, color="#6B6B6B")

        # Light horizontal grid and no top/right border, so it's easier to read.
        ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#D0D0D0")
        ax.tick_params(colors="#6B6B6B", labelsize=9)

    axes[0].set_ylabel(ylabel, color="#6B6B6B")
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold", color="#111111")
    fig.tight_layout()
    return fig


def save_boxplots(connection, folder=OUTPUT_FOLDER):
    """Saves both boxplots and returns their paths: {"frequency": ..., "change": ...}.

    - frequency: every sample's relative frequency, which is the plot the spec asks for.
    - change: each patient's change from day 0, which is what the test is run on.
    """
    data = get_analysis_data(connection)
    population_order = list(data["population"].unique())
    os.makedirs(folder, exist_ok=True)

    figures = {
        "frequency": build_boxplot_figure(
            data, population_order, value_column="percentage",
            ylabel="Relative frequency (%)",
            title="Relative frequency per sample: responders vs. non-responders "
                  "(melanoma, miraclib, PBMC)"),
        "change": build_boxplot_figure(
            change_from_baseline(data), population_order,
            title="Change from day 0 to day 14 per subject: responders vs. "
                  "non-responders (melanoma, miraclib, PBMC)"),
    }

    paths = {}
    for name, fig in figures.items():
        paths[name] = os.path.join(folder, BOXPLOT_FILES[name])
        fig.savefig(paths[name])
        plt.close(fig)  # free the memory, since matplotlib keeps every open figure around
    return paths


if __name__ == "__main__":
    connection = connect()
    try:
        results = save_comparison(connection)
        frequency_results = compare_frequencies(connection)
        paths = save_boxplots(connection)
    finally:
        connection.close()

    for label, table in [("change from day 0", results),
                         ("relative frequencies", frequency_results)]:
        best = table.sort_values("p_value").iloc[0]
        print(f"Part 3 ({label}): {int(table['significant'].sum())} of {len(table)} "
              f"populations significant after Benjamini-Hochberg (strongest: "
              f"{best['population']}, adjusted p = {best['p_adjusted']:.3f})")
    print(f"Part 3: boxplots saved to {' and '.join(paths.values())}")
