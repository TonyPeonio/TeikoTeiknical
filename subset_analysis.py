"""Part 4: Baseline subset analysis of melanoma patients treated with miraclib.

Run with:  python subset_analysis.py   (after python load_data.py)

1. Baseline cohort: melanoma, miraclib, PBMC samples at time_from_treatment_start = 0.
2. Within that cohort:
     a. number of SAMPLES per project
     b. number of SUBJECTS who are responders / non-responders
     c. number of SUBJECTS who are male / female
   Subjects are counted with nunique() so a person with more than one
   baseline sample is still counted once.
3. Average B-cell count for melanoma males who responded, at time 0,
   across all sample types and treatments (two decimals).
"""

import pandas as pd

from load_data import connect


def get_baseline_cohort(connection):
    """All melanoma / miraclib / PBMC samples taken at baseline (time 0)."""
    query = """
        SELECT samples.sample, samples.subject, subjects.project,
               subjects.response, subjects.sex
        FROM samples
        JOIN subjects ON samples.subject = subjects.subject
        WHERE subjects.condition = 'melanoma'
          AND subjects.treatment = 'miraclib'
          AND samples.sample_type = 'PBMC'
          AND samples.time_from_treatment_start = 0
        ORDER BY samples.sample
    """
    return pd.read_sql_query(query, connection)


def samples_per_project(cohort):
    """Number of samples in each project (projects come from the data, not a hard-coded list)."""
    # groupby("project") splits the rows into one group per project;
    # .count() then counts the samples in each group.
    counts = cohort.groupby("project", as_index=False)["sample"].count()
    return counts.rename(columns={"sample": "n_samples"})


def subjects_by(cohort, column):
    """Number of distinct subjects for each value of `column` (e.g. 'response' or 'sex')."""
    # nunique() counts DISTINCT subject ids, so a subject with two baseline
    # samples is still one person. (count() would count them twice.)
    counts = cohort.groupby(column, as_index=False)["subject"].nunique()
    return counts.rename(columns={"subject": "n_subjects"})


def avg_b_cell_male_responders_t0(connection, miraclib_pbmc_only=False):
    """Average B-cell count: melanoma, male, responder, time 0.

    The question doesn't say which treatment or sample type, so by default I
    include all of them. miraclib_pbmc_only=True limits it to miraclib PBMC
    samples, like the rest of Part 4, in case that's the intended reading.
    Returns the value rounded to 2 decimals, or None if no samples match.
    """
    query = """
        SELECT AVG(cell_counts.count)
        FROM cell_counts
        JOIN samples  ON cell_counts.sample = samples.sample
        JOIN subjects ON samples.subject = subjects.subject
        WHERE cell_counts.population = 'b_cell'
          AND subjects.condition = 'melanoma'
          AND subjects.sex = 'M'
          AND subjects.response = 'yes'
          AND samples.time_from_treatment_start = 0
    """
    if miraclib_pbmc_only:
        query += " AND subjects.treatment = 'miraclib' AND samples.sample_type = 'PBMC'"
    average = connection.execute(query).fetchone()[0]  # AVG of zero rows is NULL -> None
    if average is None:
        return None
    return round(average, 2)


def as_text(table, label_column, count_column):
    """Turns a count table into short text like 'prj1 384, prj3 272'."""
    return ", ".join(f"{row[label_column]} {row[count_column]}" for _, row in table.iterrows())


if __name__ == "__main__":
    connection = connect()
    try:
        cohort = get_baseline_cohort(connection)
        avg_b_cells = avg_b_cell_male_responders_t0(connection)
        avg_b_cells_cohort = avg_b_cell_male_responders_t0(connection, miraclib_pbmc_only=True)
    finally:
        connection.close()

    print(f"Part 4: {len(cohort)} baseline samples | projects: "
          f"{as_text(samples_per_project(cohort), 'project', 'n_samples')} | response: "
          f"{as_text(subjects_by(cohort, 'response'), 'response', 'n_subjects')} | sex: "
          f"{as_text(subjects_by(cohort, 'sex'), 'sex', 'n_subjects')}")
    average = f"{avg_b_cells:.2f}" if avg_b_cells is not None else "n/a"
    cohort_average = f"{avg_b_cells_cohort:.2f}" if avg_b_cells_cohort is not None else "n/a"
    print(f"Part 4: average B cells (melanoma males, responders, time 0) = {average} "
          f"(miraclib PBMC only: {cohort_average})")
