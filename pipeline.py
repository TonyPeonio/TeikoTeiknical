"""Builds every table the dashboard needs, in one call.

`make pipeline` runs each part's script one by one and prints a short summary
of each. This file does the same database work without printing, so the
dashboard can build the database itself when it's started somewhere
`make pipeline` was never run, like Streamlit Community Cloud.
"""

import os

from cell_frequencies import save_frequency_table
from load_data import CSV_PATH, DB_PATH, connect, load_csv
from prediction import SUMMARY_COLUMNS, save_prediction_results
from statistical_analysis import save_comparison

# Every table the dashboard reads, and the columns it needs from each one.
# If an older version of the pipeline made the database, a table can be
# missing or have old columns, so ensure_database checks both.
REQUIRED_COLUMNS = {
    "projects": {"project"},
    "subjects": {"subject", "project", "condition", "sex", "treatment", "response"},
    "samples": {"sample", "subject", "sample_type", "time_from_treatment_start"},
    "cell_counts": {"sample", "population", "count"},
    "cell_frequencies": {"sample", "total_count", "population", "count", "percentage"},
    "responder_comparison": {"population", "n_responders", "n_non_responders",
                             "responder_median_change", "non_responder_median_change",
                             "p_value", "p_adjusted", "significant"},
    "frequency_comparison": {"population", "n_responders", "n_non_responders",
                             "responder_median", "non_responder_median",
                             "p_value", "p_adjusted", "significant"},
    "baseline_prediction": set(SUMMARY_COLUMNS),
    "baseline_coefficients": {"population", "coefficient"},
}


def run_pipeline(csv_path=CSV_PATH, db_path=DB_PATH):
    """Part 1 (load) -> Part 2 (frequencies) -> Part 3 (comparison + prediction model)."""
    load_csv(csv_path, db_path)
    connection = connect(db_path)
    try:
        save_frequency_table(connection)
        save_comparison(connection)
        save_prediction_results(connection)
    finally:
        connection.close()


def existing_columns(db_path):
    """{table name: set of its column names} for the database, or {} if there's no database."""
    if not os.path.exists(db_path):
        return {}
    connection = connect(db_path)
    try:
        tables = [row[0] for row in
                  connection.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        # PRAGMA table_info gives one row per column, and the column name is at index 1.
        return {table: {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                for table in tables}
    finally:
        connection.close()


def is_up_to_date(db_path):
    """True if every table the dashboard reads is there with all the columns it needs."""
    columns = existing_columns(db_path)
    return all(needed <= columns.get(table, set())
               for table, needed in REQUIRED_COLUMNS.items())


def ensure_database(csv_path=CSV_PATH, db_path=DB_PATH):
    """Builds the database if it's missing or out of date. Returns True if it was built."""
    if is_up_to_date(db_path):
        return False
    run_pipeline(csv_path, db_path)
    return True


if __name__ == "__main__":
    run_pipeline()
