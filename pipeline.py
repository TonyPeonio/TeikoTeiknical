"""Build every table the dashboard needs, in one call.

`make pipeline` runs the four scripts one by one (and prints their results).
This module does the same database work without printing, so the dashboard
can build the database itself when it is started somewhere `make pipeline`
was never run, such as Streamlit Community Cloud.
"""

import os
import sqlite3

from cell_frequencies import save_frequency_table
from load_data import CSV_PATH, DB_PATH, load_csv
from prediction import save_prediction_results
from statistical_analysis import save_comparison


def run_pipeline(csv_path=CSV_PATH, db_path=DB_PATH):
    """Part 1 (load) -> Part 2 (frequencies) -> Part 3 (comparison + baseline model), saved to db_path."""
    load_csv(csv_path, db_path)
    connection = sqlite3.connect(db_path)
    try:
        save_frequency_table(connection)
        save_comparison(connection)
        save_prediction_results(connection)
    finally:
        connection.close()


# Every table the dashboard reads.
REQUIRED_TABLES = {"cell_counts", "cell_frequencies", "responder_comparison",
                   "baseline_prediction", "baseline_coefficients"}


def existing_tables(db_path):
    """Names of the tables in the database, or an empty set if there's no database."""
    if not os.path.exists(db_path):
        return set()
    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        return {row[0] for row in rows}
    finally:
        connection.close()


def ensure_database(csv_path=CSV_PATH, db_path=DB_PATH):
    """Builds the database if it's missing or out of date. Returns True if it was built.

    Out of date means it was made by an older version of the pipeline and is
    missing one of the tables the dashboard needs.
    """
    if REQUIRED_TABLES <= existing_tables(db_path):
        return False
    run_pipeline(csv_path, db_path)
    return True


if __name__ == "__main__":
    run_pipeline()
