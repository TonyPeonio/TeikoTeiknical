"""Tests for pipeline.ensure_database: build the database only when it's missing.

The dashboard calls this on start-up so it also works where nobody ran
`make pipeline` first (e.g. a Streamlit Community Cloud deployment).
"""

import sqlite3
from contextlib import closing

import pytest

import pipeline
import prediction
from conftest import HEADER


@pytest.fixture(autouse=True)
def fast_prediction(monkeypatch):
    """The real run shuffles the labels 200 times, which makes every test here slow.
    These tests only check which tables get built, so 10 shuffles is plenty."""
    def save_quickly(connection):
        return prediction.save_prediction_results(connection, n_permutations=10)
    monkeypatch.setattr(pipeline, "save_prediction_results", save_quickly)

ROWS = [
    f"prj1,sbj{i},melanoma,50,{'M' if i % 2 else 'F'},miraclib,{'yes' if i < 4 else 'no'},"
    f"s{i}_{day},PBMC,{day},{10 + i},{20 + day},30,40,50"
    for i in range(8) for day in (0, 7, 14)
]


def write_csv(tmp_path):
    path = tmp_path / "cells.csv"
    path.write_text(HEADER + "\n" + "\n".join(ROWS) + "\n")
    return path


def table_names(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_builds_every_table_the_dashboard_reads(tmp_path):
    db = tmp_path / "test.db"

    built = pipeline.ensure_database(write_csv(tmp_path), db)

    assert built is True
    assert {"cell_counts", "cell_frequencies", "responder_comparison", "frequency_comparison",
            "baseline_prediction", "baseline_coefficients"} <= table_names(db)


def test_does_not_rebuild_an_existing_database(tmp_path):
    csv = write_csv(tmp_path)
    db = tmp_path / "test.db"
    pipeline.ensure_database(csv, db)
    modified = db.stat().st_mtime_ns

    built = pipeline.ensure_database(csv, db)

    assert built is False
    assert db.stat().st_mtime_ns == modified


def test_rebuilds_a_database_missing_newer_tables(tmp_path):
    """A database from an older version of the pipeline (e.g. on the deployed app)
    doesn't have the prediction tables yet, so it should be rebuilt."""
    csv = write_csv(tmp_path)
    db = tmp_path / "test.db"
    pipeline.ensure_database(csv, db)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DROP TABLE baseline_prediction")
        conn.commit()

    built = pipeline.ensure_database(csv, db)

    assert built is True
    assert "baseline_prediction" in table_names(db)


def column_names(db_path, table):
    with closing(sqlite3.connect(db_path)) as conn:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


def test_rebuilds_a_database_with_an_outdated_table(tmp_path):
    """The table is there, but it was made by an older version of Part 3 and is
    missing columns the dashboard reads now. That should also trigger a rebuild."""
    csv = write_csv(tmp_path)
    db = tmp_path / "test.db"
    pipeline.ensure_database(csv, db)
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("DROP TABLE responder_comparison")
        conn.execute("CREATE TABLE responder_comparison "
                     "(population TEXT, responder_median REAL, p_value REAL)")
        conn.commit()

    built = pipeline.ensure_database(csv, db)

    assert built is True
    assert "responder_median_change" in column_names(db, "responder_comparison")
