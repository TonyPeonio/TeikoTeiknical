"""Smoke test: the dashboard script runs top to bottom without raising an error.

Streamlit's AppTest runs the app in memory (no browser, no server).
It needs the real cell-count.db, so the test is skipped if the pipeline
hasn't been run yet.
"""

import os
import sqlite3
from contextlib import closing

import pytest
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.skipif(
    not os.path.exists("cell-count.db"), reason="run `make pipeline` first")


def test_dashboard_runs_without_errors():
    app = AppTest.from_file("dashboard.py", default_timeout=60).run()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Summary", "Frequencies", "Responders", "Baseline cohort"]
    # The Part 4 B-cell answer is on the page.
    assert any(m.value == "10206.15" for m in app.metric)


def summary_text():
    app = AppTest.from_file("dashboard.py", default_timeout=60).run()
    return " ".join(block.value for block in app.tabs[0].markdown)


def test_summary_tab_reports_the_actual_results():
    """The summary has to show the numbers that are in the database, not just mention them."""
    with closing(sqlite3.connect("cell-count.db")) as conn:
        auc = conn.execute("SELECT auc FROM baseline_prediction").fetchone()[0]
        strongest = conn.execute(
            "SELECT p_adjusted FROM responder_comparison ORDER BY p_value LIMIT 1").fetchone()[0]

    text = summary_text()

    assert "Results summary" in text and "for Bob" in text
    assert f"AUC = {auc:.2f}" in text
    assert f"adjusted p = {strongest:.3f}" in text
