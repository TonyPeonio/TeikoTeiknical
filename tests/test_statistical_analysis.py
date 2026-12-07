"""Tests for Part 3: responders vs. non-responders (melanoma, miraclib, PBMC).

The synthetic data below is built so we KNOW the right answer:
  - At day 0 both groups look the same.
  - Over treatment, responders' cd4_t_cell rises and monocyte falls
    (cd4 + monocyte always add to 50). Non-responders don't change.
  - b_cell, cd8_t_cell and nk_cell drift a little over time, but the same way
    in both groups, so they must NOT come out as significant.
Every subject has 3 samples (days 0, 7, 14), like the real data.
"""

from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import false_discovery_control

import statistical_analysis

N_PER_GROUP = 10


def planted_rows():
    rows = []
    for response in ("yes", "no"):
        for i in range(N_PER_GROUP):
            subject = f"sbj_{response}_{i}"
            for day in (0, 7, 14):
                step = day // 7  # 0, 1, 2
                # Same values for both groups, varying a little by subject and day.
                b, cd8, nk = 10 + (i + step) % 5, 20 + (i * 3) % 7, 20 + (i * 2 + step) % 3
                cd4 = 30 + i % 3
                if response == "yes":
                    cd4 += 5 * step  # the drug effect: +10 by day 14
                mono = 50 - cd4
                rows.append(
                    f"prj1,{subject},melanoma,60,F,miraclib,{response},"
                    f"{subject}_d{day},PBMC,{day},{b},{cd8},{cd4},{nk},{mono}"
                )
    return rows


def level_rows():
    """Responders have more cd4 (and less monocyte) at EVERY timepoint, including day 0.
    Nothing changes over time, so this is a difference in level, not a drug effect."""
    rows = []
    for response in ("yes", "no"):
        for i in range(N_PER_GROUP):
            subject = f"sbj_{response}_{i}"
            b, cd8, nk = 10 + i % 5, 20 + (i * 3) % 7, 20 + (i * 2) % 3
            cd4 = (40 if response == "yes" else 20) + i % 3
            for day in (0, 7, 14):
                rows.append(
                    f"prj1,{subject},melanoma,60,F,miraclib,{response},"
                    f"{subject}_d{day},PBMC,{day},{b},{cd8},{cd4},{nk},{50 - cd4}"
                )
    return rows


# Rows that must be filtered OUT of Part 3 (wrong condition / treatment / sample type).
EXCLUDED_ROWS = [
    "prj1,sbj_h,healthy,30,M,none,,s_h,PBMC,0,99,1,1,1,1",
    "prj1,sbj_c,carcinoma,30,M,miraclib,yes,s_c,PBMC,0,99,1,1,1,1",
    "prj1,sbj_p,melanoma,30,M,phauximab,yes,s_p,PBMC,0,99,1,1,1,1",
    "prj1,sbj_w,melanoma,30,M,miraclib,yes,s_w,WB,0,99,1,1,1,1",
]


# ---------- filtering ----------

def test_only_melanoma_miraclib_pbmc_samples_are_used(make_db):
    conn = make_db(planted_rows() + EXCLUDED_ROWS)

    data = statistical_analysis.get_analysis_data(conn)

    assert set(data["sample"]).isdisjoint({"s_h", "s_c", "s_p", "s_w"})
    assert data["sample"].nunique() == 2 * N_PER_GROUP * 3
    assert {"subject", "response", "population", "percentage"} <= set(data.columns)


# ---------- change from day 0 ----------

def long_rows(subject, response, values_by_day, population="b_cell"):
    """Rows shaped like get_analysis_data's output, for hand-built examples."""
    return [{"subject": subject, "response": response, "population": population,
             "time_from_treatment_start": day, "percentage": value}
            for day, value in values_by_day.items()]


def test_change_from_baseline_is_last_day_minus_day_0():
    data = pd.DataFrame(long_rows("a", "yes", {0: 10.0, 7: 12.0, 14: 15.0}))

    changes = statistical_analysis.change_from_baseline(data)

    assert len(changes) == 1
    assert changes["day_0"].iloc[0] == pytest.approx(10.0)
    assert changes["last_day"].iloc[0] == pytest.approx(15.0)
    assert changes["change"].iloc[0] == pytest.approx(5.0)


def test_change_from_baseline_skips_subjects_missing_a_timepoint():
    data = pd.DataFrame(
        long_rows("full", "yes", {0: 10.0, 7: 11.0, 14: 12.0})
        + long_rows("no_day_14", "yes", {0: 10.0, 7: 11.0})
        + long_rows("no_day_0", "no", {7: 11.0, 14: 12.0})
    )

    changes = statistical_analysis.change_from_baseline(data)

    assert list(changes["subject"]) == ["full"]


def test_change_from_baseline_one_row_per_subject_and_population(make_db):
    conn = make_db(planted_rows())
    data = statistical_analysis.get_analysis_data(conn)

    changes = statistical_analysis.change_from_baseline(data)

    assert len(changes) == 2 * N_PER_GROUP * 5
    assert not changes.duplicated(subset=["subject", "population"]).any()


def test_a_difference_that_was_there_before_treatment_is_not_flagged():
    """Responders start (and stay) higher, but change the same way as non-responders.
    That's not a drug effect, so the comparison must not call it significant."""
    rows = []
    for response, level in (("yes", 40.0), ("no", 20.0)):
        for i in range(N_PER_GROUP):
            drift = i % 4  # same spread of changes in both groups
            rows += long_rows(f"{response}{i}", response,
                              {0: level, 7: level + drift / 2, 14: level + drift})
    changes = statistical_analysis.change_from_baseline(pd.DataFrame(rows))

    results = statistical_analysis.compare_changes(changes)

    assert not results["significant"].any()


# ---------- direct comparison of relative frequencies ----------

def test_average_per_subject_is_the_mean():
    data = pd.DataFrame({
        "subject": ["a", "a", "a"],
        "response": ["yes", "yes", "yes"],
        "population": ["b_cell"] * 3,
        "percentage": [10.0, 20.0, 60.0],
    })

    per_subject = statistical_analysis.average_per_subject(data)

    assert len(per_subject) == 1
    assert per_subject["percentage"].iloc[0] == pytest.approx(30.0)


def test_compare_frequencies_finds_a_difference_in_levels(make_db):
    """The literal Part 3 question: do the relative frequencies differ between the groups?"""
    conn = make_db(level_rows() + EXCLUDED_ROWS)

    results = statistical_analysis.compare_frequencies(conn)

    assert set(results.loc[results["significant"], "population"]) == {"cd4_t_cell", "monocyte"}
    assert (results["n_responders"] == N_PER_GROUP).all()  # subjects, not samples
    for col in ["responder_median", "non_responder_median", "p_value", "p_adjusted"]:
        assert col in results.columns


def test_save_comparison_writes_both_tables(make_db):
    conn = make_db(planted_rows())

    statistical_analysis.save_comparison(conn)

    for table in ("responder_comparison", "frequency_comparison"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 5


# ---------- multiple-testing correction ----------

def test_benjamini_hochberg_hand_example():
    # Sorted: 0.005, 0.01, 0.03, 0.04  ->  p * m / rank  ->  0.02, 0.02, 0.04, 0.04
    adjusted = statistical_analysis.benjamini_hochberg([0.01, 0.04, 0.03, 0.005])
    assert adjusted == pytest.approx([0.02, 0.04, 0.04, 0.02])


def test_benjamini_hochberg_matches_scipy():
    p_values = [0.001, 0.2, 0.012, 0.04, 0.5, 0.03]
    expected = list(false_discovery_control(p_values, method="bh"))
    assert statistical_analysis.benjamini_hochberg(p_values) == pytest.approx(expected)


def test_benjamini_hochberg_never_above_one():
    assert max(statistical_analysis.benjamini_hochberg([0.9, 0.95, 0.99])) <= 1.0


# ---------- the full comparison ----------

def test_compare_responders_finds_the_planted_drug_effect(make_db):
    conn = make_db(planted_rows() + EXCLUDED_ROWS)

    results = statistical_analysis.compare_responders(conn)
    significant = set(results.loc[results["significant"], "population"])

    assert significant == {"cd4_t_cell", "monocyte"}


def test_compare_responders_counts_subjects_not_samples(make_db):
    """n must be the number of people (10), not samples (30)."""
    conn = make_db(planted_rows())

    results = statistical_analysis.compare_responders(conn)

    assert (results["n_responders"] == N_PER_GROUP).all()
    assert (results["n_non_responders"] == N_PER_GROUP).all()


def test_compare_responders_output_columns(make_db):
    conn = make_db(planted_rows())

    results = statistical_analysis.compare_responders(conn)

    for col in ["population", "n_responders", "n_non_responders",
                "responder_median_change", "non_responder_median_change",
                "p_value", "p_adjusted", "significant"]:
        assert col in results.columns
    assert len(results) == 5
    # significant must agree with the adjusted p-value, not the raw one.
    assert (results["significant"] == (results["p_adjusted"] < 0.05)).all()


def test_compare_responders_reports_the_median_change(make_db):
    conn = make_db(planted_rows())

    results = statistical_analysis.compare_responders(conn).set_index("population")

    # Responders' cd4 rises by roughly 10 points, non-responders' barely moves.
    assert results.loc["cd4_t_cell", "responder_median_change"] > 5
    assert abs(results.loc["cd4_t_cell", "non_responder_median_change"]) < 1


def test_both_boxplots_are_saved(make_db, tmp_path):
    """One boxplot of the relative frequencies (what the spec asks for) and one of
    the change from day 0 (what the test is actually run on)."""
    conn = make_db(planted_rows())
    folder = tmp_path / "plots"

    paths = statistical_analysis.save_boxplots(conn, folder)

    assert set(paths) == {"frequency", "change"}
    assert len(set(paths.values())) == 2
    for path in paths.values():
        assert Path(path).exists()
        assert Path(path).parent == folder
