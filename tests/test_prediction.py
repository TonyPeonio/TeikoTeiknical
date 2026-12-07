"""Tests for the baseline prediction model: can day-0 cell frequencies predict response?

The synthetic cohorts below are built so the right answer is known:
  - "signal" cohort: responders have clearly more CD4 T cells at baseline, so a
    model should separate the groups almost perfectly (AUC near 1).
  - "noise" cohort: both groups are drawn from the same distribution, so no
    model can do better than chance (AUC near 0.5).
Each subject also has day-7 and day-14 samples with extreme values. A model that
only uses baseline data must not be affected by them.
"""

import numpy as np
import pandas as pd
import pytest

import prediction

N_PER_GROUP = 40
# Fewer shuffles than the real run (200) keeps the tests fast. 50 still gives
# p-value steps of about 0.02, fine enough to check "< 0.05" and "> 0.05".
FAST = {"n_permutations": 50}
POPULATIONS = ["b_cell", "cd8_t_cell", "cd4_t_cell", "nk_cell", "monocyte"]


def cohort_rows(signal, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for response in ("yes", "no"):
        for i in range(N_PER_GROUP):
            subject = f"sbj_{response}_{i}"
            counts = rng.integers(800, 1200, size=5)
            if signal and response == "yes":
                counts[2] += 3000  # cd4_t_cell is index 2
            for day in (0, 7, 14):
                day_counts = counts if day == 0 else [1, 1, 99999, 1, 1]  # decoys
                rows.append(
                    f"prj1,{subject},melanoma,60,F,miraclib,{response},"
                    f"{subject}_d{day},PBMC,{day}," + ",".join(str(c) for c in day_counts)
                )
    return rows


# Rows that must never reach the model (wrong condition / drug / sample type).
EXCLUDED_ROWS = [
    "prj1,sbj_h,healthy,30,M,none,,s_h,PBMC,0,1,1,1,1,1",
    "prj1,sbj_c,carcinoma,30,M,miraclib,yes,s_c,PBMC,0,1,1,1,1,1",
    "prj1,sbj_p,melanoma,30,M,phauximab,yes,s_p,PBMC,0,1,1,1,1,1",
    "prj1,sbj_w,melanoma,30,M,miraclib,yes,s_w,WB,0,1,1,1,1,1",
]


# ---------- features ----------

def test_average_per_subject_is_the_mean():
    data = pd.DataFrame({
        "subject": ["a", "a", "a"],
        "response": ["yes", "yes", "yes"],
        "population": ["b_cell"] * 3,
        "percentage": [10.0, 20.0, 60.0],
    })

    per_subject = prediction.average_per_subject(data)

    assert len(per_subject) == 1
    assert per_subject["percentage"].iloc[0] == pytest.approx(30.0)


def test_baseline_features_one_row_per_subject(make_db):
    conn = make_db(cohort_rows(signal=True) + EXCLUDED_ROWS)

    features = prediction.get_baseline_features(conn)

    assert len(features) == 2 * N_PER_GROUP
    assert features["subject"].is_unique
    assert not set(features["subject"]) & {"sbj_h", "sbj_c", "sbj_p", "sbj_w"}


def test_baseline_features_have_a_column_per_population_and_a_label(make_db):
    conn = make_db(cohort_rows(signal=True))

    features = prediction.get_baseline_features(conn)

    for population in POPULATIONS:
        assert population in features.columns
    assert set(features["responder"]) == {0, 1}
    assert features["responder"].sum() == N_PER_GROUP


def test_baseline_features_use_day_0_only(make_db):
    """The day-7/14 decoy samples are ~100% cd4; baseline cd4 is far lower."""
    conn = make_db(cohort_rows(signal=False))

    features = prediction.get_baseline_features(conn)

    assert features["cd4_t_cell"].max() < 50
    # Each row's population percentages come from one sample, so they add to 100.
    assert features[POPULATIONS].sum(axis=1).to_numpy() == pytest.approx(100)


# ---------- model evaluation ----------

def test_model_finds_a_planted_baseline_signal(make_db):
    conn = make_db(cohort_rows(signal=True))

    result = prediction.evaluate_baseline_model(prediction.get_baseline_features(conn), **FAST)

    assert result["auc"] > 0.9
    assert result["permutation_p_value"] < 0.05


def test_model_is_near_chance_without_a_signal(make_db):
    conn = make_db(cohort_rows(signal=False))

    result = prediction.evaluate_baseline_model(prediction.get_baseline_features(conn), **FAST)

    assert 0.3 < result["auc"] < 0.7
    assert result["permutation_p_value"] > 0.05


def test_model_reports_its_setup(make_db):
    conn = make_db(cohort_rows(signal=True))

    result = prediction.evaluate_baseline_model(
        prediction.get_baseline_features(conn), n_splits=5, **FAST)

    assert result["n_subjects"] == 2 * N_PER_GROUP
    assert len(result["fold_aucs"]) == 5
    coefficients = result["coefficients"]
    assert list(coefficients["population"]) == POPULATIONS
    # The planted cd4 signal should have the largest positive coefficient.
    top = coefficients.sort_values("coefficient", ascending=False).iloc[0]
    assert top["population"] == "cd4_t_cell"


def test_small_cohort_uses_fewer_folds():
    """3 responders can't fill 5 folds, so the model should fall back to 3."""
    features = pd.DataFrame({
        "subject": [f"s{i}" for i in range(6)],
        "response": ["yes"] * 3 + ["no"] * 3,
        "b_cell": [10, 11, 12, 20, 21, 22],
        "cd4_t_cell": [90, 89, 88, 80, 79, 78],
        "responder": [1, 1, 1, 0, 0, 0],
    })

    result = prediction.evaluate_baseline_model(features, n_splits=5, n_permutations=10)

    assert result["n_splits"] == 3
    assert len(result["fold_aucs"]) == 3


def test_too_few_subjects_raises_a_clear_error():
    features = pd.DataFrame({
        "subject": ["a", "b", "c"], "response": ["yes", "no", "no"],
        "b_cell": [1, 2, 3], "responder": [1, 0, 0],
    })

    with pytest.raises(ValueError, match="at least 2 responders"):
        prediction.evaluate_baseline_model(features)


def test_model_is_reproducible(make_db):
    conn = make_db(cohort_rows(signal=False))
    features = prediction.get_baseline_features(conn)

    first = prediction.evaluate_baseline_model(features, **FAST)
    second = prediction.evaluate_baseline_model(features, **FAST)

    assert first["auc"] == second["auc"]
    assert first["permutation_p_value"] == second["permutation_p_value"]


# ---------- saving for the dashboard ----------

def test_save_writes_summary_and_coefficients(make_db):
    conn = make_db(cohort_rows(signal=True))

    prediction.save_prediction_results(conn, n_permutations=10)
    prediction.save_prediction_results(conn, n_permutations=10)  # re-runnable, like the rest of the pipeline

    summary = pd.read_sql_query("SELECT * FROM baseline_prediction", conn)
    coefficients = pd.read_sql_query("SELECT * FROM baseline_coefficients", conn)
    assert len(summary) == 1
    assert {"auc", "auc_fold_sd", "permutation_p_value", "n_subjects"} <= set(summary.columns)
    assert len(coefficients) == len(POPULATIONS)
