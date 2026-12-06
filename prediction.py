"""Can a patient's baseline immune profile predict response to miraclib?

Run with:  python prediction.py   (after python load_data.py)

Part 3 asks whether responders and non-responders differ. This module asks
the question Bob actually cares about: before treatment starts, can we tell
who will respond?

Method:
  1. Features: for each melanoma / miraclib / PBMC subject, the relative
     frequency of each population at BASELINE (day 0) only. Using later
     timepoints would mean "predicting" response with information that
     isn't available until after treatment has begun.
  2. Model: logistic regression on standardized frequencies.
  3. Evaluation: 5-fold stratified cross-validation, scored by ROC AUC.
     The model is always scored on subjects it was not trained on.
     AUC 0.5 = coin flip, 1.0 = perfect separation.
  4. Is it better than chance? A permutation test shuffles the responder
     labels many times and re-runs the cross-validation. The p-value is the
     share of shuffles that scored at least as well as the real labels.

Note: the five percentages always add up to 100 (compositional data), so they
are not independent of each other. Logistic regression's default L2
regularization keeps the fit stable, but individual coefficients should be
read as "relative to the other populations", not in isolation.
"""

import sqlite3

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from statistical_analysis import average_per_subject, get_analysis_data

DB_PATH = "cell-count.db"
NON_FEATURE_COLUMNS = ["subject", "response", "responder"]


def get_baseline_features(connection):
    """One row per subject: day-0 percentage of each population + a 0/1 responder label."""
    data = get_analysis_data(connection)  # melanoma, miraclib, PBMC (Part 3 filter)
    baseline = data[data["time_from_treatment_start"] == 0]
    populations = list(baseline["population"].unique())

    # If a subject ever has more than one baseline sample, average them so
    # each person is still exactly one row.
    per_subject = average_per_subject(baseline)

    # Build the wide table one population at a time:
    # start with (subject, response) and merge on a column per population.
    features = per_subject[["subject", "response"]].drop_duplicates()
    for population in populations:
        column = per_subject[per_subject["population"] == population][["subject", "percentage"]]
        column = column.rename(columns={"percentage": population})
        features = pd.merge(features, column, on="subject")

    # scikit-learn wants numeric labels: responder = 1, non-responder = 0.
    features["responder"] = (features["response"] == "yes").astype(int)
    return features.reset_index(drop=True)


def build_model():
    """Standardize each population, then fit a logistic regression.

    StandardScaler puts every population on the same scale (mean 0, sd 1),
    so coefficients are comparable across populations. Inside a pipeline it
    is re-fit on each training fold, so no information leaks from the test fold.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def evaluate_baseline_model(features, n_splits=5, n_permutations=200, seed=0):
    """Cross-validated AUC, permutation p-value and coefficients for the baseline model."""
    populations = [c for c in features.columns if c not in NON_FEATURE_COLUMNS]
    X = features[populations].to_numpy()
    y = features["responder"].to_numpy()

    # Each fold needs at least one subject of each class, so a small cohort
    # gets fewer folds (e.g. 3 responders -> 3 folds). Below 2 there is
    # nothing to cross-validate.
    smallest_class = int(min(y.sum(), len(y) - y.sum()))
    if smallest_class < 2:
        raise ValueError("Need at least 2 responders and 2 non-responders to evaluate the model.")
    n_splits = min(n_splits, smallest_class)

    # Stratified: every fold keeps the same responder / non-responder ratio.
    # A fixed random_state makes the split (and so the result) reproducible.
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_aucs = cross_val_score(build_model(), X, y, cv=folds, scoring="roc_auc")
    _, _, permutation_p = permutation_test_score(
        build_model(), X, y, cv=folds, scoring="roc_auc",
        n_permutations=n_permutations, random_state=seed,
    )

    # Coefficients from one model fit on everyone, for interpretation only
    # (the AUC above is the honest performance estimate).
    full_model = build_model().fit(X, y)
    coefficients = pd.DataFrame({
        "population": populations,
        "coefficient": full_model[-1].coef_[0],
    })

    return {
        "auc": float(fold_aucs.mean()),
        "auc_fold_sd": float(fold_aucs.std()),
        "fold_aucs": [float(a) for a in fold_aucs],
        "permutation_p_value": float(permutation_p),
        "n_subjects": len(features),
        "n_responders": int(y.sum()),
        "n_splits": n_splits,
        "n_permutations": n_permutations,
        "coefficients": coefficients,
    }


def describe_prediction(result):
    """Plain-English summary of the model result."""
    auc, p = result["auc"], result["permutation_p_value"]
    verdict = ("better than chance" if p < 0.05 else "not distinguishable from chance")
    return (
        f"Baseline (day 0) cell frequencies predict miraclib response with a "
        f"cross-validated AUC of {auc:.3f} (+/- {result['auc_fold_sd']:.3f} across "
        f"{result['n_splits']} folds; 0.5 = coin flip). Permutation test p = {p:.3f}: "
        f"{verdict}."
    )


def save_prediction_results(connection, n_permutations=200):
    """Evaluate the model and store the summary and coefficients for the dashboard."""
    result = evaluate_baseline_model(get_baseline_features(connection),
                                     n_permutations=n_permutations)

    summary = pd.DataFrame([{
        key: result[key]
        for key in ["auc", "auc_fold_sd", "permutation_p_value", "n_subjects",
                    "n_responders", "n_splits", "n_permutations"]
    }])
    # "replace" so re-running the pipeline never duplicates rows.
    summary.to_sql("baseline_prediction", connection, if_exists="replace", index=False)
    result["coefficients"].to_sql("baseline_coefficients", connection,
                                  if_exists="replace", index=False)
    connection.commit()
    return result


if __name__ == "__main__":
    connection = sqlite3.connect(DB_PATH)
    try:
        result = save_prediction_results(connection)
    finally:
        connection.close()

    print("Baseline prediction: can day-0 cell frequencies predict response to miraclib?")
    print(f"Subjects: {result['n_subjects']} ({result['n_responders']} responders)")
    print("Fold AUCs: " + ", ".join(f"{a:.3f}" for a in result["fold_aucs"]))
    print("\nStandardized coefficients (positive = higher frequency, more likely to respond):")
    print(result["coefficients"].to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    print("\n" + describe_prediction(result))
