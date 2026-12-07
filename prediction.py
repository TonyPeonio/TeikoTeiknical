"""Can a patient's immune profile before treatment predict whether they'll respond?

Run with:  python prediction.py   (after python load_data.py)

Part 3 asks whether responders and non-responders change differently during
treatment. Bob's real question is whether we can tell who will respond BEFORE
treatment starts, so this is my attempt at that.

How it works:
  1. Features: for each melanoma / miraclib / PBMC subject, the relative
     frequency of each population at day 0 only. Days 7 and 14 aren't
     available until treatment has started, so using them would be cheating.
  2. Model: logistic regression on the standardized frequencies.
  3. Scoring: 5-fold stratified cross-validation with ROC AUC. Every subject
     is scored by a model that never saw them during training.
     AUC 0.5 = coin flip, 1.0 = perfect.
  4. Is it better than chance? A permutation test shuffles the responder labels
     many times and reruns the cross-validation. The p-value is the share of
     shuffles that scored at least as well as the real labels.

One thing to keep in mind: the five percentages always add up to 100, so they
aren't independent of each other. The coefficients only mean something
relative to the other populations, not on their own.
"""

import sqlite3

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, permutation_test_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from load_data import DB_PATH
from statistical_analysis import TIME_COLUMN, get_analysis_data

NON_FEATURE_COLUMNS = ["subject", "response", "responder"]
SUMMARY_COLUMNS = ["auc", "auc_fold_sd", "permutation_p_value", "n_subjects",
                   "n_responders", "n_splits", "n_permutations"]


def average_per_subject(data):
    """One mean percentage per (subject, population).

    response never changes for a subject, so grouping by it too just keeps the column.
    """
    return data.groupby(["subject", "response", "population"], as_index=False)["percentage"].mean()


def get_baseline_features(connection):
    """One row per subject: their day 0 percentage for each population, plus a 0/1 responder label."""
    data = get_analysis_data(connection)
    baseline = data[data[TIME_COLUMN] == 0]
    # If someone ever has two day 0 samples, this averages them so they're still one row.
    per_subject = average_per_subject(baseline)

    # Build the wide table one population at a time: start with (subject, response)
    # and merge on one column per population.
    features = per_subject[["subject", "response"]].drop_duplicates()
    for population in baseline["population"].unique():
        column = per_subject[per_subject["population"] == population][["subject", "percentage"]]
        features = pd.merge(features, column.rename(columns={"percentage": population}),
                            on="subject")

    # scikit-learn needs numbers for the labels: responder = 1, non-responder = 0.
    features["responder"] = (features["response"] == "yes").astype(int)
    return features.reset_index(drop=True)


def build_model():
    """Standardize each population, then fit a logistic regression.

    Scaling puts every population on the same scale (mean 0, sd 1) so the
    coefficients can be compared. Because it's inside the pipeline, the scaler
    is refit on each training fold, so nothing leaks in from the test fold.
    """
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def evaluate_baseline_model(features, n_splits=5, n_permutations=200, seed=0):
    """Cross-validated AUC, permutation p-value and coefficients for the baseline model."""
    populations = [c for c in features.columns if c not in NON_FEATURE_COLUMNS]
    X = features[populations].to_numpy()
    y = features["responder"].to_numpy()

    # Every fold needs at least one responder and one non-responder, so a small
    # cohort gets fewer folds (3 responders -> 3 folds). Below 2 there's nothing to do.
    smallest_class = int(min(y.sum(), len(y) - y.sum()))
    if smallest_class < 2:
        raise ValueError("Need at least 2 responders and 2 non-responders to evaluate the model.")
    n_splits = min(n_splits, smallest_class)

    # Stratified means every fold keeps the same responder/non-responder ratio.
    # The fixed random_state makes the splits, and so the results, reproducible.
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    fold_aucs = cross_val_score(build_model(), X, y, cv=folds, scoring="roc_auc")
    _, _, permutation_p = permutation_test_score(
        build_model(), X, y, cv=folds, scoring="roc_auc",
        n_permutations=n_permutations, random_state=seed,
    )

    # Coefficients from one model fit on everyone. These are just for interpretation;
    # the cross-validated AUC above is the honest measure of how well it works.
    full_model = build_model().fit(X, y)
    coefficients = pd.DataFrame({"population": populations,
                                 "coefficient": full_model[-1].coef_[0]})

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


def save_prediction_results(connection, n_permutations=200):
    """Runs the model and saves the summary and coefficients for the dashboard."""
    result = evaluate_baseline_model(get_baseline_features(connection),
                                     n_permutations=n_permutations)

    summary = pd.DataFrame([{key: result[key] for key in SUMMARY_COLUMNS}])
    # "replace" so running the pipeline again doesn't duplicate rows.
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

    verdict = "better than chance" if result["permutation_p_value"] < 0.05 else "no better than chance"
    print(f"Prediction: day 0 frequencies give a cross-validated AUC of {result['auc']:.3f} "
          f"(permutation p = {result['permutation_p_value']:.3f}), {verdict}")
