"""Dashboard for Bob's analysis (Parts 2-4, plus the summary and prediction model).

Run with:  make dashboard

Everything comes from cell-count.db. If the database is missing or out of date
(like on Streamlit Community Cloud), it gets built from cell-count.csv first.

Streamlit reruns this whole file every time someone changes a filter or toggle,
so the load functions use @st.cache_data to avoid querying the database each time.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from load_data import DB_PATH, connect
from pipeline import ensure_database
from statistical_analysis import ALPHA, build_boxplot_figure, change_from_baseline, \
    get_analysis_data
from subset_analysis import avg_b_cell_male_responders_t0, get_baseline_cohort, \
    samples_per_project, subjects_by

st.set_page_config(page_title="Loblaw Bio · miraclib analysis", layout="wide")

# ---------------------------------------------------------------- styling
# The colors and font are set in .streamlit/config.toml. This CSS handles the
# headline sizes and cards, which the theme settings can't do.
st.markdown(
    """
    <style>
    .block-container { max-width: 1180px; padding-top: 2.5rem; }
    .hero-eyebrow { color: #FF3534; font-weight: 600; font-size: 0.95rem; margin-bottom: 0.25rem; }
    .hero-title { font-size: 3.1rem; font-weight: 800; letter-spacing: -0.045em;
                  line-height: 1.05; color: #111111; margin: 0 0 0.75rem 0; }
    .hero-sub { color: #6B6B6B; font-size: 1.15rem; font-weight: 500; max-width: 760px; }
    .section-title { font-size: 1.9rem; font-weight: 700; letter-spacing: -0.03em;
                     color: #111111; margin: 0.5rem 0 0.25rem 0; }
    .section-title .accent { color: #FF3534; }
    .muted { color: #6B6B6B; }
    .summary { font-size: 1.05rem; line-height: 1.6; max-width: 860px; }
    .stat-card { background: #FFFFFF; border: 1px solid #ECECEC; border-radius: 12px;
                 padding: 1.1rem 1.25rem; box-shadow: 0 4px 16px rgba(0,0,0,0.04); height: 100%; }
    .stat-value { color: #FF3534; font-size: 2.1rem; font-weight: 800; letter-spacing: -0.03em; }
    .stat-label { color: #111111; font-weight: 600; font-size: 0.95rem; }
    .stat-note { color: #6B6B6B; font-size: 0.85rem; }
    .callout { background: #FFFFFF; border-left: 4px solid #FF3534; border-radius: 8px;
               padding: 0.9rem 1.1rem; color: #111111; box-shadow: 0 4px 16px rgba(0,0,0,0.04); }
    .stTabs [data-baseweb="tab-list"] { gap: 1.5rem; border-bottom: 1px solid #E5E5E5; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def section_title(accent, rest):
    """Section heading with the first part in red."""
    st.markdown(f'<div class="section-title"><span class="accent">{accent}</span> {rest}</div>',
                unsafe_allow_html=True)


def stat_card(column, value, label, note=""):
    column.markdown(
        f'<div class="stat-card"><div class="stat-value">{value}</div>'
        f'<div class="stat-label">{label}</div><div class="stat-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------- data
def prepare_database():
    """Builds the database if it's missing or out of date. Returns True if it was built.

    Not cached on purpose: checking the tables is quick, and Streamlit keeps cached
    results across a redeploy, which skipped the rebuild after Part 3 got a new table.
    """
    return ensure_database(db_path=DB_PATH)


def read_table(query):
    """Runs a SQL query and returns the result as a DataFrame."""
    connection = connect(DB_PATH)
    try:
        return pd.read_sql_query(query, connection)
    finally:
        connection.close()


@st.cache_data
def load_frequencies():
    return read_table("SELECT * FROM cell_frequencies")


@st.cache_data
def load_overview():
    return read_table(
        """
        SELECT (SELECT COUNT(*) FROM projects) AS projects,
               (SELECT COUNT(*) FROM subjects) AS subjects,
               (SELECT COUNT(*) FROM samples)  AS samples,
               (SELECT COUNT(DISTINCT population) FROM cell_counts) AS populations
        """
    ).iloc[0]


@st.cache_data
def load_comparison():
    comparison = read_table("SELECT * FROM responder_comparison")
    # SQLite stores True/False as 1/0, so this turns them back into True/False
    # so the column works as a filter again.
    comparison["significant"] = comparison["significant"].astype(bool)
    return comparison


@st.cache_data
def load_frequency_comparison():
    comparison = read_table("SELECT * FROM frequency_comparison")
    comparison["significant"] = comparison["significant"].astype(bool)
    return comparison


@st.cache_data
def load_prediction():
    summary = read_table("SELECT * FROM baseline_prediction").iloc[0]
    coefficients = read_table("SELECT * FROM baseline_coefficients")
    return summary, coefficients


@st.cache_data
def load_part3_data():
    connection = connect(DB_PATH)
    try:
        per_sample = get_analysis_data(connection)
    finally:
        connection.close()
    return per_sample, change_from_baseline(per_sample), list(per_sample["population"].unique())


@st.cache_data
def load_subset():
    connection = connect(DB_PATH)
    try:
        cohort = get_baseline_cohort(connection)
        avg_b = avg_b_cell_male_responders_t0(connection)
    finally:
        connection.close()
    return cohort, avg_b


with st.spinner("Building the database from cell-count.csv (only the first time)..."):
    if prepare_database():
        st.cache_data.clear()  # anything cached was read from the old database

overview = load_overview()
comparison = load_comparison()
frequency_comparison = load_frequency_comparison()
prediction_summary, coefficients = load_prediction()
cohort, avg_b = load_subset()

# Readable names for the populations when they show up in sentences.
POPULATION_NAMES = {"b_cell": "B cells", "cd8_t_cell": "CD8 T cells",
                    "cd4_t_cell": "CD4 T cells", "nk_cell": "NK cells", "monocyte": "Monocytes"}


def readable(population):
    return POPULATION_NAMES.get(population, population)


def format_average(value):
    """Two decimals, or "n/a" when no samples matched (the query returns None then)."""
    return f"{value:.2f}" if value is not None else "n/a"


best = comparison.sort_values("p_value").iloc[0]  # the population with the strongest result
significant = comparison[comparison["significant"]]
auc = prediction_summary["auc"]
permutation_p = prediction_summary["permutation_p_value"]

# ---------------------------------------------------------------- header
st.markdown('<div class="hero-eyebrow">Loblaw Bio · miraclib clinical trial</div>',
            unsafe_allow_html=True)
st.markdown('<div class="hero-title">miraclib immune cell analysis</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Cell population frequencies for all '
    f'{overview["samples"]:,} samples, a comparison of melanoma patients who did and '
    "didn't respond to miraclib, and a breakdown of the baseline samples.</div>",
    unsafe_allow_html=True,
)
st.write("")

c1, c2, c3, c4 = st.columns(4)
stat_card(c1, f'{overview["samples"]:,}', "Samples", f'{overview["subjects"]:,} subjects')
stat_card(c2, f'{overview["projects"]}', "Projects", f'{overview["populations"]} cell populations')
stat_card(c3, f'{len(significant)} / {len(comparison)}',
          "Significant populations", "after Benjamini-Hochberg correction")
stat_card(c4, format_average(avg_b), "Avg. B cells",
          "melanoma males, responders, day 0")
st.write("")

summary_tab, part2, part3, part4 = st.tabs(
    ["Summary", "Frequencies", "Responders", "Baseline cohort"])

# ---------------------------------------------------------------- Summary
with summary_tab:
    section_title("Results summary", "for Bob")

    def change_phrase(row):
        return (f"{readable(row['population'])} changed by a median of "
                f"{row['responder_median_change']:+.1f} percentage points in responders vs. "
                f"{row['non_responder_median_change']:+.1f} in non-responders "
                f"(adjusted p = {row['p_adjusted']:.3f})")

    intro = ("I compared how much each cell population changed from day 0 (before "
             "treatment) to day 14 in responders vs. non-responders. ")
    if len(significant) == 0:
        comparison_text = intro + (
            "None of the five populations changed differently between the groups once the "
            "p-values are corrected for multiple testing with Benjamini-Hochberg. The closest "
            f"was {change_phrase(best)}."
        )
    else:
        n_other = len(comparison) - len(significant)
        comparison_text = intro + (
            "After correcting for testing five populations with Benjamini-Hochberg, "
            + "; ".join(change_phrase(row) for _, row in significant.iterrows())
            + f". The other {n_other} populations didn't change differently between the groups."
        )

    direct_best = frequency_comparison.sort_values("p_value").iloc[0]
    n_direct = int(frequency_comparison["significant"].sum())
    comparison_text += (
        " Comparing the relative frequencies directly (each patient's average over days 0, 7 "
        f"and 14), {n_direct} of {len(frequency_comparison)} populations are significant after "
        f"correction, and {readable(direct_best['population'])} came closest (adjusted p = "
        f"{direct_best['p_adjusted']:.3f}). That version includes day 0, before the drug could "
        "do anything, which waters down the difference, so I focus on the change."
    )

    prediction_text = (
        "I also tried to predict who would respond using only each patient's cell "
        "frequencies before treatment started (day 0). "
    )
    if permutation_p < ALPHA:
        prediction_text += (
            f"The model did better than chance (cross-validated AUC = {auc:.2f}, "
            f"permutation test p = {permutation_p:.2f})."
        )
    else:
        prediction_text += (
            f"The model did no better than a coin flip (cross-validated AUC = {auc:.2f}, "
            f"permutation test p = {permutation_p:.2f}). So based on the data so far, a "
            "patient's baseline levels of these five populations don't tell us whether "
            "they'll respond to miraclib."
        )
        if len(significant) > 0:
            prediction_text += (" The difference between the groups shows up during "
                                "treatment, not before it.")

    n_patients = int(best["n_responders"] + best["n_non_responders"])
    if len(significant) > 0:
        top = significant.sort_values("p_value").iloc[0]
        caveat_text = (
            f"The shift in {readable(top['population'])} is small (about "
            f"{abs(top['responder_median_change']):.1f} percentage points in responders). The "
            f"other populations could still have small differences that {n_patients} patients "
            "isn't enough to pick up."
        )
    else:
        caveat_text = (
            f"With {n_patients} patients, a real but small difference could still be missed, "
            "so a bigger cohort would help."
        )
    details_text = (
        "The other tabs have the details: every sample's frequencies, the boxplots and "
        "statistics behind these conclusions, and the baseline samples broken down by "
        "project, response and sex. For melanoma males who responded, the average B-cell "
        f"count at time 0 was {format_average(avg_b)}."
    )
    paragraphs = "".join(f"<p>{text}</p>" for text in
                         [comparison_text, prediction_text, caveat_text, details_text])
    st.markdown(f'<div class="summary">{paragraphs}</div>', unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    stat_card(k1, f"{len(significant)} / {len(comparison)}", "Significant populations",
              "after Benjamini-Hochberg correction")
    stat_card(k2, f"{auc:.2f}", "Prediction AUC", "day 0 frequencies, 0.5 = coin flip")
    stat_card(k3, f"{permutation_p:.2f}", "Permutation p-value",
              "is the model better than chance?")
    st.write("")

    if len(significant) > 0:
        name = readable(top["population"])
        next_steps = [
            f"Whether the change in {name} already shows up by day 7, which could flag "
            "likely responders early in treatment",
            f"Confirming the result for {name} in a new group of patients",
        ]
    else:
        next_steps = ["More subjects, since a small difference could still be there"]
    next_steps.append("Other markers or cell subsets, since baseline levels of these five "
                      "populations don't predict response")
    st.markdown("**What I'd look at next**\n" + "".join(f"\n- {step}" for step in next_steps))

# ---------------------------------------------------------------- Part 2
with part2:
    section_title("Part 2:", "Relative frequency of each population")
    st.markdown('<p class="muted">Each population\'s count as a percentage of the total '
                'cell count for that sample.</p>', unsafe_allow_html=True)
    frequencies = load_frequencies()

    col1, col2 = st.columns(2)
    sample_search = col1.text_input("Sample id contains", placeholder="e.g. sample00001")
    chosen_populations = col2.multiselect(
        "Populations", list(frequencies["population"].unique()), placeholder="All populations")

    shown = frequencies
    if sample_search:
        shown = shown[shown["sample"].str.contains(sample_search.strip(), case=False)]
    if chosen_populations:
        shown = shown[shown["population"].isin(chosen_populations)]

    st.caption(f"{len(shown):,} of {len(frequencies):,} rows")
    st.dataframe(shown, hide_index=True, width="stretch", height=420,
                 column_config={"percentage": st.column_config.NumberColumn(format="%.2f")})

# ---------------------------------------------------------------- Part 3
with part3:
    section_title("Part 3:", "Responders vs. non-responders")
    st.markdown(
        '<p class="muted">Melanoma patients treated with miraclib, PBMC samples only. For '
        "each patient I took the change in each population from day 0 (before treatment) to "
        "day 14. The drug can't have done anything at day 0, so the change is what measures "
        "its effect, and each patient acts as their own control. That also gives one value "
        "per patient, since samples from the same person aren't independent. The changes are "
        "compared with a two-sided Mann-Whitney U test, and the p-values are corrected for "
        "the five tests with Benjamini-Hochberg.</p>",
        unsafe_allow_html=True,
    )

    if len(significant) > 0:
        verdict = (f"<b>Changed differently in responders after correction "
                   f"(adjusted p &lt; {ALPHA}):</b> "
                   f"{', '.join(readable(p) for p in significant['population'])}.")
    else:
        verdict = (f"<b>None of the populations are significant after correction</b> "
                   f"(adjusted p &lt; {ALPHA}). The closest is <b>{readable(best['population'])}</b>: "
                   f"raw p = {best['p_value']:.4f}, adjusted p = {best['p_adjusted']:.4f}. "
                   "It would need more subjects to confirm.")
    st.markdown(f'<div class="callout">{verdict}</div>', unsafe_allow_html=True)
    st.write("")

    per_sample, changes, population_order = load_part3_data()
    by_sample = st.toggle("Show each sample's relative frequency instead of the change",
                          value=False)
    if by_sample:
        figure = build_boxplot_figure(per_sample, population_order, value_column="percentage",
                                      ylabel="Relative frequency (%)")
        caption = "One point per sample (days 0, 7 and 14)."
    else:
        figure = build_boxplot_figure(changes, population_order)
        caption = "One point per subject: day 14 minus day 0. The dashed line is no change."
    st.pyplot(figure, width="stretch")
    plt.close(figure)  # st.pyplot doesn't close it, and every rerun would leave one open
    st.caption(caption + " Red = responders, charcoal = non-responders.")

    st.dataframe(
        comparison, hide_index=True, width="stretch",
        column_config={
            "responder_median_change": st.column_config.NumberColumn(
                "responder median change", format="%+.2f"),
            "non_responder_median_change": st.column_config.NumberColumn(
                "non-responder median change", format="%+.2f"),
            "p_value": st.column_config.NumberColumn("raw p", format="%.4f"),
            "p_adjusted": st.column_config.NumberColumn("p adjusted (BH)", format="%.4f"),
        },
    )
    st.caption("n = number of subjects. Changes are in percentage points (day 14 minus day 0).")

    st.markdown("**Relative frequencies compared directly** (each patient's average over days "
                "0, 7 and 14, same test and correction)")
    st.dataframe(
        frequency_comparison, hide_index=True, width="stretch",
        column_config={
            "responder_median": st.column_config.NumberColumn("responder median %", format="%.2f"),
            "non_responder_median": st.column_config.NumberColumn(
                "non-responder median %", format="%.2f"),
            "p_value": st.column_config.NumberColumn("raw p", format="%.4f"),
            "p_adjusted": st.column_config.NumberColumn("p adjusted (BH)", format="%.4f"),
        },
    )

    st.write("")
    section_title("Prediction:", "can day 0 frequencies predict response?")
    st.markdown(
        '<p class="muted">A logistic regression on each patient\'s day 0 percentages, scored '
        "with 5-fold cross-validation so every patient is scored by a model that never saw "
        "them. The permutation test shuffles the responder labels "
        f"{int(prediction_summary['n_permutations'])} times to check whether the result "
        "beats chance.</p>",
        unsafe_allow_html=True,
    )
    p1, p2, p3 = st.columns(3)
    stat_card(p1, f"{auc:.3f}", "Cross-validated AUC",
              f"+/- {prediction_summary['auc_fold_sd']:.3f} across folds")
    stat_card(p2, f"{permutation_p:.3f}", "Permutation p-value")
    stat_card(p3, f"{int(prediction_summary['n_subjects'])}", "Subjects",
              f"{int(prediction_summary['n_responders'])} responders")
    st.write("")
    st.dataframe(coefficients, hide_index=True, width="stretch",
                 column_config={"coefficient": st.column_config.NumberColumn(format="%+.3f")})
    st.caption("Positive = higher frequency, a little more likely to respond. The five "
               "percentages always add up to 100, so the coefficients only mean something "
               "relative to each other.")

# ---------------------------------------------------------------- Part 4
with part4:
    section_title("Part 4:", "Baseline cohort")
    st.markdown('<p class="muted">Melanoma PBMC samples at baseline (time_from_treatment_start = 0) '
                'from patients treated with miraclib.</p>', unsafe_allow_html=True)

    k1, k2, k3 = st.columns(3)
    stat_card(k1, f"{len(cohort):,}", "Baseline samples")
    stat_card(k2, f"{cohort['subject'].nunique():,}", "Subjects")
    stat_card(k3, f"{cohort['project'].nunique()}", "Projects represented")
    st.write("")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Samples per project**")
        st.dataframe(samples_per_project(cohort), hide_index=True, width="stretch")
    with col2:
        st.markdown("**Subjects by response**")
        st.dataframe(subjects_by(cohort, "response"), hide_index=True, width="stretch")
    with col3:
        st.markdown("**Subjects by sex**")
        st.dataframe(subjects_by(cohort, "sex"), hide_index=True, width="stretch")

    st.write("")
    st.markdown("**Average B-cell count:** melanoma males who responded, time 0, all sample "
                "types and treatments")
    st.metric("Average B cells", format_average(avg_b), label_visibility="collapsed")
