# Teiko Technical: Loblaw Bio miraclib analysis

This is Tony Peonio's submission for the Teiko bioinformatics engineering technical.

The project loads `cell-count.csv` into a SQLite database, looks at how immune cell
populations relate to miraclib response, and shows the results in a Streamlit dashboard.

Dashboard: https://teikoteiknical-3rx6ntdbbjmbjq26w5nd5g.streamlit.app/
(it's on Streamlit Community Cloud, so it can take a minute to wake up if nobody has
opened it in a while).

## Results summary for Bob

The dashboard shows the frequency of each cell type in each sample, so they can be
compared easily. I compared how much each cell population changed from day 0 (before
treatment) to day 14 in responders vs. non-responders. B cells were the one population
that changed differently. Responders' B cells dropped by a median of 1.0 percentage
point, while non-responders' stayed about the same (+0.1). That holds up after
correcting for testing five populations with Benjamini-Hochberg (adjusted p = 0.031).
The shift is small (about 1 percentage point, when B cells make up roughly 10% of
cells). The other four populations didn't change differently between the groups.
Comparing the relative frequencies directly (each patient's average over days 0, 7 and
14), none of the populations are significant after correction, and CD4 T cells came
closest (adjusted p = 0.062). That version includes day 0, before the drug could do
anything, which waters down the difference, so I focus on the change.

I also tried to predict who would respond using only each patient's cell frequencies
before treatment started (day 0). The model did no better than a coin flip
(cross-validated AUC = 0.48, permutation test p = 0.75). So based on the data so far, a
patient's baseline levels of these five populations don't tell us whether they'll
respond to miraclib. The difference between the groups shows up during treatment, not
before it.

The statistics behind these conclusions are shown in more detail in the dashboard. Bob
can also see all melanoma PBMC samples at baseline from patients treated with miraclib,
along with the number of samples from each project, the number of responders vs.
non-responders, and males vs. females. For melanoma males who responded, the average
B-cell count at time 0 was 10206.15.

What I'd look at next:
- Whether the B-cell drop already shows up by day 7, which could flag likely responders
  early in treatment
- Confirming the B-cell result in a new group of patients
- Other markers or cell subsets, since baseline levels of these five populations don't
  predict response

## Running it (GitHub Codespaces)

```bash
make setup       # installs the pinned packages in requirements.txt
make pipeline    # builds cell-count.db and runs every part (prints the results)
make dashboard   # starts the dashboard on port 8501
make test        # optional: runs the tests
```

After `make dashboard`, Codespaces should pop up an option to open port 8501 in the
browser. If it doesn't, open the Ports tab and click the globe icon next to 8501.

You can run `make pipeline` as many times as you want. It rebuilds the database from the
CSV every time. If the dashboard is started somewhere the pipeline was never run (like
Streamlit Community Cloud), it builds the database itself the first time it starts.

## Code structure

| File | Part | What it does |
|---|---|---|
| `load_data.py` | 1 | Creates the schema and loads `cell-count.csv` into `cell-count.db` |
| `cell_frequencies.py` | 2 | Relative frequency of each population in each sample |
| `statistical_analysis.py` | 3 | Responders vs. non-responders: tests, boxplots |
| `prediction.py` | 3 | Whether baseline frequencies can predict response |
| `subset_analysis.py` | 4 | Baseline cohort counts and the B-cell average |
| `pipeline.py` | 1-3 | Builds every table the dashboard needs in one call |
| `dashboard.py` | 2-4 | The Streamlit dashboard |
| `tests/` | all | pytest tests |
| `Makefile` | | `setup`, `pipeline`, `test`, `dashboard` |

Every script keeps its logic in functions and only runs things inside
`if __name__ == "__main__":`. That way the tests and the dashboard can import the same
functions without running the whole script.

`make pipeline` also creates `cell-count.db` and the two Part 3 boxplots in `outputs/`.
They're all git-ignored since they get rebuilt from the CSV.

## Part 1: Database schema

The column names match `cell-count.csv`.

```
projects ──< subjects ──< samples ──< cell_counts
```

| Table | Primary key | Columns |
|---|---|---|
| `projects` | `project` | |
| `subjects` | `subject` | `project`, `condition`, `age`, `sex`, `treatment`, `response` |
| `samples` | `sample` | `subject`, `sample_type`, `time_from_treatment_start` |
| `cell_counts` | (`sample`, `population`) | `sample`, `population`, `count` |

Why I set it up this way:
- Condition, age, sex, treatment and response describe a patient, not a sample. The CSV
  repeats them on every sample, so I store them once per subject instead.
- Cell counts get their own table with one row per sample and population, instead of
  one column per population. If Bob adds a new population later, it's just more rows.
  The schema and the code don't need to change. One of the tests loads a CSV with a 6th
  population to check this.
- Foreign keys are turned on, so a sample can't point to a subject that doesn't exist.
  SQLite only enforces them when each connection turns them on, so every file opens the
  database through one `connect()` helper in `load_data.py` that always does.
- There are indexes on the columns that the analysis joins and filters on.

How it would handle a lot more data:
- New projects, subjects, samples and populations are all just new rows. One test loads
  10 projects with 50 subjects each.
- The indexes keep the filters fast as the tables grow.
- Results that take a while to compute are saved as tables, so the dashboard doesn't
  have to recompute them every time someone opens it.
- If it got too big for SQLite (lots of people writing at once, or many millions of
  rows), the same schema would work in PostgreSQL.

## Part 2: Relative frequencies

For each sample, `total_count` is the sum of all five population counts, and
`percentage = count / total_count * 100`. There's one row for each sample and
population, with the columns `sample, total_count, population, count, percentage`. It's
saved to the `cell_frequencies` table (52,500 rows), and the dashboard can filter it by
sample and population.

## Part 3: Responders vs. non-responders (melanoma, miraclib, PBMC)

How I compared them:
1. Kept only melanoma patients treated with miraclib, and only PBMC samples.
2. For each patient and population, took the change in percentage from day 0 to
   day 14. Day 0 is before treatment, so the drug can't have done anything yet.
   Looking at the change is what actually measures the drug's effect, and each patient
   acts as their own control, so differences people already had before treatment
   cancel out. It also leaves one value per patient. Samples from the same person
   aren't independent, so counting 1,968 samples from 656 people as 1,968 separate
   data points would make the p-values look smaller than they should be
   (pseudoreplication).
3. Compared the changes in responders (331 subjects) and non-responders (325) for each
   population with a two-sided Mann-Whitney U test. It compares ranks instead of means,
   so it doesn't assume the changes are normally distributed.
4. Since there are five populations, there are five tests. I corrected the p-values with
   Benjamini-Hochberg, which controls the false discovery rate. A population only counts
   as significant if its adjusted p-value is below 0.05.

Median change from day 0 to day 14, in percentage points:

| population | responders | non-responders | raw p | adjusted p | significant |
|---|---|---|---|---|---|
| b_cell | -1.00 | +0.15 | 0.0062 | 0.0309 | yes |
| cd4_t_cell | +1.16 | +0.08 | 0.1090 | 0.2724 | no |
| cd8_t_cell | -0.04 | -0.20 | 0.7224 | 0.7224 | no |
| monocyte | -0.36 | -0.22 | 0.6042 | 0.7224 | no |
| nk_cell | -0.60 | -0.53 | 0.5417 | 0.7224 | no |

I also ran the comparison exactly as the assignment words it, on the relative
frequencies themselves. I used each patient's average over days 0, 7 and 14, so there's
still one value per patient, with the same test and correction:

| population | responder median % | non-responder median % | raw p | adjusted p | significant |
|---|---|---|---|---|---|
| b_cell | 9.67 | 9.84 | 0.3458 | 0.4322 | no |
| cd4_t_cell | 30.21 | 29.82 | 0.0124 | 0.0621 | no |
| cd8_t_cell | 24.90 | 25.01 | 0.6221 | 0.6221 | no |
| monocyte | 19.79 | 20.28 | 0.2645 | 0.4322 | no |
| nk_cell | 14.74 | 14.96 | 0.1267 | 0.3169 | no |

None of them are significant after correction. CD4 T cells come closest, but this version
mixes in day 0, before the drug could have done anything, which waters down any
difference the drug causes. That's why the change from day 0 is my main result.

At day 0 the two groups look the same in every population (the medians are within
about 0.7 percentage points of each other), which matches the prediction result below.

There are two boxplots, both with one panel per population and its own y-axis:
- `outputs/responders_boxplot.png`: the relative frequency of every sample, responders
  vs. non-responders. This is the plot the assignment asks for.
- `outputs/responders_change_boxplot.png`: each patient's change from day 0 to day 14,
  which is what the test above is actually run on.

The dashboard shows both (there's a toggle on the Responders tab).

### Can baseline frequencies predict response?

Part 3 asks whether the groups change differently during treatment. Bob's real question
is whether we can tell who will respond before treatment, so I also built a model for
that (`prediction.py`):
1. One row per subject, using only the day 0 percentages. Days 7 and 14 aren't available
   before treatment starts, so using them would be cheating.
2. A logistic regression on the standardized percentages.
3. 5-fold stratified cross-validation, scored with ROC AUC. Each subject is scored by a
   model that never saw them during training. An AUC of 0.5 is a coin flip and 1.0 is
   perfect.
4. A permutation test that shuffles the responder labels 200 times and reruns the whole
   cross-validation, to check whether the real AUC is better than chance.

The cross-validated AUC was 0.478 (fold AUCs from 0.43 to 0.56), and the permutation
test p-value was 0.746, so the model is no better than chance. One thing to keep in mind
is that the five percentages always add up to 100, so the coefficients only mean
something relative to each other.

## Part 4: Baseline subset analysis

Melanoma PBMC samples at baseline (`time_from_treatment_start = 0`) from patients treated
with miraclib: 656 samples from 656 subjects.

| | |
|---|---|
| Samples per project | prj1: 384, prj3: 272 |
| Subjects by response | responders: 331, non-responders: 325 |
| Subjects by sex | male: 344, female: 312 |

Subjects are counted with `nunique()`, so a subject with more than one baseline sample
would only be counted once. The projects come from the data instead of a hard-coded list.

Average B-cell count for melanoma males who responded, at time 0, across all sample types
and treatments: 10206.15

## Testing

```bash
make test
```

The tests use small made-up datasets where I already know what the right answer should
be. For example, one has a planted difference between responders and non-responders that
has to be found, another has a subject with two baseline samples who should only be
counted once, and the prediction tests check that the model finds a planted signal and
stays near chance when there isn't one. Some tests cover scaling, like adding a new
population or a new project. There's also a dashboard test that runs the app against the
real database (it's skipped if `make pipeline` hasn't been run), and a test that makes
sure a database left over from an older version of the code gets rebuilt instead of
crashing the dashboard. `pytest.ini` treats warnings as errors, so a pass means there
were no warnings either.

## Deploying the dashboard (Streamlit Community Cloud)

1. Push the repository to GitHub.
2. On share.streamlit.io, choose Create app, pick this repository and branch, and set the
   main file to `dashboard.py`.
3. Under Advanced settings, choose Python 3.12.

The database gets built automatically the first time the app starts.
