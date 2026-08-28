# Recruitment Engagement — Messy Dataset, Baseline Model

MLSA SRM Technical Recruitment Task 6.2. Predicts whether an applicant will complete
their assigned task (`completed_task`), based on their profile data.

## How to run locally

1. Clone this repo and open `messy_dataset_baseline.ipynb`.
2. Easiest option: upload it to [Google Colab](https://colab.research.google.com/) and run
   all cells (Runtime → Run all). The notebook downloads the dataset directly from the
   starter repo, so no manual download is needed.
3. To run locally instead: `pip install pandas numpy scikit-learn matplotlib jupyter`,
   then `jupyter notebook messy_dataset_baseline.ipynb`.

## What I built

The dataset (`recruitment_engagement.csv`) had several real issues I had to handle before
modeling:

- **Inconsistent text casing** — `domain` had `Creatives` / `CREATIVES` / `creatives` as
  three separate-looking values for the same category. Fixed by lowercasing and stripping
  whitespace on all text columns.
- **Inconsistent category labels** — `year` mixed `First`, `1`, and `1st Year` for the same
  meaning. I mapped all variants to a consistent `1` / `2`.
- **Inconsistent yes/no encoding** — `prior_experience` had `Yes`/`yes`/`Y` and `No`/`no`/`N`.
  Mapped all to a clean `Yes`/`No`.
- **Impossible values** — a few rows had negative `prep_hours_last_week` and one had a
  negative `days_since_signup`. Since negative hours/days aren't physically possible, I
  treated these as data-entry errors and converted them to missing values rather than
  keeping them as (technically valid-looking) numbers, which would have quietly biased
  the model toward nonsense.
- **Missing values** — filled numeric columns with the median (robust to outliers) and
  categorical columns with the most frequent value, inside a scikit-learn pipeline so the
  same logic applies consistently to both train and test data. `subdomain` was missing for
  about a third of rows, so I kept "Unknown" as its own explicit category rather than
  guessing a value.
- **Duplicate rows** — dropped 4 exact duplicates.

I dropped `applicant_id` and `name` since they're just identifiers with no predictive value.

**Model:** Logistic Regression, a standard first choice for a classification baseline.
Categorical features were one-hot encoded, numeric features were scaled, all wrapped in a
single scikit-learn `Pipeline` so preprocessing never leaks information from the test set
into training.

**Result:** 69.2% accuracy on the held-out test set, versus 61.5% for a naive baseline that
always predicts the majority class. It's a modest improvement, not a dramatic one — which
is realistic and honest for a small (264-row), noisy dataset like this one.

## What I'd do differently with more time

- Try a couple of other model types (e.g. a decision tree or random forest) and compare —
  Logistic Regression assumes roughly linear relationships, which may not hold here.
- Look at which features the model actually weights most heavily, to sanity-check whether
  it's picking up something meaningful or just noise.
- `subdomain` has a lot of missingness (~32%); it might be worth investigating whether that
  missingness itself is meaningful (e.g. maybe people who don't fill in a subdomain are
  less engaged applicants generally) rather than just filling it in as "Unknown".
- With only 264 rows, results can shift noticeably depending on the train/test split. I'd
  want to try cross-validation (running the split multiple ways and averaging) to get a more
  stable accuracy estimate.

## Files

- `messy_dataset_baseline.ipynb` — the notebook, cleaning through evaluation
- `recruitment_engagement.csv` — the starter dataset (included for convenience; the notebook
  also pulls it live from the original starter repo)
