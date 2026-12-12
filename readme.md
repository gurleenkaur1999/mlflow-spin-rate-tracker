# MLflow Spin Rate Tracker

Predicting the expected spin rate of MLB four-seam fastballs. The goal is to flag pitches that spin far more than expected, which is a possible sign of "sticky stuff" (foreign substances banned by MLB in 2021).

This project follows the architecture in the *Moneyball 2.0* chapter of Databricks' **Big Book of Machine Learning Use Cases (3rd ed.)**: API ingestion → Delta Lake (bronze/silver/gold) → MLflow tracking and registry → streaming scoring → dashboard. It's built with open-source tools so it runs on a laptop.

> **Status:** in progress. Steps 1–3 (data, split, experiment tracking and baselines) are complete. See [LEARNING_PLAN.md](LEARNING_PLAN.md) for the roadmap.

---

## The idea

Spin rate is measured on every pitch by MLB's Statcast (Hawk-Eye cameras). A model learns what spin is **normal** for a fastball, given its speed, release extension, vertical movement and the pitcher's handedness. Then:

```
residual = actual spin − predicted spin
```

A large positive residual means the pitch spun more than its physical profile explains. In a live game, that's the signal an opposing coach could use to justify asking the umpire to check a pitcher.

This is **anomaly detection using regression**, the same pattern used in fraud detection: model "normal", then flag large surprises.

## Data

| | |
|---|---|
| Source | MLB Statcast via [Baseball Savant](https://baseballsavant.mlb.com), using [`pybaseball`](https://github.com/jldbc/pybaseball) |
| Range | April 1–15, 2023 (batch pull) |
| Filter | Four-seam fastballs only (`pitch_type == "FF"`) |
| Rows after cleaning | 19,459 pitches |
| Target | `release_spin_rate` (rpm) |
| Features | `release_speed`, `release_extension`, `pfx_z`, `p_throws` (one-hot encoded) |

Data is MLB's property and is used here for non-commercial learning purposes only.

## Key decisions

**1. Only four-seam fastballs.** Each pitch type has a very different normal spin rate. A curveball at 2,600 rpm is normal, while a fastball at 2,600 rpm is unusual. Mixing pitch types would mostly teach the model to recognize pitch type and would hide real anomalies. Fastballs are also the pitch the 2021 sticky-stuff rule affected most, and the most common pitch.

**2. Train/test split grouped by pitcher.** Each pitcher has a personal spin "fingerprint". A random split would put the same pitcher in both train and test, which lets a model memorize pitchers (data leakage) and overstates how well it would do on a pitcher it has never seen. I used `GroupShuffleSplit` so that every pitcher appears in only one set.
- For linear regression the difference was small: random split MAE 120.4 vs. group split MAE 119.3. A linear model has no pitcher ID and only four coefficients, so it can't memorize individuals. I kept the group split because it matches real use, and it will matter for more flexible models.
- Because whole pitchers are moved, the test set is 21.5% of pitches rather than exactly 20%.

**3. Two baselines.**
- **No-skill floor:** `DummyRegressor` always predicts the training mean. It checks whether the features help at all.
- **Baseline model:** `LinearRegression`. It's the simple, explainable model every later model has to beat.

**4. Metrics.** MAE is in rpm, which is easy to explain to a coach. R² shows how much of the variation in spin the features explain.

**5. Reproducibility.** Every run logs 12 params to MLflow: data dates, pitch type, split method, test size, random seed, features, target and row counts. Settings are defined once as constants and used both in the code and in the log, so the record can't drift from what actually ran.

## Results so far

Test set: unseen pitchers (group split).

| Model | Role | MAE (rpm) ↓ | R² ↑ |
|---|---|---|---|
| DummyRegressor (mean) | No-skill floor | 130.68 | −0.04 |
| LinearRegression | Baseline | **119.30** | **0.12** |

**What this means:** linear regression is only **8.7% better** than guessing the average, and it explains about **12%** of the variation in spin. Physical pitch measurements say little about spin rate. Spin is driven mainly by pitcher-specific factors such as grip, wrist and finger mechanics, which a model can't know for a pitcher it has never seen.

For the sticky-stuff goal, this means "expected spin" is still rough (±119 rpm). The next steps test whether non-linear models, a different feature set or pitcher history can tighten it.

## Experiment tracking (MLflow)

All runs are in the `spin_rate_model` experiment.

| Logged as | What |
|---|---|
| Params | model type, split method, test size, random seed, features, target, train/test rows, date range, pitch type |
| Metrics | `mae`, `r2` |
| Tags | `role` (`baseline_model`, `no_skill_floor`) |
| Artifacts | the trained model (MLflow sklearn format) |

## How to run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python code.py                                     # pulls data, trains, logs to MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db  # open http://127.0.0.1:5000
```

The first run downloads two weeks of Statcast data, which takes a few minutes.

## Roadmap

- [x] Batch data pull from the Statcast API
- [x] Leakage-safe split, MLflow tracking, baselines
- [ ] Model comparison: Random Forest, Gradient Boosting, cross-validation
- [ ] MLflow Model Registry (`@champion` alias)
- [ ] Sticky-stuff anomaly detector (residuals)
- [ ] API resilience: retries, backoff, caching
- [ ] JSON → tables (flatten, explode, normalize)
- [ ] Delta Lake bronze / silver / gold with MERGE and time travel
- [ ] Streaming pipeline with checkpoints (mini Auto Loader)
- [ ] Dashboard

## Tech stack

Python · pandas · scikit-learn · MLflow · pybaseball. Coming in later steps: Delta Lake (`deltalake`) · Streamlit / Power BI
