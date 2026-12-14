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
- For Random Forest (`max_depth=8`) the leaky split did inflate the result: random split MAE 115.5 vs. group split MAE 118.2, which looks 2.3% better than it really is. RF can learn feature combinations that act like a pitcher's fingerprint, and linear regression can't. Reporting the random-split number would have overstated how the model does on new pitchers. (The two runs have different test sets, so part of the gap may be chance.)
- Because whole pitchers are moved, the test set is 21.5% of pitches rather than exactly 20%.

**3a. Model choice: linear regression over Random Forest.**

| Model (group split) | train MAE | test MAE | Gap | test R² |
|---|---|---|---|---|
| DummyRegressor | 128.13 | 130.68 | 2.6 | −0.04 |
| LinearRegression | 123.95 | 119.30 | −4.7 | 0.12 |
| Random Forest, `max_depth=None` | 49.61 | 131.44 | **81.8** | −0.06 |
| Random Forest, `max_depth=8` | 114.51 | **118.21** | 3.7 | 0.14 |

- **Unlimited-depth Random Forest overfit badly.** Its train MAE was 50, but its test MAE was worse than the mean baseline. It memorized training pitchers. Limiting depth to 8 closed the gap from 82 to 3.7.
- **The best Random Forest beat linear by only 1.1 rpm (0.9%)**, which is within the noise seen from changing the split. Linear is smaller and faster to score in real time, easy to explain to a coach, and needs no extra trust settings to load. Simpler wins ties.
- **The models hit a ceiling.** A flexible model that captures non-linear patterns and interactions still explains only ~14% of spin variation. The limit is the information in the features, not the algorithm. So further improvement has to come from features, not more models.

**2b. Feature choice: drop `pfx_z` (vertical movement).**

`pfx_z` is the only feature that is *caused by* spin: backspin creates "rise". Sticky stuff raises spin **and** `pfx_z` together. A model that sees the extra rise learns that the extra spin is "expected", so the residual stays small and the suspicious pitch hides. Speed, extension and handedness come *before* spin and aren't affected by sticky stuff.

| Linear regression | Features | test MAE | test R² |
|---|---|---|---|
| With `pfx_z` | 4 | 119.30 | 0.123 |
| Without `pfx_z` | 3 | 120.92 | 0.104 |

Removing it cost only 1.6 rpm (about the size of split noise). `pfx_z` supplied ~15% of what the model explains, and the other three features carry the rest. **For a detector, I use only information the cheating can't change**, so the final model drops `pfx_z`. The best predictor isn't always the best detector.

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

## Sticky-stuff detector (`detect.py`)

`detect.py` loads `spin_rate_model@champion` from the registry, scores all 19,459 fastballs and flags pitches that spin far more than expected.

```
residual = actual spin − predicted spin
z        = residual ÷ std(residuals)        (std = 157.8 rpm)
flagged  = z > 3                            (a residual above ~+475 rpm)
```

**Results**
- **13 pitches flagged (0.07%).** A perfect bell curve would predict ~26. The residuals have a lighter upper tail than a normal distribution, so the 3-std rule is a guide, not a law.
- Flags cluster on a few pitchers: Alexis Díaz (4) and Tanner Scott (3).

**Per pitcher** (minimum 25 fastballs; ranked by average residual):

| Pitcher | Pitches | Flagged | Avg residual (rpm) | Flag rate |
|---|---|---|---|---|
| Alexis Díaz | 46 | 4 | +392 | 8.7% |
| Jason Adam | 29 | 1 | +338 | 3.4% |
| Ryan Helsley | 61 | 0 | +328 | 0% |
| Chris Stratton | 63 | 1 | +327 | 1.6% |
| Tanner Scott | 34 | 3 | +322 | 8.8% |

**Decisions and findings**
- **Minimum sample size: 25 pitches.** With no minimum, a pitcher with a single pitch ranked first. A 50-pitch minimum removed most relievers, including the two most-flagged pitchers. 25 keeps relievers while dropping 1–4-pitch flukes.
- **Rank by average residual, not flag count.** Pitch-level flags are rare, so several pitchers who are far above expected (e.g. Helsley, +328 on average) have zero flags.
- **The detector mostly finds natural high spin, not cheating.** For the top pitchers, *every* pitch spun above expected. That is a steady pattern, consistent with naturally high-spin arms. Sticky stuff would show up as a sudden jump against the pitcher's own normal. The model has no pitcher identity, so it can't separate the two. (The data is from April 2023, two years after MLB's 2021 enforcement.)
- **Next improvement:** compare each pitch with that pitcher's own baseline, so that only sudden jumps are flagged.

These are statistical patterns, not evidence of rule-breaking by any individual.

## Experiment tracking (MLflow)

All runs are in the `spin_rate_model` experiment.

| Logged as | What |
|---|---|
| Params | model type, split method, test size, random seed, features, target, train/test rows, date range, pitch type |
| Params (Random Forest) | `n_estimators`, `max_depth` |
| Metrics | `train_mae`, `test_mae`, `test_r2` (named split first, matching MLflow autolog's `training_` style) |
| Tags | `role` (`baseline_model`, `no_skill_floor`, `candidate_model`, `leakage_test`) |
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
- [x] Model comparison: Random Forest depth (overfitting) and random vs. group split (leakage)
- [x] Feature test: with vs. without `pfx_z` → final model is linear regression without `pfx_z`
- [x] MLflow Model Registry (`spin_rate_model@champion`, loaded by name in `predict.py`)
- [x] Sticky-stuff anomaly detector (residuals, z-scores, per-pitcher rates)
- [ ] Detector v2: compare each pitch with the pitcher's own baseline
- [ ] API resilience: retries, backoff, caching
- [ ] JSON → tables (flatten, explode, normalize)
- [ ] Delta Lake bronze / silver / gold with MERGE and time travel
- [ ] Streaming pipeline with checkpoints (mini Auto Loader)
- [ ] Dashboard

## Tech stack

Python · pandas · scikit-learn · MLflow · pybaseball. Coming in later steps: Delta Lake (`deltalake`) · Streamlit / Power BI
