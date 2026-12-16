# MLflow Spin Rate Tracker

An end-to-end ML project that learns the **expected spin rate** of MLB four-seam fastballs and flags pitchers whose spin is far above what their pitch profile explains, a possible sign of "sticky stuff" (foreign substances banned by MLB in 2021).

It follows the architecture of the *Moneyball 2.0* chapter in Databricks' **Big Book of Machine Learning Use Cases (3rd ed.)**: API ingestion → Delta Lake bronze/silver/gold → MLflow tracking, registry and serving → dashboard. It uses open-source tools (`deltalake`, MLflow, Streamlit), so it runs on a laptop.

> Results are statistical patterns, not evidence of rule-breaking by any individual.

![Streamlit dashboard: headline numbers and the top-10 ranking of unusual fastball spin](docs/dashboard.png)

---

## Architecture

```mermaid
flowchart LR
    A[Statcast API<br/>pybaseball + cache] --> B[(Bronze<br/>raw pitches, all types)]
    B --> C[(Silver<br/>clean fastballs,<br/>1 row per pitch, MERGE)]
    C --> D[Train + track<br/>MLflow experiments]
    D --> E[Model Registry<br/>spin_rate_model@champion]
    E --> F[(Gold<br/>pitcher × day summary)]
    C --> F
    F --> G[Streamlit dashboard]
    E --> H[REST endpoint<br/>mlflow models serve]
    I[MLB Stats API<br/>fetch.py: retries + backoff] --> J[JSON → star schema<br/>transform.py]
```

| Layer | Grain | Rows | Script |
|---|---|---|---|
| Bronze | One raw pitch (all pitch types, 120 columns) | 60,736 | `delta_bronze.py` |
| Silver | One clean four-seam fastball | 19,459 | `delta_silver.py` |
| Gold | One pitcher on one day | 1,399 | `delta_gold.py` |

Two deployment patterns are covered: **batch scoring** (the gold table) and **online serving** (a REST endpoint).

## The idea

A regression model learns what spin is **normal** for a fastball, given its speed, release extension and the pitcher's throwing hand. Then:

```
residual = actual spin − predicted spin
z        = residual ÷ std(residuals)
flagged  = z > 3
```

A large positive residual means a pitch spun more than its physical profile explains. This is **anomaly detection using regression**, the same pattern used in fraud detection: model "normal", then flag large surprises.

## Data

| | |
|---|---|
| Source | MLB Statcast via [Baseball Savant](https://baseballsavant.mlb.com), using [`pybaseball`](https://github.com/jldbc/pybaseball) |
| Range | April 1–15, 2023 |
| Filter | Four-seam fastballs only (`pitch_type == "FF"`) |
| Rows after cleaning | 19,459 pitches |
| Target | `release_spin_rate` (rpm) |
| Final features | `release_speed`, `release_extension`, `p_throws` (one-hot → `p_throws_R`) |

Data is MLB's property and is used here for non-commercial learning purposes only.

## Key decisions

**1. Only four-seam fastballs.** Each pitch type has a very different normal spin. A curveball at 2,600 rpm is normal; a fastball at 2,600 rpm is unusual. Mixing pitch types would mostly teach the model to recognize pitch type and hide real anomalies.

**2. Train/test split grouped by pitcher.** Each pitcher has a personal spin "fingerprint". A random split puts the same pitcher in both sets, so a model can memorize pitchers (data leakage). `GroupShuffleSplit` keeps every pitcher in one set only.
- Linear regression barely changed (random MAE 120.4 vs. group 119.3): with no pitcher ID and few coefficients, it can't memorize individuals.
- Random Forest (`max_depth=8`) looked 2.3% better on the leaky split (115.5 vs. 118.2), because it can learn feature combinations that act like a fingerprint.

**3. Model choice: linear regression.**

| Model (group split) | train MAE | test MAE | Gap | test R² |
|---|---|---|---|---|
| DummyRegressor (mean) | 128.13 | 130.68 | 2.6 | −0.04 |
| LinearRegression | 123.95 | 119.30 | −4.7 | 0.12 |
| Random Forest, `max_depth=None` | 49.61 | 131.44 | **81.8** | −0.06 |
| Random Forest, `max_depth=8` | 114.51 | **118.21** | 3.7 | 0.14 |

- Unlimited-depth Random Forest **overfit**: train MAE 50, test MAE worse than the mean baseline. Limiting depth closed the gap from 82 to 3.7.
- The best Random Forest beat linear by only 1.1 rpm (within split noise). Linear is tiny (an intercept plus three coefficients), fast, explainable, and can't memorize pitchers, which matters for a detector. Simpler wins ties.
- All models hit a ceiling (~14% of variance explained): the limit is the information in the features, not the algorithm.

**4. Drop `pfx_z` (vertical movement).** `pfx_z` is *caused by* spin. Sticky stuff raises spin **and** `pfx_z` together, so a model using it would treat the extra spin as "expected" and hide the suspicious pitch. Dropping it cost 1.6 rpm (MAE 119.30 → 120.92). **The best predictor isn't always the best detector.**

**5. Final model refit on all data.** The model was selected on the group split, then refit on 100% of the pitches (`train_final.py`) and registered as v2. Its expected error is the held-out test MAE (~121 rpm).

**6. Rank pitchers by a pitch-weighted average residual, with a minimum sample.** Averaging daily averages would let a 2-pitch day count as much as a 19-pitch day; weighting by pitches gives every pitch one vote. A 25-pitch minimum removes small-sample flukes.

## Results

**Final model (v2, `@champion`):**
```
spin ≈ 846.0 + 15.78 × speed − 9.49 × extension + 15.46 × right_handed
```
Physical measurements explain only ~10–12% of spin variation. Spin depends mostly on pitcher-specific factors (grip, wrist and finger mechanics) that no feature captures.

**Detector** (all 19,459 fastballs scored by v2, residual std ≈ 158 rpm, so a flag means ~+472 rpm or more):
- **8 pitches flagged** (z > 3, about 0.04%). Flags cluster on a few pitchers: Alexis Díaz (3) and Tanner Scott (2).
- Top pitchers by average residual (minimum 25 pitches):

| Pitcher | Pitches | Flagged | Avg residual (rpm) |
|---|---|---|---|
| Alexis Díaz | 46 | 3 | +384 |
| Jason Adam | 29 | 0 | +332 |
| Tanner Scott | 34 | 2 | +321 |
| Chris Stratton | 63 | 0 | +321 |
| Ryan Helsley | 61 | 0 | +305 |

- With v1 (trained on 80% of the data), the same detector flagged 13 pitches; refitting on all data shifted the expected spin slightly, and the same pitchers stay on top.
- The daily view shows these pitchers are high on **every** day: a steady pattern consistent with naturally high-spin arms. Sticky stuff would more likely show as a sudden jump against a pitcher's own normal, which this model (no pitcher identity) can't separate. **Next improvement:** compare each pitch with the pitcher's own baseline.

## MLflow

| Part | What's in this project |
|---|---|
| **Tracking** | Experiment `spin_rate_model`: params (dates, pitch type, split, seed, features, row counts), metrics (`train_mae`, `test_mae`, `test_r2`), tags (`role`) |
| **Models** | Models logged with an `input_example`, so v2 has a **signature**: 3 required double inputs. Wrong columns are rejected. |
| **Registry** | `spin_rate_model` v1 (80% of data) and v2 (100%). The `@champion` alias is moved in code (`promote.py`); rollback = move it back. Every consumer loads `models:/spin_rate_model@champion`, so promotion needs no code changes. |
| **Serving** | `mlflow models serve` exposes `@champion` as a REST endpoint. A good request returns `200 {"predictions": [...]}`; a wrong column returns `400`. |

## Other data-engineering pieces

- **API client** (`fetch.py`): retries 429/5xx with exponential backoff, fails fast on other errors, never returns silently on failure.
- **Caching:** `pybaseball` cache cuts a repeat 2-week pull from ~45 s to under a second.
- **JSON → tables** (`transform.py`): flattens the MLB schedule JSON (`json_normalize` with `record_path`/`meta`), builds a games fact table and a teams dimension (role-playing: home and away), and validates joins with unique-key and row-count checks.
- **Delta Lake:** overwrite (idempotent), time travel, schema enforcement (`schema_test.py` shows a bad write being rejected), schema evolution, and **MERGE** upserts on a composite key (`game_pk`, `at_bat_number`, `pitch_number`). `delta_silver.py` includes a MERGE demonstration that upserts 3 corrected pitches and 2 synthetic test rows, then restores the clean data as a new version (the demo stays in the table history).

## How to run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db

python code.py            # experiments: baselines, model comparison, feature test
python train_final.py     # final model on all data → registers the next version
python promote.py         # moves @champion to that version (edit the number inside)

python delta_bronze.py    # Statcast → bronze
python delta_silver.py    # bronze → silver (+ MERGE demo)
python delta_gold.py      # silver + @champion → gold (pitcher × day)
streamlit run dashboard.py          # http://127.0.0.1:8501

mlflow ui                           # http://127.0.0.1:5000
mlflow models serve -m "models:/spin_rate_model@champion" -p 5001 --env-manager local
python serve_client.py              # sends a good and a bad request to the endpoint
```

The first Statcast pull downloads two weeks of data and takes a few minutes; later runs use the cache.

**Production path:** package the served model with `mlflow models build-docker` (or a managed service such as Databricks Model Serving), add authentication and monitoring, and schedule the bronze → silver → gold jobs.

## Roadmap

- [x] Statcast batch pull, leakage-safe split, MLflow tracking, baselines
- [x] Model comparison (overfitting, leakage) and feature test (`pfx_z`)
- [x] Model Registry, alias promotion and rollback, signature
- [x] Sticky-stuff detector (residuals, z-scores, per-pitcher ranking)
- [x] API client with retries/backoff, caching, JSON → star schema
- [x] Delta Lake bronze / silver / gold with MERGE, time travel and schema enforcement
- [x] Online serving (REST) and a Streamlit dashboard on gold
- [ ] Streaming pipeline with checkpoints (producer → landing folder → consumer), tested on a live feed
- [ ] Detector v2: compare each pitch with the pitcher's own baseline
- [ ] Packaging (`src/` layout, `pyproject.toml`)

## Tech stack

Python · pandas · scikit-learn · MLflow · Delta Lake (`deltalake`) · Streamlit · pybaseball · requests

## Learning notes

[CONCEPTS.md](CONCEPTS.md) explains every concept used here in plain language, and [LEARNING_PLAN.md](LEARNING_PLAN.md) tracks the steps.
