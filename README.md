# PMSM Permanent-Magnet Temperature Prediction

Regression model that estimates the permanent-magnet temperature (`pm`, °C) of a permanent-magnet synchronous motor from sensor readings available in operation: voltage, current, motor speed, coolant and ambient temperature. It is served through a Streamlit app, a Flask REST API and a CLI, all using the same inference pipeline.

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pmsm-temperature-prediction-dmtwdmtp9stfq6kyg84vh8.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Why it matters

Magnet temperature limits a motor's performance and protection, but it can't be measured reliably in a deployed motor. A model that estimates it from routine sensor readings replaces a sensor that can't be fitted.

## Results

Evaluated on **11 held-out motor sessions the model never saw** (trained on 43):

| Model | Test RMSE (°C) | Test MAE (°C) | Test R² |
|---|---|---|---|
| Mean baseline | 19.57 | 16.93 | -0.07 |
| Linear regression | 11.74 | 9.20 | 0.61 |
| Random forest | 13.21 | 10.36 | 0.51 |
| **Gradient boosting (tuned)** | **10.84** | **8.45** | **0.67** |

Selected model: `HistGradientBoostingRegressor` (`learning_rate=0.05`, `max_iter=200`). The committed `models/model.joblib` is the same pipeline refit on all 54 sessions, after the held-out split had served its purpose.

The average hides variation: RMSE per held-out session ranges from about 5 °C to 20 °C. The model is accurate on runs that resemble the training data and weaker on operating regimes it hasn't seen.

![Test error per held-out session](reports/figures/session_rmse.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The trained model and a sample extract are committed, so all three interfaces work straight after cloning:

```bash
# Batch scoring (CLI)
python predict.py --input data/sample/records.csv --output predictions.csv

# Interactive app: single and batch predictions
streamlit run app.py

# REST API on http://127.0.0.1:8000
python api.py
```

### API

`GET /health` is a liveness check. `POST /predict` accepts one record or a list and returns a `pm` prediction for each:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"u_q":50,"u_d":-10,"i_d":-50,"i_q":30,"motor_speed":2500,"coolant":25,"ambient":24}'
```

The app, API and CLI all score through the same `predict.predict`, so they return identical results.

## How it works

### Leakage-safe evaluation

Each `profile_id` is one measurement session, recorded as a dense time series in which consecutive rows are nearly identical. A random train/test split would put near-duplicate neighbours on both sides and report an inflated score. Holding out **whole sessions**, in both the test split (`GroupShuffleSplit`) and cross-validation (`GroupKFold`), measures performance on a motor run the model hasn't seen.

This changes which model wins. The random forest fits the training rows almost perfectly but does worse than linear regression on unseen sessions.

### Pipeline

1. **EDA:** distributions, missing-value pattern, session structure ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb))
2. **Preprocessing:** drop rows with no `profile_id`, which can't be grouped, then split by session. Imputation and scaling sit inside the model pipeline and are fit on training data only.
3. **Model comparison:** Ridge, Lasso, random forest and histogram gradient boosting under grouped cross-validation, with a light grid search on the winner
4. **Feature engineering check:** current and voltage magnitudes and electrical power lowered the single held-out RMSE (10.84 → 10.56) but did not improve grouped cross-validation, so they were left out rather than selected on one holdout
5. **Evaluation and interpretation:** residual diagnostics, per-session errors, permutation importance cross-checked against linear coefficients

### What drives the prediction

Ambient temperature, d-axis voltage, coolant temperature and motor speed contribute most, and the directions make physical sense: hotter surroundings, faster operation and warmer coolant go with a hotter magnet. No single sensor dominates.

![Permutation importance](reports/figures/permutation_importance.png)

## Data

- Source: the `electric_motor_temperature` table of the provided `Regression.db` SQLite database. The same measurement campaign is public as the Kaggle [Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature) dataset.
- 1,048,575 rows over 54 sessions (the extract is capped at Excel's row limit; the source table has ~1.33M).
- Features: `u_q`, `u_d`, `i_d`, `i_q`, `motor_speed`, `coolant`, `ambient`. Target: `pm`. `profile_id` is the grouping key, not a feature.
- About 6.4% of rows have a missing value, in two linked blocks (`u_d` + `motor_speed`, and `i_q` + `profile_id`).

The raw dataset (~100 MB) is not tracked in git. To retrain, recreate it from the source database:

```bash
python scripts/export_raw.py --db path/to/Regression.db
python train.py               # trains, reports held-out metrics, saves models/model.joblib
```

The reported numbers reproduce only from that extract. The public Kaggle release has more rows, extra columns and none of the missing-value blocks, so a model retrained on it will score differently.

## Project structure

```
src/                 data prep, features, model, evaluation modules
train.py             train, report held-out metrics, save the model
predict.py           CLI batch scoring (shared inference function)
api.py               Flask REST API
app.py               Streamlit app
scripts/export_raw.py  export raw data from the SQLite source
models/              trained model artifact
data/sample/         small extract for out-of-the-box predictions
notebooks/           EDA through interpretation, numbered by stage
reports/figures/     evaluation figures
tests/               pytest suite
```

## Testing

```bash
pytest    # 15 tests: pipeline, CLI predictions, API, data export
```

## Limitations

- **Small number of sessions.** With 54 sessions, a couple of unusual held-out runs move the headline RMSE noticeably, so read it together with the per-session spread.
- **Unseen operating regimes.** Errors are largest on sessions unlike anything in training. More varied driving cycles would help more than a different model.
- **No temporal features.** Each row is predicted on its own. Lagged or smoothed readings from the session history are the obvious next experiment, since magnet temperature responds slowly.

## License

[MIT](LICENSE)
