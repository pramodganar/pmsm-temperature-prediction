# PMSM Permanent-Magnet Temperature Prediction

A regression model that estimates the permanent-magnet temperature (`pm`, °C) of a permanent-magnet synchronous motor. It only uses readings you can get while the motor is running: voltage, current, motor speed, coolant and ambient temperature. You can use it through a Streamlit app, a Flask REST API or a CLI, and all three go through the same inference code.

[![tests](https://github.com/pramodganar/pmsm-temperature-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/pramodganar/pmsm-temperature-prediction/actions/workflows/tests.yml)
[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pmsm-temperature-prediction-dmtwdmtp9stfq6kyg84vh8.streamlit.app/)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## Why this is useful

Magnet temperature limits how hard a motor can be pushed and when its protection has to kick in, but you can't measure it reliably in a motor that's out in the field. If you can estimate it from sensors the motor already has, you don't need the sensor you can't fit.

## Results

I trained on 43 motor sessions and tested on 11 sessions the model never saw:

| Model | Test RMSE (°C) | Test MAE (°C) | Test R² |
|---|---|---|---|
| Mean baseline | 19.57 | 16.93 | -0.07 |
| Linear regression | 11.74 | 9.20 | 0.61 |
| Random forest | 13.21 | 10.36 | 0.51 |
| Gradient boosting (tuned) | **10.84** | **8.45** | **0.67** |

The model I kept is `HistGradientBoostingRegressor` (`learning_rate=0.05`, `max_iter=200`). Once the held-out split had given me an honest estimate, I refit the same pipeline on all 54 sessions, and that's the `models/model.joblib` in the repo.

The single RMSE number hides a lot. Per session it ranges from about 5 °C to 20 °C. The model does well on runs that look like the training data and worse on operating conditions it hasn't seen.

![Test error per held-out session](reports/figures/session_rmse.png)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The trained model and a small sample of the data are in the repo, so all three ways of running it work right after cloning:

```bash
# Batch scoring (CLI)
python predict.py --input data/sample/records.csv --output predictions.csv

# Interactive app: single and batch predictions
streamlit run app.py

# REST API on http://127.0.0.1:8000
python api.py
```

### API

`GET /health` tells you the service is up. `POST /predict` takes one record or a list and returns a `pm` prediction for each:

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"u_q":50,"u_d":-10,"i_d":-50,"i_q":30,"motor_speed":2500,"coolant":25,"ambient":24}'
```

The app, the API and the CLI all call the same `predict.predict`, so they give the same answer for the same input.

## How it works

### Why I split by session

Each `profile_id` is one measurement session, recorded as a dense time series where one row is almost identical to the next. If you split rows at random, near-duplicate neighbours end up in both train and test, and the score comes out far better than it should. So I hold out whole sessions, both for the test split (`GroupShuffleSplit`) and in cross-validation (`GroupKFold`). That way the test score is about a motor run the model hasn't seen.

It changes which model wins, too. The random forest fits the training rows almost perfectly, but on unseen sessions it does worse than plain linear regression.

### Steps

1. EDA: distributions, the missing-value pattern and how sessions are structured ([notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)).
2. Preprocessing: I drop rows without a `profile_id`, since they can't be grouped, then split by session. Imputation and scaling live inside the model pipeline and only ever see training data.
3. Model comparison: Ridge, Lasso, random forest and histogram gradient boosting under grouped cross-validation, then a light grid search on the best one.
4. Feature engineering check: current and voltage magnitudes and electrical power brought the single held-out RMSE down (10.84 → 10.56), but they didn't help in grouped cross-validation. I left them out rather than pick features off one holdout.
5. Evaluation and interpretation: residual plots, errors per session, and permutation importance checked against the linear model's coefficients.

### What drives the prediction

Ambient temperature, d-axis voltage, coolant temperature and motor speed matter most, and they push in the directions you'd expect physically: hotter surroundings, faster running and warmer coolant all mean a hotter magnet. No one sensor dominates.

![Permutation importance](reports/figures/permutation_importance.png)

## Data

- The data comes from the `electric_motor_temperature` table in the provided `Regression.db` SQLite database. The same measurement campaign is public on Kaggle as [Electric Motor Temperature](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature).
- 1,048,575 rows over 54 sessions. The extract stops at Excel's row limit; the source table has ~1.33M.
- Features: `u_q`, `u_d`, `i_d`, `i_q`, `motor_speed`, `coolant`, `ambient`. Target: `pm`. `profile_id` is only used for grouping, not as a feature.
- About 6.4% of rows have a missing value, and they come in two linked blocks (`u_d` + `motor_speed`, and `i_q` + `profile_id`).

The raw data (~100 MB) isn't in git. To retrain, rebuild it from the source database:

```bash
python scripts/export_raw.py --db path/to/Regression.db
python train.py               # trains, reports held-out metrics, saves models/model.joblib
```

You'll only get the same numbers from that extract. The Kaggle release has more rows, extra columns and none of the missing-value blocks, so a model trained on it will score differently.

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
pytest    # 15 tests: pipeline, CLI predictions, API, data export; CI runs them on every push
```

## Limitations

There are only 54 sessions, so a couple of unusual held-out runs can move the headline RMSE quite a bit. Read it together with the per-session spread.

Errors are biggest on sessions that look nothing like the training data. More varied driving cycles would probably help more than a different model.

Every row is predicted on its own, with no history. Magnet temperature changes slowly, so lagged or smoothed readings from earlier in the session are the obvious thing to try next.

## License

[MIT](LICENSE)
