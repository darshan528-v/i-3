# Predictive Analytics Using Historical Data

A complete, reproducible monthly sales forecasting example using a regression model with trend and seasonal features.

## What it does

- Loads a historical CSV and validates its required columns.
- Converts dates to a regular monthly timeline and interpolates missing sales values.
- Builds trend, sine, and cosine month features.
- Trains a `LinearRegression` model using the earliest observations.
- Evaluates the final six months with MAE, RMSE, MAPE, and R2.
- Forecasts future months and saves a chart comparing history, predictions, and forecasts.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.forecasting
```

The chart is written to `outputs/forecast.png`. Use another dataset with:

```powershell
python -m src.forecasting --data path\to\your.csv --months 12 --output outputs\my-forecast.png
```

Your CSV must have `date` and `sales` columns. Keep the date values monthly and let the script handle blank sales values.

## Test it

```powershell
pytest -q
```

## Interpretation

MAE and RMSE are errors in sales units; lower is better. MAPE is the average percentage error; lower is better. R2 measures how much variation the model explains, but it should be interpreted with the time-based holdout metrics rather than used alone.
