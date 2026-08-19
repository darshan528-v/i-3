"""Train and evaluate a regression model for monthly sales forecasting."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["time_index", "month_sin", "month_cos"]


def load_and_clean_data(path: str | Path) -> pd.DataFrame:
    """Load monthly observations, normalize dates, and interpolate missing sales."""
    data = pd.read_csv(path, parse_dates=["date"])
    required = {"date", "sales"}
    if not required.issubset(data.columns):
        raise ValueError("Dataset must contain date and sales columns")

    data = data[["date", "sales"]].copy()
    data["sales"] = pd.to_numeric(data["sales"], errors="coerce")
    data = data.sort_values("date").drop_duplicates("date")
    data = data.set_index("date").asfreq("MS")
    data["sales"] = data["sales"].interpolate(limit_direction="both")
    if data["sales"].isna().any():
        raise ValueError("Sales data must contain at least one numeric observation")
    return data.reset_index()


def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add trend and seasonal features used by the regression model."""
    result = data.copy()
    result["time_index"] = range(len(result))
    month = result["date"].dt.month
    angle = 2 * math.pi * month / 12
    result["month_sin"] = angle.map(math.sin)
    result["month_cos"] = angle.map(math.cos)
    return result


def train_and_evaluate(data: pd.DataFrame, test_size: int = 6) -> tuple[LinearRegression, pd.DataFrame, dict[str, float]]:
    """Use a chronological holdout to evaluate a trend-plus-seasonality model."""
    if len(data) <= test_size:
        raise ValueError("Dataset must have more rows than the test window")
    features = add_time_features(data)
    split = len(features) - test_size
    model = LinearRegression().fit(features.loc[: split - 1, FEATURES], features.loc[: split - 1, "sales"])
    predictions = model.predict(features.loc[split:, FEATURES])
    actual = features.loc[split:, "sales"]
    evaluation = features.loc[split:, ["date", "sales"]].copy()
    evaluation["prediction"] = predictions
    metrics = {
        "mae": float(mean_absolute_error(actual, predictions)),
        "rmse": float(mean_squared_error(actual, predictions) ** 0.5),
        "mape": float((abs((actual - predictions) / actual).mean()) * 100),
        "r2": float(r2_score(actual, predictions)),
    }
    return model, evaluation, metrics


def forecast_future(model: LinearRegression, data: pd.DataFrame, periods: int) -> pd.DataFrame:
    """Forecast the requested number of months after the final observed date."""
    last_date = data["date"].max()
    future = pd.DataFrame({"date": pd.date_range(last_date + pd.offsets.MonthBegin(), periods=periods, freq="MS")})
    future["time_index"] = range(len(data), len(data) + periods)
    month = future["date"].dt.month
    angle = 2 * math.pi * month / 12
    future["month_sin"] = angle.map(math.sin)
    future["month_cos"] = angle.map(math.cos)
    future["forecast"] = model.predict(future[FEATURES])
    return future


def save_plot(history: pd.DataFrame, evaluation: pd.DataFrame, future: pd.DataFrame, path: str | Path) -> None:
    """Save a readable chart of history, holdout predictions, and future forecasts."""
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.plot(history["date"], history["sales"], label="Historical sales", color="#245b68", linewidth=2)
    axis.plot(evaluation["date"], evaluation["prediction"], label="Test predictions", color="#d97706", linestyle="--", linewidth=2)
    axis.plot(future["date"], future["forecast"], label="Future forecast", color="#b42318", linestyle=":", linewidth=2.5)
    axis.axvline(evaluation["date"].min(), color="#64748b", linestyle="--", alpha=0.7, label="Test split")
    axis.set(title="Monthly Sales Forecast", xlabel="Date", ylabel="Sales units")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/historical_sales.csv", help="CSV with date and sales columns")
    parser.add_argument("--months", type=int, default=6, help="Months to forecast")
    parser.add_argument("--output", default="outputs/forecast.png", help="Chart output path")
    args = parser.parse_args()

    history = load_and_clean_data(args.data)
    model, evaluation, metrics = train_and_evaluate(history)
    future = forecast_future(model, history, args.months)
    save_plot(history, evaluation, future, args.output)

    print(f"Clean observations: {len(history)}")
    print("Evaluation metrics:")
    for name, value in metrics.items():
        suffix = "%" if name == "mape" else ""
        print(f"  {name.upper():<5} {value:.2f}{suffix}")
    print("\nForecast:")
    print(future[["date", "forecast"]].to_string(index=False, formatters={"forecast": "{:.1f}".format}))
    print(f"\nSaved chart to {args.output}")


if __name__ == "__main__":
    main()
