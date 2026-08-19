from pathlib import Path

from src.forecasting import forecast_future, load_and_clean_data, train_and_evaluate


DATA_PATH = Path(__file__).parents[1] / "data" / "historical_sales.csv"


def test_cleaning_interpolates_missing_sales() -> None:
    data = load_and_clean_data(DATA_PATH)
    assert len(data) == 36
    assert data["sales"].isna().sum() == 0


def test_chronological_evaluation_returns_metrics() -> None:
    data = load_and_clean_data(DATA_PATH)
    model, evaluation, metrics = train_and_evaluate(data, test_size=6)
    assert len(evaluation) == 6
    assert set(metrics) == {"mae", "rmse", "mape", "r2"}
    assert all(value == value for value in metrics.values())
    assert model.coef_.shape == (3,)


def test_future_forecast_has_requested_months() -> None:
    data = load_and_clean_data(DATA_PATH)
    model, _, _ = train_and_evaluate(data)
    future = forecast_future(model, data, periods=4)
    assert len(future) == 4
    assert future["date"].is_monotonic_increasing
    assert future["forecast"].notna().all()
