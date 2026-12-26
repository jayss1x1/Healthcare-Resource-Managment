"""Explainable time-series forecasting with Ridge, Random Forest and seasonal baseline."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES = ["time_index", "weekday_sin", "weekday_cos", "lag_1", "lag_7", "rolling_7"]
MODEL_NAMES = ["Ridge Regression", "Random Forest"]


def _features(series: pd.Series) -> pd.DataFrame:
    y = series.astype(float).reset_index(drop=True)
    n = len(y)
    frame = pd.DataFrame({"time_index": np.arange(n, dtype=float)})
    weekdays = np.arange(n) % 7
    frame["weekday_sin"] = np.sin(2 * np.pi * weekdays / 7)
    frame["weekday_cos"] = np.cos(2 * np.pi * weekdays / 7)
    frame["lag_1"] = y.shift(1)
    frame["lag_7"] = y.shift(7)
    frame["rolling_7"] = y.shift(1).rolling(7, min_periods=3).mean()
    return frame


def _new_model(name: str):
    if name == "Ridge Regression":
        return Ridge(alpha=2.0)
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=160, max_depth=8, min_samples_leaf=2,
                                     random_state=42, n_jobs=-1)
    raise ValueError(f"Unknown forecasting model: {name}")


def _fit_model(values: pd.Series, model_name: str):
    y = values.astype(float).reset_index(drop=True)
    X = _features(y)
    valid = X.notna().all(axis=1)
    if valid.sum() < 14:
        raise ValueError("At least 14 usable daily observations are needed.")
    model = _new_model(model_name)
    model.fit(X.loc[valid, FEATURES], y.loc[valid])
    return model


def _next_features(history):
    idx = len(history)
    weekday = idx % 7
    return pd.DataFrame([{
        "time_index": float(idx),
        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),
        "lag_1": history[-1],
        "lag_7": history[-7] if len(history) >= 7 else history[-1],
        "rolling_7": float(np.mean(history[-7:])),
    }])[FEATURES]


def evaluate_department(group: pd.DataFrame, test_days: int = 30) -> dict:
    """Chronological walk-forward evaluation with one fit per model.

    Each model is trained only on the training window. During the test window,
    lag features are updated with the previously observed day, but the model is
    not needlessly refitted every day. This preserves time ordering and greatly
    reduces evaluation time compared with retraining on every test observation.
    """
    group = group.sort_values("Date")
    y = group["Occupied Beds"].astype(float).reset_index(drop=True)
    if len(y) < 60:
        return {"Test days": 0, "Ridge MAE": np.nan, "Ridge RMSE": np.nan,
                "Random Forest MAE": np.nan, "Random Forest RMSE": np.nan,
                "Seasonal Naive MAE": np.nan, "Seasonal Naive RMSE": np.nan,
                "Best ML model": "Not enough data"}

    split = max(30, len(y) - test_days)
    train = y.iloc[:split].reset_index(drop=True)
    actual = y.iloc[split:].reset_index(drop=True)
    predictions = {}

    # Fit each ML model once; update only the lag history as test observations arrive.
    for name in MODEL_NAMES:
        model = _fit_model(train, name)
        history = train.tolist()
        model_predictions = []
        for observed in actual:
            pred = max(0.0, float(model.predict(_next_features(history))[0]))
            model_predictions.append(pred)
            history.append(float(observed))
        predictions[name] = model_predictions

    baseline = [float(y.iloc[split + i - 7]) for i in range(len(actual))]
    result = {"Test days": len(actual)}
    for label, values in [("Ridge", predictions["Ridge Regression"]),
                          ("Random Forest", predictions["Random Forest"]),
                          ("Seasonal Naive", baseline)]:
        result[f"{label} MAE"] = float(mean_absolute_error(actual, values))
        result[f"{label} RMSE"] = float(np.sqrt(mean_squared_error(actual, values)))
    ml_scores = {"Ridge Regression": result["Ridge MAE"],
                 "Random Forest": result["Random Forest MAE"]}
    result["Best ML model"] = min(ml_scores, key=ml_scores.get)
    return result


def evaluate_all(data: pd.DataFrame, departments) -> pd.DataFrame:
    rows = []
    for dept in departments:
        rows.append({"Department": dept, **evaluate_department(data[data["Department"] == dept])})
    return pd.DataFrame(rows)


def select_best_model(evaluation: pd.DataFrame) -> str:
    """Choose the ML model with the lowest mean department MAE."""
    if evaluation.empty or evaluation["Test days"].eq(0).all():
        return "Ridge Regression"
    means = {"Ridge Regression": evaluation["Ridge MAE"].mean(),
             "Random Forest": evaluation["Random Forest MAE"].mean()}
    return min(means, key=means.get)


def forecast_department(group: pd.DataFrame, horizon: int = 7,
                         model_name: str = "Ridge Regression") -> pd.DataFrame:
    group = group.sort_values("Date")
    y = group["Occupied Beds"].astype(float).reset_index(drop=True)
    model = _fit_model(y, model_name)
    history = y.tolist()
    last_date = pd.to_datetime(group["Date"].max())
    capacity = int(group["Available Beds"].iloc[-1])
    rows = []
    for step in range(1, horizon + 1):
        pred = max(0.0, float(model.predict(_next_features(history))[0]))
        rows.append({"Date": last_date + pd.Timedelta(days=step),
                     "Predicted Occupied Beds": pred, "Existing Capacity": capacity})
        history.append(pred)
    return pd.DataFrame(rows)


def build_forecast(data: pd.DataFrame, departments, horizon: int, target_rate: float,
                   model_name: str = "Ridge Regression") -> pd.DataFrame:
    if not 0 < target_rate <= 1:
        raise ValueError("Target occupancy must be between 0 and 1.")
    pieces = []
    for dept in departments:
        group = data[data["Department"] == dept].sort_values("Date")
        if group.empty:
            continue
        fc = forecast_department(group, horizon, model_name)
        fc["Department"] = dept
        fc["Recommended Beds"] = np.ceil(fc["Predicted Occupied Beds"] / target_rate).astype(int)
        fc["Shortage / Surplus"] = fc["Existing Capacity"] - fc["Recommended Beds"]
        fc["Status"] = np.where(fc["Recommended Beds"] > fc["Existing Capacity"], "Potential shortage",
                                np.where(fc["Recommended Beds"] < fc["Existing Capacity"], "Capacity surplus",
                                         "At recommended capacity"))
        pieces.append(fc)
    if not pieces:
        return pd.DataFrame(columns=["Date", "Department", "Predicted Occupied Beds", "Existing Capacity",
                                     "Recommended Beds", "Shortage / Surplus", "Status"])
    return pd.concat(pieces, ignore_index=True)[["Date", "Department", "Predicted Occupied Beds",
        "Existing Capacity", "Recommended Beds", "Shortage / Surplus", "Status"]]
