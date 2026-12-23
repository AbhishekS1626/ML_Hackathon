"""Member 1, step 2: train, compare and save the food demand forecast.

Input : data/member1_features.csv     (made by member1_preprocess.py)
Output: outputs/forecast.csv          (for Member 4)
        outputs/forecast_metrics.csv, outputs/forecast_plot.html
        models/forecast.joblib
Run   : python forecast.py

Every method predicts growth. Forecast = last month x growth.
"""
import os

import joblib
import pandas as pd
import plotly.express as px
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from contract import SCHEMAS, validate
from member1_preprocess import FEATURES

BASELINE = "Baseline: same as last month"
RULE = "Rule: last month x allocation change"
LEARN_MONTHS = 12       # learn from the latest 12 months only: older ones are full of COVID changes

# name -> (model, the features it uses). Huber is a straight line that ignores rare wild months.
MODELS = {
    "Huber, allocation change only": (make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000)), ["alloc_change"]),
    "Huber, all features": (make_pipeline(StandardScaler(), HuberRegressor(max_iter=1000)), FEATURES),
    "Random Forest": (RandomForestRegressor(300, min_samples_leaf=5, random_state=42), FEATURES),
    "Gradient Boosting": (GradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, random_state=42), FEATURES),
}


def fit(name, rows):
    start = rows["month"].max() - pd.DateOffset(months=LEARN_MONTHS - 1)
    rows = rows[(rows["month"] >= start) & ~rows["is_broken"]]
    model, columns = MODELS[name]
    return model.fit(rows[columns], rows["growth"])


def forecast(name, model, rows):
    return rows["lag_1"] * model.predict(rows[MODELS[name][1]])


def score(name, exam, actual, guess):
    return {"model": name, "exam": exam,
            "MAE": mean_absolute_error(actual, guess),
            "RMSE": root_mean_squared_error(actual, guess),
            "R2": r2_score(actual, guess)}


def simple_scores(exam, rows):
    """Two guesses without any machine learning. A model is only useful if it beats these."""
    return [score(BASELINE, exam, rows["distributed"], rows["lag_1"]),
            score(RULE, exam, rows["distributed"], rows["lag_1"] * rows["alloc_change"])]


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    data = pd.read_csv("data/member1_features.csv", parse_dates=["month"])
    train, val, test, future = (data[data["split"] == s] for s in ("train", "val", "test", "future"))

    # 1. Practice exam (val): try every model, keep the one with the lowest MAE
    val_scores = [score(name, "val", val["distributed"], forecast(name, fit(name, train), val)) for name in MODELS]
    best = min(val_scores, key=lambda s: s["MAE"])["model"]

    # 2. Final exam (test): only the winner
    test_guess = forecast(best, fit(best, pd.concat([train, val])), test)
    metrics = pd.DataFrame([
        *simple_scores("val", val), *val_scores,
        *simple_scores("test", test),
        score(best, "test", test["distributed"], test_guess)])
    metrics.to_csv("outputs/forecast_metrics.csv", index=False)

    # 3. Learn from all known months, save, and forecast next month
    final = fit(best, pd.concat([train, val, test]))
    joblib.dump({"name": best, "features": MODELS[best][1], "model": final}, "models/forecast.joblib")
    out = pd.concat([test.assign(forecast_qty=test_guess),
                     future.assign(forecast_qty=forecast(best, final, future))])
    out = out.rename(columns={"distributed": "actual_qty"}).assign(model=best)
    out["forecast_qty"] = out["forecast_qty"].round(2)
    validate(out, "forecast")[SCHEMAS["forecast"]].to_csv("outputs/forecast.csv", index=False)

    # 4. Picture: dots close to the line are good guesses
    tested = out.dropna(subset=["actual_qty"])
    fig = px.scatter(tested, x="actual_qty", y="forecast_qty", hover_data=["district", "month"],
                     title="Test months: forecast against actual (tonnes)")
    top = tested["actual_qty"].max()
    fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line_dash="dash")
    fig.write_html("outputs/forecast_plot.html")

    print(metrics.round(3).to_string(index=False))
    print("\nChosen model:", best)
    print(f"Saved outputs/forecast.csv: {len(test)} test rows, {len(future)} forecasts for {future['month'].iloc[0]:%b %Y}")