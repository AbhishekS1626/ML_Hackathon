"""Member 2: classify shortage risk (High / Medium / Low) for each district and month.

Input : data/processed.csv, data/next_month_stock.csv     (made by prepare_data.py)
Output: outputs/risk.csv                                  (for Member 4)
        outputs/risk_metrics.csv, outputs/risk_report.csv, outputs/risk_confusion.csv
        models/risk.joblib
Run   : python risk.py

Label   : risk_label(available_stock, distributed) from contract.py, known only AFTER the month
Features: facts known at the START of the month. 'distributed' of the same month is never a feature.
"""
import os

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from contract import KEYS, RISK_LEVELS, SCHEMAS, load, risk_label, split_by_time, validate

FEATURES = ["cover_guess", "alloc_change", "trend_1", "trend_3", "used_share"]
RULE = "Rule: stock / last month's demand"

# "balanced" makes each level count the same, even if one is rarer
MODELS = {
    "Always the most common level": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=42),
}


def build_features(g):
    """Features for one district. The calendar is filled first, so 'last month' is really last month."""
    g = g.set_index("month")[["distributed", "allocated", "available_stock"]].asfreq("MS")
    demand = g["distributed"].ffill(limit=3)        # a missing month takes the month before it
    alloc = g["allocated"].ffill(limit=3)           # next month: assume the allocation stays the same
    g["last_demand"] = demand.shift(1)
    g["cover_guess"] = g["available_stock"] / g["last_demand"]
    g["alloc_change"] = alloc / alloc.shift(1)
    g["trend_1"] = g["last_demand"] / demand.shift(2)
    g["trend_3"] = g["last_demand"] / demand.shift(1).rolling(3).mean()
    g["used_share"] = g["last_demand"] / alloc.shift(1)
    return g.reset_index()


def build_table(processed, next_month):
    """Return the known months with their true risk level, and the next month to classify."""
    rows = pd.concat([processed, next_month])
    data = pd.concat([build_features(g).assign(district=d, commodity=c)
                      for (d, c), g in rows.groupby(["district", "commodity"])], ignore_index=True)
    data = data.dropna(subset=FEATURES)
    future = data[data["month"] > processed["month"].max()]
    known = data.dropna(subset=["distributed"]).copy()
    known["risk"] = [risk_label(s, d) for s, d in zip(known["available_stock"], known["distributed"])]
    return known, future


def score(name, exam, true, guess):
    return {"model": name, "exam": exam,
            "accuracy": accuracy_score(true, guess),
            "macro_F1": f1_score(true, guess, labels=RISK_LEVELS, average="macro", zero_division=0),
            "high_precision": classification_report(true, guess, labels=RISK_LEVELS, output_dict=True,
                                                    zero_division=0)["High"]["precision"],
            "high_recall": recall_score(true, guess, labels=["High"], average="macro", zero_division=0)}


def rule(rows):
    return [risk_label(s, d) for s, d in zip(rows["available_stock"], rows["last_demand"])]


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    processed = load("data/processed.csv", "processed")
    next_month = pd.read_csv("data/next_month_stock.csv", parse_dates=["month"])
    known, future = build_table(processed, next_month)
    train, val, test = split_by_time(known)
    print("How common is each level (%):",
          (100 * known["risk"].value_counts(normalize=True)).round(0).astype(int).to_dict())

    # 1. Practice exam (val): keep the model with the best macro F1 (all three levels count the same)
    val_scores = [score(name, "val", val["risk"], m.fit(train[FEATURES], train["risk"]).predict(val[FEATURES]))
                  for name, m in MODELS.items()]
    best = max(val_scores, key=lambda s: s["macro_F1"])["model"]

    # 2. Final exam (test): only the winner
    seen = pd.concat([train, val])
    model = MODELS[best].fit(seen[FEATURES], seen["risk"])
    test_guess = model.predict(test[FEATURES])
    test_prob = model.predict_proba(test[FEATURES])[:, list(model.classes_).index("High")]
    metrics = pd.DataFrame([score(RULE, "val", val["risk"], rule(val)), *val_scores,
                            score(RULE, "test", test["risk"], rule(test)),
                            score(best, "test", test["risk"], test_guess)])
    metrics.to_csv("outputs/risk_metrics.csv", index=False)
    report = pd.DataFrame(classification_report(test["risk"], test_guess, labels=RISK_LEVELS, output_dict=True,
                                                zero_division=0)).T.loc[RISK_LEVELS]
    report.to_csv("outputs/risk_report.csv", index_label="risk_level")
    confusion = pd.DataFrame(confusion_matrix(test["risk"], test_guess, labels=RISK_LEVELS),
                             index=[f"Really {x}" for x in RISK_LEVELS], columns=[f"Said {x}" for x in RISK_LEVELS])
    confusion.to_csv("outputs/risk_confusion.csv", index_label="truth")

    # 3. Learn from all known months, save, and classify next month
    model = MODELS[best].fit(known[FEATURES], known["risk"])
    joblib.dump({"name": best, "features": FEATURES, "model": model}, "models/risk.joblib")
    out = pd.concat([test.assign(risk_level=test_guess, prob_high=test_prob),
                     future.assign(risk_level=model.predict(future[FEATURES]),
                                   prob_high=model.predict_proba(future[FEATURES])[:, list(model.classes_).index("High")])])
    out = out.assign(model=best, prob_high=out["prob_high"].round(3))
    validate(out, "risk")[SCHEMAS["risk"]].to_csv("outputs/risk.csv", index=False)

    print("\n" + metrics.round(3).to_string(index=False))
    print("\nChosen model:", best, "\n")
    print(report.round(2).to_string(), "\n")
    print(confusion.to_string())
    print(f"\nSaved outputs/risk.csv: {len(test)} test rows, {len(future)} rows for {future['month'].iloc[0]:%b %Y}")
    print("Next month:", out[out["month"] == future["month"].iloc[0]]["risk_level"].value_counts().to_dict())