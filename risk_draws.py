"""Member 2, extra check: how much do the risk results depend on one random stock draw?

Input : data/processed.csv
Output: outputs/risk_draws.csv            (next month's risk level per district and draw, for Member 4)
        outputs/risk_draws_metrics.csv    (Random Forest against the simple rule, one row per draw)
Run   : python risk_draws.py

Stock is simulated, so each draw simulates it again with another seed.
Next month's level here is the rule: stock / last month's demand.
"""
import pandas as pd

from contract import load, risk_label, split_by_time
from prepare_data import simulate_stock
from risk import FEATURES, MODELS, build_table, rule, score

DRAWS = 200             # for next month's risk levels
MODEL_DRAWS = 40        # for the model comparison, which is slower because it trains every time

if __name__ == "__main__":
    processed = load("data/processed.csv", "processed")
    last_demand = processed.sort_values("month").groupby("district")["distributed"].last()

    levels, metrics = [], []
    for seed in range(DRAWS):
        drawn, next_month = simulate_stock(processed, seed)
        levels += [{"draw": seed, "district": r.district, "risk_level": risk_label(r.available_stock, last_demand[r.district])}
                   for r in next_month.itertuples()]
        if seed < MODEL_DRAWS:
            known, _ = build_table(drawn, next_month)
            train, val, test = split_by_time(known)
            seen = pd.concat([train, val])
            guess = MODELS["Random Forest"].fit(seen[FEATURES], seen["risk"]).predict(test[FEATURES])
            metrics.append({"draw": seed, "model_F1": score("", "", test["risk"], guess)["macro_F1"],
                            "rule_F1": score("", "", test["risk"], rule(test))["macro_F1"]})
    levels, metrics = pd.DataFrame(levels), pd.DataFrame(metrics)
    levels.to_csv("outputs/risk_draws.csv", index=False)
    metrics.to_csv("outputs/risk_draws_metrics.csv", index=False)

    counts = levels.groupby(["draw", "risk_level"]).size().unstack(fill_value=0)
    print(f"Districts at each level next month, over {DRAWS} draws:")
    print(counts.agg(["mean", "min", "max"]).round(1).to_string())
    gap = (metrics["model_F1"] - metrics["rule_F1"]).round(9)
    print(f"\nTest macro F1 over {MODEL_DRAWS} draws: Random Forest {metrics['model_F1'].mean():.3f}, "
          f"rule {metrics['rule_F1'].mean():.3f}")
    print(f"Random Forest better in {(gap > 0).sum()}, equal in {(gap == 0).sum()}, worse in {(gap < 0).sum()}")
