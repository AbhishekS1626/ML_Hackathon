"""Member 2, extra check: how much do the risk results depend on one random stock draw?

Input : data/processed.csv
Output: outputs/risk_draws.csv            (next month's risk level per district and draw, for Member 4)
        outputs/risk_draws_metrics.csv    (mean and standard deviation of the test scores over all draws)
Run   : python risk_draws.py

Stock is simulated, so each draw simulates it again with another seed.
Next month's level here is the rule: stock / last month's demand.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from contract import load, risk_label, split_by_time
from prepare_data import simulate_stock
from risk import FEATURES, MODELS, RULE, build_table, rule, score

DRAWS = 200
MODEL = "Random Forest"


def one_draw(seed):
    processed = load("data/processed.csv", "processed")
    last_demand = processed.sort_values("month").groupby("district")["distributed"].last()
    drawn, next_month = simulate_stock(processed, seed)
    levels = [{"draw": seed, "district": r.district, "risk_level": risk_label(r.available_stock, last_demand[r.district])}
              for r in next_month.itertuples()]
    known, _ = build_table(drawn, next_month)
    train, val, test = split_by_time(known)
    seen = pd.concat([train, val])
    guess = MODELS[MODEL].fit(seen[FEATURES], seen["risk"]).predict(test[FEATURES])
    return levels, [score(MODEL, seed, test["risk"], guess), score(RULE, seed, test["risk"], rule(test))]


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(one_draw, range(DRAWS)))
    levels = pd.DataFrame([row for r in results for row in r[0]])
    scores = pd.DataFrame([row for r in results for row in r[1]]).rename(columns={"exam": "draw"})
    levels.to_csv("outputs/risk_draws.csv", index=False)
    summary = (scores.melt(["model", "draw"], var_name="measure").groupby(["model", "measure"])["value"]
               .agg(["mean", "std"]).reset_index())
    summary.to_csv("outputs/risk_draws_metrics.csv", index=False)

    counts = levels.groupby(["draw", "risk_level"]).size().unstack(fill_value=0)
    print(f"Districts at each level next month, over {DRAWS} draws:")
    print(counts.agg(["mean", "std", "min", "max"]).round(1).to_string())
    print(f"\nTest scores over {DRAWS} draws:")
    print(summary.round(3).to_string(index=False))
    f1 = scores.pivot(index="draw", columns="model", values="macro_F1")
    gap = (f1[MODEL] - f1[RULE]).round(9)
    print(f"\n{MODEL} better in {(gap > 0).sum()}, equal in {(gap == 0).sum()}, worse in {(gap < 0).sum()}")
