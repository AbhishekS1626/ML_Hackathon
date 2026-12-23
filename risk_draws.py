"""Member 2, extra check: how much do the risk results depend on one random stock draw?

Input : data/processed.csv, data/next_month_stock.csv, outputs/forecast.csv, outputs/risk.csv, outputs/risk_confusion.csv
Output: outputs/risk_draws.csv            (next month's risk level per district and draw, for Member 4)
        outputs/risk_draws_metrics.csv    (mean and standard deviation of the test scores over all draws)
        outputs/risk_plot.html            (four charts)
Run   : python risk_draws.py

Stock is simulated, so each draw simulates it again with another seed.
Next month's level here is the rule: stock / last month's demand.
"""
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from contract import KEYS, RISK_LEVELS, load, risk_label, split_by_time
from prepare_data import simulate_stock
from risk import FEATURES, MODELS, RULE, build_table, rule, score

DRAWS = 200
MODEL = "Random Forest"
COLOURS = {"High": "#b3392c", "Medium": "#c0812b", "Low": "#2f7d64"}      # same as app.py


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


def draw_charts(high_counts, summary):
    risk = load("outputs/risk.csv", "risk")
    stock = pd.read_csv("data/next_month_stock.csv", parse_dates=["month"])
    now = (load("outputs/forecast.csv", "forecast").drop(columns="model").merge(risk, on=KEYS)
           .merge(stock, on=KEYS))                                        # only next month has a row in all three
    now["cover"] = now["available_stock"] / now["forecast_qty"]
    now = now.sort_values("cover", ascending=False)                       # plotly draws from the bottom up
    confusion = pd.read_csv("outputs/risk_confusion.csv", index_col="truth")
    this_draw = int((now["risk_level"] == "High").sum())
    month = f"{now['month'].iloc[0]:%B %Y}"

    fig = make_subplots(rows=3, cols=2, specs=[[{"rowspan": 3}, {}], [None, {}], [None, {}]], column_widths=[0.5, 0.5],
                        horizontal_spacing=0.14, vertical_spacing=0.13, subplot_titles=(
        f"Stock / forecast demand, {month} (dashed: 1.0 and 1.2 limits)", "Test months: true level against the model's answer",
        f"Test score over {DRAWS} stock draws (mean ± standard deviation)",
        f"Number of High districts in {month}, over {DRAWS} stock draws"))

    for level in RISK_LEVELS:
        rows = now[now["risk_level"] == level]
        fig.add_bar(x=rows["cover"], y=rows["district"], orientation="h", name=f"{level} risk", marker_color=COLOURS[level],
                    hovertemplate="%{y}: %{x:.2f}<extra>" + level + " risk</extra>", row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=now["district"], dtick=1, tickfont_size=11, row=1, col=1)
    for limit in (1.0, 1.2):
        fig.add_vline(x=limit, line=dict(color="#1c2723", width=1, dash="dash"), row=1, col=1)

    fig.add_heatmap(z=confusion.values, x=confusion.columns, y=confusion.index, showscale=False, texttemplate="%{z}",
                    colorscale=[[0, "#ffffff"], [1, "#a9d3c4"]], xgap=2, ygap=2,
                    hovertemplate="%{y}, %{x}: %{z}<extra></extra>", row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=2)

    names = {"macro_F1": "Macro F1", "accuracy": "Accuracy", "high_precision": "Precision, High", "high_recall": "Recall, High"}
    for model, colour, symbol in [(MODEL, "#1f5c4a", "circle"), (RULE, "#c0812b", "diamond")]:
        rows = summary[summary["model"] == model].set_index("measure").loc[list(names)]
        fig.add_scatter(x=list(names.values()), y=rows["mean"], error_y=dict(array=rows["std"], thickness=1.5), mode="markers",
                        name=model, marker=dict(color=colour, symbol=symbol, size=10), legend="legend2", offsetgroup=model,
                        hovertemplate="%{x}: %{y:.3f}<extra>" + model + "</extra>", row=2, col=2)
    fig.update_yaxes(title_text="Score (axis starts at 0.9)", range=[0.9, 1.015], row=2, col=2)

    tally = high_counts.value_counts().sort_index()
    fig.add_bar(x=tally.index, y=tally, marker_color="#8a9691", showlegend=False,
                hovertemplate="%{x} High districts: %{y} draws<extra></extra>", row=3, col=2)
    fig.add_vline(x=this_draw, line=dict(color=COLOURS["High"], width=2, dash="dash"),
                  annotation_text=f"Shown in the app: {this_draw}", annotation_position="top left", row=3, col=2)
    fig.update_xaxes(title_text="Districts at High risk", dtick=1, row=3, col=2)
    fig.update_yaxes(title_text="Draws", row=3, col=2)

    fig.update_layout(height=1050, template="plotly_white", bargap=0.2, scattermode="group", scattergap=0.7,
                      margin=dict(t=130),
                      title="Shortage risk. Stock is SIMULATED, so these are not real shortages",
                      legend=dict(orientation="h", x=0, y=1.03, yanchor="bottom"),
                      legend2=dict(orientation="h", x=0.57, y=0.335, yanchor="top"))
    fig.write_html("outputs/risk_plot.html")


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
    draw_charts(counts["High"], summary)
    print("\nSaved outputs/risk_plot.html")
    print(f"\n{MODEL} better in {(gap > 0).sum()}, equal in {(gap == 0).sum()}, worse in {(gap < 0).sum()}")
