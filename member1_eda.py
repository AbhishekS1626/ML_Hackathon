"""Member 1: look at the data and write down what we see.

Input : data/processed.csv
Output: outputs/member1_eda.html (four charts), and facts printed on screen
Run   : python member1_eda.py
"""
import os

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from contract import load
from member1_preprocess import build_series

os.makedirs("outputs", exist_ok=True)
df = load("data/processed.csv", "processed")
series = pd.concat([build_series(g).assign(district=d) for d, g in df.groupby("district")], ignore_index=True)
series = series[series["month"] <= df["month"].max()]
good = series[~series["is_broken"] & series["distributed"].notna()].copy()
good["change"] = 100 * (good["growth"] - 1)                       # % change from the last good month
recent = good[good["month"] >= "2021-06-01"]

print("1. SIZE")
print(f"{len(df)} rows, {df['district'].nunique()} districts, {df['month'].min():%b %Y} to {df['month'].max():%b %Y}")
print("Empty cells:", int(df.isna().sum().sum()), "| Repeated rows:", int(df.duplicated(["district", "month"]).sum()))

print("\n2. MONTHS WITH PROBLEMS (number of districts out of 30)")
problems = pd.DataFrame({"no_record": series["distributed"].isna().groupby(series["month"]).sum(),
                         "broken_record": series.groupby("month")["is_broken"].sum()})
problems = problems[problems.sum(axis=1) > 0]
problems.index = problems.index.strftime("%b %Y")
print(problems.to_string())

print("\n3. DISTRICT SIZE, tonnes per month since June 2021")
size = recent.groupby("district")["distributed"].median().sort_values()
print(f"Smallest: {size.index[0]} {size.iloc[0]:,.0f} | Middle: {size.median():,.0f} | "
      f"Largest: {size.index[-1]} {size.iloc[-1]:,.0f}")

print("\n4. HOW STEADY IS DEMAND?")
print(f"Typical month-to-month change since June 2021: {recent['change'].abs().median():.1f}%")
print("Biggest changes since June 2021:")
top = recent.loc[recent["change"].abs().nlargest(5).index]
top = top.assign(allocation_change=100 * (top["alloc_change"] - 1), month=top["month"].dt.strftime("%b %Y"))
print(top[["district", "month", "change", "allocation_change"]].round(1).to_string(index=False))

print("\n5. SHARE OF ALLOCATION GIVEN OUT (%)")
yearly = good.groupby(good["month"].dt.year)[["distributed", "allocated"]].sum()
print((100 * yearly["distributed"] / yearly["allocated"]).round(1).to_string())

fig = make_subplots(rows=2, cols=2, vertical_spacing=0.16, subplot_titles=(
    "All districts: food given out (red = gaps in the records)", "District size since June 2021",
    "Allocation change and demand change since June 2021", "Ballari: allocation and food given out"))
total = series.groupby("month")["distributed"].sum()
bad = total.index.strftime("%b %Y").isin(problems.index[problems.sum(axis=1) >= 5])
fig.add_bar(x=total.index, y=total, marker_color=["#c0392b" if b else "#2f6f9f" for b in bad], row=1, col=1)
fig.add_bar(x=size, y=size.index, orientation="h", marker_color="#2f6f9f", row=1, col=2)
fig.add_scatter(x=100 * (recent["alloc_change"] - 1), y=recent["change"], mode="markers", text=recent["district"],
                marker=dict(color="#2f6f9f", opacity=0.5), row=2, col=1)
ballari = good[good["district"] == "Ballari"]
fig.add_scatter(x=ballari["month"], y=ballari["allocated"], name="Allocated", line_color="#d9822b", row=2, col=2)
fig.add_scatter(x=ballari["month"], y=ballari["distributed"], name="Given out", line_color="#2f6f9f", row=2, col=2)
fig.update_yaxes(title_text="Tonnes", row=1, col=1)
fig.update_xaxes(title_text="Tonnes per month", row=1, col=2)
fig.update_yaxes(tickfont_size=9, dtick=1, row=1, col=2)
fig.update_xaxes(title_text="Allocation change (%)", row=2, col=1)
fig.update_yaxes(title_text="Demand change (%)", row=2, col=1)
fig.update_yaxes(title_text="Tonnes", rangemode="tozero", row=2, col=2)
fig.update_traces(showlegend=False, row=1, col=1)
fig.update_traces(showlegend=False, row=1, col=2)
fig.update_traces(showlegend=False, row=2, col=1)
fig.update_layout(height=1000, template="plotly_white", title="Member 1: what the data looks like",
                  legend=dict(x=0.98, y=0.02, xanchor="right", yanchor="bottom"))
fig.write_html("outputs/member1_eda.html")
print("\nSaved outputs/member1_eda.html")