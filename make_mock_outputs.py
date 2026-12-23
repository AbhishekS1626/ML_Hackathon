"""Placeholder model outputs so Member 4 can build the dashboard straight away."""
from contract import load, validate, risk_label, TEST_MONTHS

df = load("data/processed.csv", "processed")
g = df.groupby(["district", "commodity"])
df["forecast_qty"] = g["distributed"].shift(1)
months = sorted(df["month"].unique())[-TEST_MONTHS:]
recent = df[df["month"].isin(months)].dropna(subset=["forecast_qty"]).copy()

f = recent.rename(columns={"distributed": "actual_qty"}).assign(model="MOCK")
validate(f, "forecast")[["district", "month", "commodity", "forecast_qty", "actual_qty", "model"]].to_csv("outputs/forecast.csv", index=False)

r = recent.assign(model="MOCK")
r["risk_level"] = [risk_label(s, q) for s, q in zip(r["available_stock"], r["forecast_qty"])]
r["prob_high"] = (r["risk_level"] == "High").astype(float)
validate(r, "risk")[["district", "month", "commodity", "risk_level", "prob_high", "model"]].to_csv("outputs/risk.csv", index=False)

c = df[["district"]].drop_duplicates().reset_index(drop=True)
c["cluster_id"] = c.index % 3
c["cluster_name"] = "MOCK group " + c["cluster_id"].astype(str)
validate(c, "clusters").to_csv("outputs/clusters.csv", index=False)
print("Mock forecast, risk and clusters written to outputs/")
