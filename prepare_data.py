"""Raw India Data Portal CSV -> data/processed.csv
Usage: python prepare_data.py data/raw.csv --state Karnataka"""
import argparse
import numpy as np
import pandas as pd
from contract import validate
from member1_preprocess import find_broken_months

COMMODITY = "total_grain"     # rice + fortified rice + wheat + coarse grain
START = "2018-01-01"          # 2017 is left out: its numbers are on a different scale
NEEDED = ["month", "state_name", "district_name", "total_alloc", "total_dist_epos", "total_dist_epos_all"]


def tidy(raw, state):
    missing = [c for c in NEEDED if c not in raw.columns]
    if missing:
        raise ValueError(f"Raw file is missing columns: {missing}")
    df = raw[raw["state_name"].astype(str).str.strip().str.lower() == state.lower()].copy()
    if df.empty:
        raise ValueError(f"No rows for '{state}'. States found: {sorted(raw['state_name'].dropna().unique())}")
    df["month"] = pd.to_datetime(df["month"]).dt.to_period("M").dt.to_timestamp()
    df = df[df["month"] >= START]
    blank = df["district_name"].isna()
    print(f"Dropped {blank.sum()} rows with no district name "
          f"({df.loc[blank, 'total_dist_epos_all'].sum():,.0f} of {df['total_dist_epos_all'].sum():,.0f} tonnes)")
    df = df[~blank].copy()
    df["district"] = df["district_name"].str.strip().str.title()

    # A district-month can have several rows: one with e-PoS and one without, or one per city zone.
    # They hold different food, so distributed is added up.
    keys = ["district", "month"]
    distributed = df.groupby(keys)["total_dist_epos_all"].sum()
    # Allocation is repeated on the non-e-PoS row, so adding every row would count it twice.
    # Use the e-PoS rows. If a month has none, use its largest row.
    allocated = df[df["total_dist_epos"] > 0].groupby(keys)["total_alloc"].sum()
    allocated = allocated.reindex(distributed.index).fillna(df.groupby(keys)["total_alloc"].max())

    out = pd.DataFrame({"allocated": allocated, "distributed": distributed}).reset_index()
    out.insert(2, "commodity", COMMODITY)
    print(f"Joined {len(df)} rows into {len(out)} district-months")
    before = len(out)
    out = out[out["distributed"] > 0]
    print(f"Dropped {before - len(out)} district-months where nothing was given out")
    yearly = out.groupby(out["month"].dt.year).agg(
        districts=("district", "nunique"), months=("month", "nunique"),
        distributed=("distributed", "sum"), allocated=("allocated", "sum"),
        smallest=("distributed", "min"), typical=("distributed", "median"), largest=("distributed", "max"))
    print(yearly.round(0).astype(int).to_string())
    return out.sort_values(["district", "month"]).reset_index(drop=True)


def drop_broken_months(df):
    """Remove months where most e-PoS records are missing, so no member learns from them."""
    broken = df.groupby(["district", "commodity"])["distributed"].transform(find_broken_months).astype(bool)
    print(f"Dropped {broken.sum()} district-months with broken records")
    return df[~broken].reset_index(drop=True)


def simulate_stock(df, seed=42):
    """SIMULATED stock. Replenishment uses only the previous month's demand, so no future leakage.

    Returns the data with stock added, and a second table with the opening stock of next month.
    """
    rng = np.random.default_rng(seed)
    result, next_month = [], []
    for (district, commodity), g in df.groupby(["district", "commodity"], sort=False):
        g = g.copy()
        closing, previous = 0.0, g["allocated"].iloc[0]
        available = []
        for demand in g["distributed"]:
            available.append(closing + max(0.0, previous * rng.normal(1.12, 0.18) - closing))
            closing, previous = max(0.0, available[-1] - demand), demand
        g["available_stock"] = np.round(available, 2)
        result.append(g)
        stock = closing + max(0.0, previous * rng.normal(1.12, 0.18) - closing)
        next_month.append({"district": district, "month": g["month"].max() + pd.DateOffset(months=1),
                           "commodity": commodity, "available_stock": round(stock, 2)})
    return pd.concat(result, ignore_index=True), pd.DataFrame(next_month)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw")
    p.add_argument("--state", default="Karnataka")
    p.add_argument("--sample", action="store_true", help="mark output as synthetic test data")
    a = p.parse_args()
    out, next_month = simulate_stock(drop_broken_months(tidy(pd.read_csv(a.raw), a.state)))
    out["data_source"] = "SYNTHETIC SAMPLE" if a.sample else "India Data Portal (Annavitran)"
    out["stock_source"] = "simulated"
    validate(out, "processed").to_csv("data/processed.csv", index=False)
    next_month.assign(stock_source="simulated").to_csv("data/next_month_stock.csv", index=False)
    print(f"data/processed.csv: {len(out)} rows, {out['district'].nunique()} districts, "
          f"{out['month'].min():%Y-%m} to {out['month'].max():%Y-%m}")