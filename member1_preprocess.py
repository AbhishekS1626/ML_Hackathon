"""Member 1, step 1: preprocessing for the food demand forecast.

Input : data/processed.csv          (made by prepare_data.py)
Output: data/member1_features.csv   (one row per district, commodity, month)
Run   : python member1_preprocess.py

Demand barely moves from month to month, so the model learns the CHANGE:
Target  : growth = distributed in month t / distributed in month t-1
Features: past months only, plus the allocation of month t (the government sets it before the month starts)
"""
import pandas as pd

from contract import KEYS, load, split_by_time

FEATURES = ["alloc_change", "trend_1", "trend_3", "trend_12", "used_share"]
MAX_FILL = 3        # fill at most 3 broken months in a row


def add_missing_months(g):
    """One row per month for one series, plus one extra row for next month (to forecast)."""
    calendar = pd.date_range(g["month"].min(), g["month"].max() + pd.DateOffset(months=1), freq="MS", name="month")
    return g.set_index("month")[["distributed", "allocated"]].reindex(calendar)


def find_broken_months(values):
    """True where a month is far from the median of the last 6 GOOD months.

    In Nov-Dec 2018, Aug-Oct 2019 and May 2020 most e-PoS records are missing, so the
    total looks almost empty. That is a gap in the records, not a real drop in demand.
    """
    good, broken = [], []
    for v in values:
        usual = pd.Series(good[-6:]).median() if len(good) >= 3 else None
        is_broken = usual is not None and (v < usual / 3 or v > 1.6 * usual)
        broken.append(is_broken)
        if pd.notna(v) and not is_broken:
            good.append(v)
    return broken


def build_series(g, next_alloc=None):
    """Features for one series. next_alloc: next month's allocation, if known. Default: same as this month."""
    df = add_missing_months(g)
    if next_alloc is not None:
        df.loc[df.index[-1], "allocated"] = next_alloc
    df["is_broken"] = find_broken_months(df["distributed"])

    # Cleaned copies, used only for features. Holes take the month before. Never look forward.
    # The real target is not changed, so the scores stay honest.
    bad = df["is_broken"] | df["distributed"].isna()
    demand = df["distributed"].mask(bad).ffill(limit=MAX_FILL)
    # In a broken month the allocation is unreliable too. Next month: assume it stays the same.
    alloc = df["allocated"].mask(bad & (df.index < df.index[-1])).ffill(limit=MAX_FILL)

    df["lag_1"] = demand.shift(1)
    df["alloc_change"] = alloc / alloc.shift(1)                          # 0.5 = allocation was halved
    df["trend_1"] = df["lag_1"] / demand.shift(2)
    df["trend_3"] = df["lag_1"] / demand.shift(1).rolling(3).mean()
    df["trend_12"] = df["lag_1"] / demand.shift(1).rolling(12).mean()
    df["used_share"] = df["lag_1"] / alloc.shift(1)                      # how much of the allocation was used
    df["growth"] = df["distributed"] / df["lag_1"]
    return df.reset_index()


def build_features(processed):
    """Return one table with a 'split' column: train, val, test or future."""
    df = pd.concat([build_series(g).assign(district=d, commodity=c)
                    for (d, c), g in processed.groupby(["district", "commodity"])], ignore_index=True)

    # Same cut-off months as the rest of the team
    _, val, test = split_by_time(processed)
    df["split"] = "train"
    df.loc[df["month"] >= val["month"].min(), "split"] = "val"
    df.loc[df["month"] >= test["month"].min(), "split"] = "test"
    df.loc[df["month"] > processed["month"].max(), "split"] = "future"

    no_history = df[FEATURES].isna().any(axis=1)                      # e.g. the first 12 months
    no_answer = df["distributed"].isna() & (df["split"] != "future")
    bad_lesson = df["is_broken"] & (df["split"] == "train")           # do not learn from broken records
    print(f"Broken months found: {df['is_broken'].sum()}   Empty months: {no_answer.sum()}")
    df = df[~(no_history | no_answer | bad_lesson)]
    return df[KEYS + ["split", "distributed", "lag_1", "growth", "is_broken"] + FEATURES].reset_index(drop=True)


if __name__ == "__main__":
    processed = load("data/processed.csv", "processed")
    print("Data source:", ", ".join(processed["data_source"].unique()))
    features = build_features(processed)
    features.to_csv("data/member1_features.csv", index=False)
    print(f"Rows: {len(processed)} in, {len(features)} out")
    print(features.groupby("split", sort=False)["month"].agg(["min", "max", "size"]).to_string())
    print("Saved data/member1_features.csv")