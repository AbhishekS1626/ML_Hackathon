"""Looks at data/raw.csv for one state. Changes nothing. Run: python check_raw.py"""
import pandas as pd

STATE = "Karnataka"
KEY = ["district_name", "month"]
SHOW = ["total_rice_alloc", "total_fortified_rice_alloc", "total_wheat_alloc", "total_coarse_grain_alloc",
        "total_rice_dist_epos", "total_rice_dist_non_epos", "total_fortified_rice_dist_epos",
        "total_wheat_dist_epos", "total_coarse_grain_dist_epos", "total_dist_epos_all"]

raw = pd.read_csv("data/raw.csv")
k = raw[raw["state_name"].str.strip().str.lower() == STATE.lower()].copy()
k["month"] = pd.to_datetime(k["month"])
k["year"] = k["month"].dt.year

print("1. ROWS PER DISTRICT-MONTH (count of rows: how many district-months)")
size = k.groupby(KEY).size()
print(size.value_counts().to_string())
print("Rows that are exact copies (ignoring id):", int(k.duplicated([c for c in k.columns if c != "id"]).sum()))
print("District-months with 2+ rows, by year:")
print(size[size > 1].reset_index()["month"].dt.year.value_counts().sort_index().to_string())

print("\n2. EXAMPLES OF REPEATED ROWS")
repeated = k[k.duplicated(KEY, keep=False)].sort_values(KEY)
for month in sorted(repeated["month"].unique())[::12]:
    print(repeated[repeated["month"] == month].head(4)[["id"] + KEY + SHOW].T.to_string(), "\n")

print("3. TOTALS PER YEAR")
print(k.groupby("year")[SHOW].sum().round(0).T.to_string())

print("\n4. MONTHS PER YEAR AND SHARE OF ZERO RICE GIVEN OUT")
rice = k["total_rice_dist_epos"] + k["total_rice_dist_non_epos"] + k["total_fortified_rice_dist_epos"]
print(pd.DataFrame({"months": k.groupby("year")["month"].nunique(),
                    "rows": k.groupby("year").size(),
                    "zero_rice_pct": (100 * rice.eq(0)).groupby(k["year"]).mean().round(1)}).to_string())

print("\n5. DISTRICT NAMES")
print(sorted(k["district_name"].unique()))