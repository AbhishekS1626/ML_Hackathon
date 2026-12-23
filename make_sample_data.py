"""Fake raw data with the real column names, for building before the download is ready."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
rows = []
for d in range(1, 13):
    base = rng.uniform(3000, 15000)
    for i, month in enumerate(pd.date_range("2019-01-01", "2023-08-01", freq="MS")):
        row = {"month": month.date(), "state_name": "Karnataka", "district_name": f"Sample District {d:02d}"}
        for grain, share in (("rice", 0.8), ("wheat", 0.2)):
            q = base * share * (1 + 0.08 * np.sin(2 * np.pi * i / 12)) * rng.normal(1, 0.08)
            row[f"total_{grain}_qty_allocated"] = round(q * 1.05, 2)
            row[f"total_{grain}_distributed_automated"] = round(q * 0.93, 2)
            row[f"total_{grain}_distributed_unautomated"] = round(q * 0.02, 2)
        rows.append(row)
pd.DataFrame(rows).to_csv("data/sample_raw.csv", index=False)
print("data/sample_raw.csv written (SYNTHETIC)")
