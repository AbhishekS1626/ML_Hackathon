"""Member 4: the priority rule used by the dashboard."""
from contract import RISK_LEVELS

SAFE_COVER = 1.2                                    # above this, contract.py calls the risk Low
LOW_GROUP = "Least food given out"


def add_priority(table):
    """Sort each month: risk level first, then the low-share group, then extra grain needed."""
    table = table.copy()
    table["cover"] = table["available_stock"] / table["forecast_qty"]
    table["extra_needed"] = (SAFE_COVER * table["forecast_qty"] - table["available_stock"]).clip(lower=0)
    table["risk_order"] = table["risk_level"].map(RISK_LEVELS.index)
    table["low_group"] = table["cluster_name"] == LOW_GROUP
    table["why"] = table["risk_level"] + " risk"
    table.loc[table["low_group"], "why"] += ", low share given out"
    table = table.sort_values(["month", "risk_order", "low_group", "extra_needed"], ascending=[True, True, False, False])
    table["priority"] = table.groupby("month").cumcount() + 1
    return table
