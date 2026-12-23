"""Shared contract. All four members import this. Change it only if the whole team agrees."""
import pandas as pd

KEYS = ["district", "month", "commodity"]          # month = first day of month, YYYY-MM-DD
COMMODITIES = ["total_grain"]
RISK_LEVELS = ["High", "Medium", "Low"]
TEST_MONTHS = 6                                    # last 6 months: untouched until final test
VAL_MONTHS = 6                                     # 6 months before that: model comparison

SCHEMAS = {
    "processed": KEYS + ["allocated", "distributed", "available_stock", "data_source", "stock_source"],
    "forecast": KEYS + ["forecast_qty", "actual_qty", "model"],     # actual_qty blank for future months
    "risk": KEYS + ["risk_level", "prob_high", "model"],
    "clusters": ["district", "cluster_id", "cluster_name"],
}


def risk_label(available_stock, demand):
    """Assumed thresholds (replace if the organisers supply their own)."""
    if demand <= 0:
        return "Low"
    cover = available_stock / demand
    if cover < 1.0:
        return "High"
    return "Medium" if cover <= 1.2 else "Low"


def split_by_time(df):
    """Return train, validation, test. Never split randomly."""
    months = sorted(df["month"].unique())
    if len(months) <= TEST_MONTHS + VAL_MONTHS + 12:
        raise ValueError(f"Need more than {TEST_MONTHS + VAL_MONTHS + 12} months, got {len(months)}")
    val_start, test_start = months[-(TEST_MONTHS + VAL_MONTHS)], months[-TEST_MONTHS]
    return (df[df["month"] < val_start],
            df[(df["month"] >= val_start) & (df["month"] < test_start)],
            df[df["month"] >= test_start])


def validate(df, name):
    """Raise a readable error if a file does not match the contract."""
    missing = [c for c in SCHEMAS[name] if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    if df.empty:
        raise ValueError(f"{name}: no rows")
    keys = ["district"] if name == "clusters" else KEYS
    if df[keys].isna().any().any():
        raise ValueError(f"{name}: blank values in {keys}")
    if df.duplicated(keys).any():
        raise ValueError(f"{name}: duplicate rows for {keys}")
    if name == "risk" and not df["risk_level"].isin(RISK_LEVELS).all():
        raise ValueError(f"risk: risk_level must be one of {RISK_LEVELS}")
    return df


def load(path, name):
    df = pd.read_csv(path)
    if "month" in df.columns:
        df["month"] = pd.to_datetime(df["month"])
    return validate(df, name)
