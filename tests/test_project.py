"""Small tests for contract.py, risk_label and the priority order.

Run: python -m unittest tests.test_project
"""
import unittest

import pandas as pd

from contract import SCHEMAS, risk_label, split_by_time, validate
from priority import LOW_GROUP, add_priority


class TestRiskLabel(unittest.TestCase):
    def test_limits(self):
        for stock, level in [(0, "High"), (99.9, "High"), (100, "Medium"), (120, "Medium"), (120.1, "Low")]:
            self.assertEqual(risk_label(stock, 100), level, f"stock {stock}")

    def test_no_demand_is_low(self):
        self.assertEqual(risk_label(0, 0), "Low")
        self.assertEqual(risk_label(0, -5), "Low")


class TestContract(unittest.TestCase):
    def setUp(self):
        self.risk = pd.DataFrame([["A", "2023-01-01", "total_grain", "High", 0.9, "m"],
                                  ["B", "2023-01-01", "total_grain", "Low", 0.1, "m"]], columns=SCHEMAS["risk"])

    def test_good_file_passes(self):
        self.assertIs(validate(self.risk, "risk"), self.risk)

    def test_bad_files_fail(self):
        bad = {"missing columns": self.risk.drop(columns="model"),
               "no rows": self.risk.iloc[:0],
               "blank values": self.risk.assign(district=[None, "B"]),
               "duplicate rows": self.risk.assign(district="A"),
               "risk_level must be": self.risk.assign(risk_level="Severe")}
        for message, table in bad.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                validate(table, "risk")

    def test_split_by_time(self):
        months = pd.date_range("2020-01-01", periods=25, freq="MS")
        train, val, test = split_by_time(pd.DataFrame({"month": months}))
        self.assertEqual([len(train), len(val), len(test)], [13, 6, 6])
        self.assertLess(train["month"].max(), val["month"].min())
        self.assertLess(val["month"].max(), test["month"].min())
        with self.assertRaises(ValueError):
            split_by_time(pd.DataFrame({"month": months[:24]}))


class TestPriority(unittest.TestCase):
    def test_order(self):
        rows = [("low", "Low", LOW_GROUP, 130), ("medium", "Medium", "Typical districts", 110),
                ("medium, low group", "Medium", LOW_GROUP, 115), ("high, small need", "High", "Typical districts", 95),
                ("high, big need", "High", "Typical districts", 50)]
        table = pd.DataFrame(rows, columns=["district", "risk_level", "cluster_name", "available_stock"])
        result = add_priority(table.assign(month="2023-06-01", forecast_qty=100.0))
        self.assertEqual(list(result["district"]),
                         ["high, big need", "high, small need", "medium, low group", "medium", "low"])
        self.assertEqual(list(result["priority"]), [1, 2, 3, 4, 5])
        self.assertEqual(list(result["extra_needed"].round(6)), [70, 25, 5, 10, 0])

    def test_numbering_restarts_each_month(self):
        table = pd.DataFrame({"district": ["A", "A"], "month": ["2023-05-01", "2023-06-01"], "risk_level": "High",
                              "cluster_name": "Typical districts", "available_stock": 50.0, "forecast_qty": 100.0})
        self.assertEqual(list(add_priority(table)["priority"]), [1, 1])


if __name__ == "__main__":
    unittest.main()
