import unittest

import pandas as pd

import app


class StockEngineTests(unittest.TestCase):
    def setUp(self):
        self.monthly = pd.Series(
            [100.0, 120.0, 90.0, 130.0, 110.0, 140.0],
            index=pd.date_range("2025-01-01", periods=6, freq="MS"),
        )
        self.forecast = 300.0

    def calculate(self, **overrides):
        values = {
            "current_stock": 0.0,
            "lead_time": 1.0,
            "service_level": 95.0,
            "monthly_series": self.monthly,
            "forecast_3_month": self.forecast,
            "pending_orders": 0.0,
            "order_cost": 500.0,
            "holding_cost_per_unit_per_month": 2.0,
        }
        values.update(overrides)
        return app.calculate_stock_plan(**values)

    def test_current_stock_reduces_order_quantity(self):
        base = self.calculate()
        with_stock = self.calculate(current_stock=100.0)

        self.assertLess(
            with_stock["order_quantity"],
            base["order_quantity"],
        )
        self.assertEqual(
            with_stock["safety_stock"],
            base["safety_stock"],
        )
        self.assertEqual(
            with_stock["reorder_point"],
            base["reorder_point"],
        )

    def test_lead_time_increases_safety_stock_and_reorder_point(self):
        base = self.calculate()
        longer = self.calculate(lead_time=3.0)

        self.assertGreater(longer["safety_stock"], base["safety_stock"])
        self.assertGreater(
            longer["reorder_point"],
            base["reorder_point"],
        )
        self.assertGreater(
            longer["lead_time_demand"],
            base["lead_time_demand"],
        )

    def test_service_level_increases_safety_stock(self):
        base = self.calculate(service_level=95.0)
        higher = self.calculate(service_level=99.0)

        self.assertGreater(higher["z_score"], base["z_score"])
        self.assertGreater(higher["safety_stock"], base["safety_stock"])
        self.assertGreater(
            higher["reorder_point"],
            base["reorder_point"],
        )

    def test_pending_orders_reduce_required_order(self):
        base = self.calculate()
        pending = self.calculate(pending_orders=100.0)

        self.assertEqual(
            pending["available_inventory"],
            base["available_inventory"] + 100.0,
        )
        self.assertLess(
            pending["order_quantity"],
            base["order_quantity"],
        )

    def test_stockout_risk_decreases_with_inventory(self):
        low = self.calculate(current_stock=0.0)
        high = self.calculate(current_stock=500.0)

        self.assertGreater(low["stockout_risk"], high["stockout_risk"])

    def test_invalid_inputs_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.calculate(current_stock=-1.0)
        with self.assertRaises(ValueError):
            self.calculate(service_level=49.0)
        with self.assertRaises(ValueError):
            self.calculate(lead_time=0.0)

    def test_zero_demand_has_deterministic_stockout_risk(self):
        zero = pd.Series([0.0, 0.0, 0.0])
        plan = app.calculate_stock_plan(
            current_stock=0.0,
            lead_time=1.0,
            service_level=95.0,
            monthly_series=zero,
            forecast_3_month=0.0,
        )

        self.assertEqual(plan["stockout_risk"], 0.0)
        self.assertEqual(plan["order_quantity"], 0.0)
        self.assertEqual(plan["status"], "Sipariş gerekmiyor")

    def test_different_products_produce_different_monthly_series(self):
        data = pd.DataFrame(
            {
                "Warehouse": ["A", "A", "A", "A"],
                "Product_Code": ["P1", "P1", "P2", "P2"],
                "Date": pd.to_datetime(
                    ["2025-01-01", "2025-02-01", "2025-01-01", "2025-02-01"]
                ),
                "Order_Demand": [100.0, 200.0, 300.0, 400.0],
                "Date_Valid": [True, True, True, True],
                "Demand_Valid": [True, True, True, True],
            }
        )
        product_one = app.get_monthly_series(data, "A", "P1")
        product_two = app.get_monthly_series(data, "A", "P2")

        self.assertEqual(float(product_one.sum()), 300.0)
        self.assertEqual(float(product_two.sum()), 700.0)


if __name__ == "__main__":
    unittest.main()
