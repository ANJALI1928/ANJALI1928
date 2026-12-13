"""Generate the nine synthetic manufacturing tables used by the copilot."""
from datetime import date, timedelta
import math
from pathlib import Path
import random

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
START_DATE = date.today()
HORIZON_DAYS = 30
SHIFT = 1
SHIFT_LENGTH_MIN = 480
TARGET_UTILIZATION = 0.85
PRODUCT_IDS = ["P1", "P2"]
LINES = [f"L{i}" for i in range(1, 11)]
RMS = [f"RM{i}" for i in range(1, 11)]
SUPPLIERS = [f"S{i}" for i in range(1, 5)]


def make_products_df():
    return pd.DataFrame([
        {"product_id": pid, "product_name": f"Product {pid[1:]}",
         "daily_target": target, "priority": priority}
        for pid, target, priority in zip(PRODUCT_IDS, [200, 180], [1, 2])
    ])


def make_bom_df():
    rng = np.random.default_rng(42)
    return pd.DataFrame([
        {"product_id": pid, "rm_id": rm, "qty_per_unit": round(float(rng.uniform(.5, 5)), 2)}
        for pid in PRODUCT_IDS for rm in RMS
    ])


def make_rm_inventory_df(bom_df, products_df):
    merged = bom_df.merge(products_df[["product_id", "daily_target"]], on="product_id")
    merged["daily_consumption"] = merged["qty_per_unit"] * merged["daily_target"]
    usage = merged.groupby("rm_id")["daily_consumption"].sum()
    rng = np.random.default_rng(123)
    return pd.DataFrame([
        {"rm_id": rm, "rm_name": f"Raw Material {rm[2:]}",
         "on_hand_qty": round(float(daily * rng.integers(5, 11)), 1),
         "safety_stock": round(float(daily * 2), 1), "uom": "kg",
         "last_updated": START_DATE.isoformat()}
        for rm, daily in usage.items()
    ])


def make_suppliers_df():
    rng = np.random.default_rng(99)
    rows = []
    for i, rm in enumerate(RMS):
        for idx in (i % len(SUPPLIERS), (i + 1) % len(SUPPLIERS)):
            sid = SUPPLIERS[idx]
            rows.append({
                "supplier_id": sid, "rm_id": rm,
                "supplier_name": f"Supplier {sid[1:]}",
                "lead_time_days": int(rng.integers(3, 11)),
                "min_order_qty": int(rng.integers(500, 2001)),
            })
    return pd.DataFrame(rows)


def make_in_transit_df():
    rng = np.random.default_rng(7)
    chooser = random.Random(42)
    rows = []
    for rm in RMS:
        for _ in range(int(rng.integers(1, 3))):
            sid = chooser.choice(SUPPLIERS)
            qty = int(rng.integers(500, 3001))
            eta = START_DATE + timedelta(days=int(rng.integers(3, HORIZON_DAYS + 3)))
            status = chooser.choices(["In_Transit", "Shipped", "Delayed"], [.5, .3, .2])[0]
            rows.append({
                "po_id": f"PO{len(rows) + 1:04d}", "rm_id": rm,
                "supplier_id": sid, "po_qty": qty, "shipped_qty": qty,
                "expected_eta": eta.isoformat(), "status": status,
            })
    return pd.DataFrame(rows)


def make_routing_df():
    rng = np.random.default_rng(21)
    return pd.DataFrame([
        {"product_id": product, "operation_no": i, "line_id": line,
         "std_time_per_unit_min": round(float(rng.uniform(.5, 2)), 2)}
        for product, lines in zip(PRODUCT_IDS, [LINES[:5], LINES[5:]])
        for i, line in enumerate(lines, 1)
    ])


def generate_working_days():
    return [START_DATE + timedelta(days=i) for i in range(HORIZON_DAYS)
            if (START_DATE + timedelta(days=i)).weekday() < 5]


def make_prod_plan_df(products_df):
    rng = np.random.default_rng(11)
    targets = dict(zip(products_df["product_id"], products_df["daily_target"]))
    rows = []
    for day in generate_working_days():
        for i, line in enumerate(LINES):
            product = "P1" if i < 5 else "P2"
            rows.append({
                "date": day.isoformat(), "shift": SHIFT, "line_id": line,
                "product_id": product,
                "planned_qty": int(round(targets[product] * rng.uniform(.85, 1.15))),
            })
    return pd.DataFrame(rows)


def make_manpower_standard_df():
    rng = np.random.default_rng(31)
    return pd.DataFrame([
        {"line_id": line, "std_man_min_per_unit": round(float(rng.uniform(.8, 3)), 2)}
        for line in LINES
    ])


def make_manpower_availability_df(prod_plan_df, manpower_std_df):
    df = prod_plan_df.merge(manpower_std_df, on="line_id", validate="many_to_one")
    rng = np.random.default_rng(77)
    rows = []
    for row in df.itertuples(index=False):
        required = max(1, math.ceil(row.planned_qty * row.std_man_min_per_unit
                                    / (SHIFT_LENGTH_MIN * TARGET_UTILIZATION)))
        rows.append({
            "date": row.date, "shift": row.shift, "line_id": row.line_id,
            "available_operators": max(1, required + int(rng.integers(-1, 2))),
        })
    return pd.DataFrame(rows)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    products = make_products_df()
    bom = make_bom_df()
    plan = make_prod_plan_df(products)
    standard = make_manpower_standard_df()
    tables = {
        "products": products, "bom": bom,
        "rm_inventory": make_rm_inventory_df(bom, products),
        "suppliers": make_suppliers_df(), "in_transit": make_in_transit_df(),
        "routing": make_routing_df(), "prod_plan": plan,
        "manpower_standard": standard,
        "manpower_availability": make_manpower_availability_df(plan, standard),
    }
    for name, frame in tables.items():
        frame.to_csv(DATA_DIR / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
