"""Deterministic inventory, production and manpower calculations."""
from datetime import date, datetime
import math
import tempfile
from pathlib import Path

import pandas as pd

from src.config import get_app_config
from src.data_loader import DataContext

DateLike = str | date | datetime
RM_COLUMNS = ["rm_id", "rm_name", "required_qty", "on_hand_qty",
              "safety_stock", "shortage_qty", "surplus_qty", "status"]
CAPACITY_COLUMNS = ["date", "shift", "line_id", "product_id", "planned_qty",
                    "std_man_min_per_unit", "total_man_min_required",
                    "required_operators", "available_operators", "operator_gap",
                    "utilization_pct"]
GAP_COLUMNS = ["date", "shift", "line_id", "product_id", "planned_qty",
               "required_operators", "available_operators", "shortage_operators",
               "utilization_pct", "status"]


def _to_date_str(value: DateLike) -> str:
    return pd.Timestamp(value).date().isoformat()


def compute_rm_requirements_for_plan(ctx: DataContext, target_date: DateLike,
                                     shift: int | None = None) -> pd.DataFrame:
    shift_id = shift if shift is not None else get_app_config().shift_id
    plan = ctx.prod_plan[(ctx.prod_plan["date"] == _to_date_str(target_date))
                         & (ctx.prod_plan["shift"] == shift_id)]
    if plan.empty:
        return pd.DataFrame(columns=RM_COLUMNS)
    merged = plan.merge(ctx.bom, on="product_id", how="left")
    if merged["qty_per_unit"].isna().any() or (merged["qty_per_unit"] <= 0).any():
        raise ValueError("Production plan has missing or invalid BOM entries")
    merged["required_qty"] = merged["planned_qty"] * merged["qty_per_unit"]
    required = merged.groupby("rm_id", as_index=False)["required_qty"].sum()
    result = required.merge(ctx.rm_inventory, on="rm_id", how="left", validate="one_to_one")
    result["rm_name"] = result["rm_name"].fillna("UNKNOWN")
    result[["on_hand_qty", "safety_stock"]] = result[["on_hand_qty", "safety_stock"]].fillna(0)
    remaining = result["on_hand_qty"] - result["required_qty"]
    result["shortage_qty"] = (-remaining).clip(lower=0)
    result["surplus_qty"] = remaining.clip(lower=0)
    result["status"] = "OK"
    result.loc[remaining < result["safety_stock"], "status"] = "LOW"
    result.loc[remaining < 0, "status"] = "SHORT"
    return result[RM_COLUMNS].sort_values(["status", "rm_id"]).reset_index(drop=True)


def compute_max_producible_per_product(ctx: DataContext) -> pd.DataFrame:
    """Material-limited quantity for each product, evaluated independently."""
    inventory = ctx.rm_inventory.set_index("rm_id")
    rows = []
    for product in ctx.products["product_id"].unique():
        bom = ctx.bom[ctx.bom["product_id"] == product]
        if bom.empty or (bom["qty_per_unit"] <= 0).any():
            raise ValueError(f"Missing or invalid BOM for {product}")
        # Aggregate repeated material entries before finding the bottleneck.
        usage = bom.groupby("rm_id")["qty_per_unit"].sum()
        limits = {
            rm: max(0, float(inventory.loc[rm, "on_hand_qty"])) / qty
            if rm in inventory.index else 0
            for rm, qty in usage.items()
        }
        limiting = min(limits, key=limits.get)
        rows.append({
            "product_id": product,
            "max_producible_units": math.floor(limits[limiting]),
            "limiting_rm_id": limiting,
            "limiting_rm_name": inventory.loc[limiting, "rm_name"]
                if limiting in inventory.index else None,
        })
    return pd.DataFrame(rows)


def compute_line_capacity_for_date(ctx: DataContext, target_date: DateLike,
                                   shift: int | None = None) -> pd.DataFrame:
    cfg = get_app_config()
    day = _to_date_str(target_date)
    shift_id = shift if shift is not None else cfg.shift_id
    plan = ctx.prod_plan[(ctx.prod_plan["date"] == day)
                         & (ctx.prod_plan["shift"] == shift_id)]
    if plan.empty:
        return pd.DataFrame(columns=CAPACITY_COLUMNS)
    result = plan.merge(ctx.manpower_standard, on="line_id", how="left", validate="many_to_one")
    if result["std_man_min_per_unit"].isna().any():
        raise ValueError("Missing manpower standard")
    result["total_man_min_required"] = result["planned_qty"] * result["std_man_min_per_unit"]
    effective = cfg.shift_length_min * cfg.target_utilization
    result["required_operators"] = (result["total_man_min_required"] / effective).map(
        lambda value: max(0, math.ceil(value)))
    availability = ctx.manpower_availability
    result = result.merge(availability, on=["date", "shift", "line_id"],
                          how="left", validate="many_to_one")
    result["available_operators"] = result["available_operators"].fillna(0).astype(int)
    result["operator_gap"] = result["available_operators"] - result["required_operators"]
    capacity = result["available_operators"] * cfg.shift_length_min
    # An unstaffed line has no defined utilization; the gap records its shortage.
    result["utilization_pct"] = (result["total_man_min_required"]
                                 / capacity.where(capacity > 0)) * 100
    return result[CAPACITY_COLUMNS].sort_values("line_id").reset_index(drop=True)


def compute_manpower_gaps_for_date(ctx: DataContext, target_date: DateLike,
                                   shift: int | None = None) -> pd.DataFrame:
    lines = compute_line_capacity_for_date(ctx, target_date, shift)
    gaps = lines[lines["operator_gap"] < 0].copy()
    gaps["shortage_operators"] = -gaps["operator_gap"]
    gaps["status"] = "SHORT"
    return gaps[GAP_COLUMNS].reset_index(drop=True)


def update_manpower_availability(line_id: str, date_str: str, delta: int) -> str:
    """Change a single shift in the generated local demo; caller must authorize."""
    if type(delta) is not int or not -100 <= delta <= 100:
        raise ValueError("Invalid operator delta")
    cfg = get_app_config()
    path = cfg.data_dir / "manpower_availability.csv"
    frame = pd.read_csv(path)
    mask = ((frame["line_id"] == line_id) & (frame["date"] == _to_date_str(date_str))
            & (frame["shift"] == cfg.shift_id))
    if mask.sum() != 1:
        return "No unique staffing record found; no change made."
    old = int(frame.loc[mask, "available_operators"].iloc[0])
    new = max(0, old + delta)
    frame.loc[mask, "available_operators"] = new
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return f"Updated {line_id}: operators changed from {old} to {new}."
