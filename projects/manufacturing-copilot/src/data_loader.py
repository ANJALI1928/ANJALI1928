"""Load the nine manufacturing tables into a shared data context."""
from dataclasses import dataclass, fields
from pathlib import Path

import pandas as pd

from src.config import get_app_config


@dataclass
class DataContext:
    products: pd.DataFrame
    bom: pd.DataFrame
    rm_inventory: pd.DataFrame
    suppliers: pd.DataFrame
    in_transit: pd.DataFrame
    routing: pd.DataFrame
    prod_plan: pd.DataFrame
    manpower_standard: pd.DataFrame
    manpower_availability: pd.DataFrame

    def as_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}


def _load_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    path = data_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing {filename}; run generate_data.py")
    return pd.read_csv(path)


def load_data_context() -> DataContext:
    cfg = get_app_config()
    names = [field.name for field in fields(DataContext)]
    if any(not (cfg.data_dir / f"{name}.csv").is_file() for name in names):
        from generate_data import main
        main()
    return DataContext(**{
        name: _load_csv(cfg.data_dir, f"{name}.csv") for name in names
    })
