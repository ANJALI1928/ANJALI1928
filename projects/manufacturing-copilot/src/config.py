"""Project paths, planning configuration and optional external-service credentials."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv
import yaml

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    data_dir: Path
    logs_dir: Path
    config_dir: Path
    plant_name: str
    horizon_days: int
    shift_id: int
    shift_length_min: int
    target_utilization: float
    openai_api_key: str | None
    langsmith_api_key: str | None
    langsmith_project: str | None
    langsmith_tracing: bool


def get_app_config() -> AppConfig:
    data_dir = ROOT / "data"
    logs_dir = ROOT / "logs"
    config_dir = ROOT / "configs"
    for path in (data_dir, logs_dir, config_dir):
        path.mkdir(parents=True, exist_ok=True)
    settings_path = config_dir / "settings.yaml"
    settings = {}
    if settings_path.is_file():
        settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    plant = settings.get("plant", {})
    api_key = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    tracing = bool(api_key) and os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    project = os.getenv("LANGSMITH_PROJECT") or os.getenv("LANGCHAIN_PROJECT")
    os.environ["LANGCHAIN_TRACING_V2"] = str(tracing).lower()
    os.environ["LANGSMITH_TRACING"] = str(tracing).lower()
    if tracing:
        os.environ["LANGSMITH_API_KEY"] = api_key
        if project:
            os.environ["LANGSMITH_PROJECT"] = project
    config = AppConfig(
        ROOT, data_dir, logs_dir, config_dir,
        str(plant.get("name", "Demo Plant")),
        int(plant.get("horizon_days", 30)),
        int(plant.get("shift_id", 1)),
        int(plant.get("shift_length_min", 480)),
        float(plant.get("target_utilization", 0.85)),
        os.getenv("OPENAI_API_KEY"), api_key, project, tracing,
    )
    if config.shift_length_min <= 0 or not 0 < config.target_utilization <= 1:
        raise ValueError("Invalid planning settings")
    return config
