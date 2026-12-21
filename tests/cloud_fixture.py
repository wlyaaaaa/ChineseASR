"""Temporary cloud settings shared by synthetic requests and their CLI subprocesses."""
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from zh_asr.cloud_review import BEIJING, load_cloud_config


CUTOFF = (datetime.now(BEIJING) + timedelta(days=30)).replace(microsecond=0)


def write_cloud_config(directory: Path) -> Path:
    config = load_cloud_config(Path(__file__).resolve().parents[1] / "configs/models.yaml")
    for model in config["models"].values():
        model["free_until"] = CUTOFF.isoformat()
    path = directory / "models.yaml"
    path.write_text(yaml.safe_dump({"cloud_review": config}), encoding="utf-8")
    return path
