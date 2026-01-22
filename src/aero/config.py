from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import toml

DEFAULT_MODEL_NAME = "llama2-7b"
DEFAULT_MODEL_SOURCE = "meta-llama/Llama-2-7b-hf"


@dataclass
class ModelConfig:
    name: str
    source: str
    max_new_tokens: int = 256
    compression: str | None = None


@dataclass
class AppConfig:
    active_model: str | None
    hf_token: str | None
    models: list[ModelConfig]


def config_dir() -> Path:
    if os.name == "nt":
        root = os.getenv("APPDATA")
        if root:
            return Path(root) / "aero"
        return Path.home() / "AppData" / "Roaming" / "aero"
    return Path.home() / ".config" / "aero"


def ensure_config(path: Path) -> AppConfig:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(config_template(), encoding="utf-8")
    return load_config(path)


def load_config(path: Path) -> AppConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw = toml.load(path)
    models_raw = raw.get("models", [])

    models = [
        ModelConfig(
            name=str(model.get("name", "")).strip(),
            source=str(model.get("source", "")).strip(),
            max_new_tokens=int(model.get("max_new_tokens", 256)),
            compression=(str(model.get("compression", "")).strip() or None),
        )
        for model in models_raw
        if model.get("name") and model.get("source")
    ]

    return AppConfig(
        active_model=(str(raw.get("active_model", "")).strip() or None),
        hf_token=(str(raw.get("hf_token", "")).strip() or None),
        models=models,
    )


def save_active_model(path: Path, model_name: str | None) -> None:
    raw: dict[str, Any] = toml.load(path)
    raw["active_model"] = model_name or ""
    path.write_text(toml.dumps(raw), encoding="utf-8")


def config_template() -> str:
    payload = {
        "active_model": DEFAULT_MODEL_NAME,
        "hf_token": "",
        "models": [
            {
                "name": DEFAULT_MODEL_NAME,
                "source": DEFAULT_MODEL_SOURCE,
                "max_new_tokens": 256,
                "compression": "",
            }
        ],
    }
    return toml.dumps(payload)
