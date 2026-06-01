"""Configuration loader for credit risk scoring pipeline."""

import os
import yaml
from typing import Dict, Any


class Config:
    """Configuration manager with dot notation access."""

    def __init__(self, config_path: str = "config/config.yaml"):
        self.config_path = config_path
        self._config = self._load()

    def _load(self) -> Dict[str, Any]:
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Config file not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def get(self, key: str, default: Any = None) -> Any:
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def __getitem__(self, key: str) -> Any:
        return self.get(key)

    @property
    def all(self) -> Dict[str, Any]:
        return self._config
