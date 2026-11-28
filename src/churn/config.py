"""Load the parameters of the project from params.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_params(path: str | Path = "params.yaml") -> dict[str, Any]:
    """Return params.yaml as a dictionary.

    safe_load (not load) only builds plain Python values: a YAML file can never run code.
    """
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
