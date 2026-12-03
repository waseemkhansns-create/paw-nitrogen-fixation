"""Pipeline configuration (``conf/pipeline.yaml``) with path resolution."""

from __future__ import annotations

import os
from pathlib import Path

import yaml

from .runtime import find_repo_root

ENV_OVERRIDES = {"raw_data": "PAWUV_RAW_DATA", "outputs": "PAWUV_OUTPUTS", "reference_model": "PAWUV_MODEL"}


class Config(dict):
    """The parsed YAML plus helpers that turn configured names into absolute paths."""

    def __init__(self, data: dict, root: Path):
        super().__init__(data)
        self.root = Path(root)

    # ------------------------------------------------------------------ paths
    def _path(self, key: str) -> Path:
        value = os.environ.get(ENV_OVERRIDES[key]) or self["paths"][key]
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    @property
    def raw_dir(self) -> Path:
        return self._path("raw_data")

    @property
    def output_dir(self) -> Path:
        return self._path("outputs")

    @property
    def reference_model(self) -> Path:
        return self._path("reference_model")

    def raw(self, *parts: str) -> Path:
        """Path inside the raw-data folder."""
        return self.raw_dir.joinpath(*parts)

    @property
    def calibration_file(self) -> Path:
        return self.raw(self["instrument"]["calibration_file"])

    def session(self, name: str) -> dict:
        """Settings of one UV session with its absolute ``folder``."""
        s = dict(self["sessions"][name])
        s["name"] = name
        s["folder"] = self.raw("uv_absorption", s["folder"])
        return s


def load_config(path: str | Path | None = None) -> Config:
    """Read ``conf/pipeline.yaml`` (or ``path``) from the repository root."""
    root = find_repo_root()
    path = Path(path) if path else root / "conf" / "pipeline.yaml"
    with open(path, encoding="utf-8") as fh:
        return Config(yaml.safe_load(fh), root)
