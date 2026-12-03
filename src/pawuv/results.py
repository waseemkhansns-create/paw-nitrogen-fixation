"""Everything the pipeline produces goes through one ``ResultStore``:

    outputs/
      figures/<name>.png|.pdf     article figures (600 dpi PNG + vector PDF)
      tables/<name>.csv           result tables
      models/                     retrained PI-CNN checkpoints (if any)
      results/<stage>.json        key numbers of every stage, compared with the article in 09

One file per stage keeps the stages independent, so they can run in parallel (Databricks job).

Optionally every table is also written as a Delta table ``<catalog>.<schema>.<name>``.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config


def _plain(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


class ResultStore:
    def __init__(self, cfg: Config, stage: str):
        self.cfg, self.stage = cfg, stage
        self.dir = cfg.output_dir
        for sub in ("figures", "tables", "models", "results"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ figures
    def figure(self, name: str, fig, dpi: int = 600) -> Path:
        png = self.dir / "figures" / f"{name}.png"
        fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
        fig.savefig(png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        return png

    # ------------------------------------------------------------------ tables
    def table(self, name: str, df: pd.DataFrame) -> Path:
        path = self.dir / "tables" / f"{name}.csv"
        df.to_csv(path, index=False)
        delta = self.cfg.get("delta", {})
        if delta.get("enabled"):
            self._write_delta(name, df, delta)
        return path

    def read_table(self, name: str) -> pd.DataFrame:
        path = self.dir / "tables" / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run the notebook that produces '{name}' first")
        return pd.read_csv(path)

    @staticmethod
    def _write_delta(name: str, df: pd.DataFrame, delta: dict) -> None:
        from pyspark.sql import SparkSession  # available on Databricks

        spark = SparkSession.builder.getOrCreate()
        clean = df.rename(columns=lambda c: re.sub(r"[^0-9a-zA-Z_]", "_", str(c)))
        (spark.createDataFrame(clean).write.mode("overwrite").option("overwriteSchema", "true")
         .saveAsTable(f"{delta['catalog']}.{delta['schema']}.{name}"))

    # ------------------------------------------------------------------ key numbers
    def load_numbers(self) -> dict:
        """Key numbers of all stages that have run: ``{stage: {name: value}}``."""
        return {p.stem: json.loads(p.read_text()) for p in sorted((self.dir / "results").glob("*.json"))}

    def numbers(self, values: dict) -> None:
        """Record the key numbers of this stage in ``results/<stage>.json``."""
        out = dict(_plain(values), _updated=datetime.now().isoformat(timespec="seconds"))
        (self.dir / "results" / f"{self.stage}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
