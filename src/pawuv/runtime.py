"""Small helpers that make the notebooks run unchanged on Databricks and on a laptop."""

from __future__ import annotations

import os
from pathlib import Path


def is_databricks() -> bool:
    return "DATABRICKS_RUNTIME_VERSION" in os.environ


def find_repo_root(start: str | Path | None = None) -> Path:
    """First parent directory (starting at ``start`` or the working directory) that holds
    ``pyproject.toml`` — the repository root, both in a Databricks Git folder and locally."""
    here = Path(start or os.getcwd()).resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists() and (p / "conf").is_dir():
            return p
    raise FileNotFoundError(f"repository root not found above {here}")


def show(obj, digits: int | None = 4) -> None:
    """Display a DataFrame or a matplotlib figure: ``display`` in notebooks, text/plot elsewhere."""
    import matplotlib.pyplot as plt
    import pandas as pd

    try:
        disp = display  # noqa: F821  (provided by Databricks / IPython)
    except NameError:
        disp = None
    if isinstance(obj, pd.DataFrame):
        df = obj.round(digits) if digits is not None else obj
        if disp:
            disp(df)
        else:
            with pd.option_context("display.width", 200, "display.max_columns", 40):
                print(df.to_string(index=False))
        return
    if isinstance(obj, plt.Figure):
        if disp:
            disp(obj)
        elif plt.get_backend().lower() != "agg":
            plt.show()
        plt.close(obj)
        return
    print(obj)
