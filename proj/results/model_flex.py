"""Post-processing of the Model 3 (flexibility as decision) solution."""

import pandas as pd

from .common import base_frames
from .common_stochastic import (
    extract_stochastic,
    first_stage_df_flexibility,
)


def flexibility_df(model, v: dict) -> pd.DataFrame:
    """z[i,j]: flexibility installed per item-machine (deterministic extractor)."""
    z = v["z"]
    rows = [
        {"item": i, "machine": j, "flexibility": model.get_value(z[(i, j)])}
        for (i, j) in z
    ]
    return pd.DataFrame(rows)


def extract(model, v: dict, data: dict) -> dict[str, pd.DataFrame]:
    """Deterministic extraction."""
    frames = base_frames(model, v)
    frames["flexibility"] = flexibility_df(model, v)
    return frames


def extract_stochastic_flex(model, v: dict, scenarios: list[dict]) -> dict:
    """Stochastic extraction.

    'first_stage': z[i,j] — flexibility investment, unique across scenarios.
    Columns: item, machine, value.
    """
    return extract_stochastic(
        model, v, scenarios,
        first_stage_df_fn=first_stage_df_flexibility,
    )
