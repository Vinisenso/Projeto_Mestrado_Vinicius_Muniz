"""Post-processing of the Model 2 (long chain) solution."""

import pandas as pd

from .common import base_frames
from .common_stochastic import (
    extract_stochastic,
    first_stage_df_position,
)


def assignment_df(model, v: dict) -> pd.DataFrame:
    """w[i,k]: item assigned to each position of the chain (deterministic extractor)."""
    w = v["w"]
    rows = [
        {"item": i, "position": k, "assigned": model.get_value(w[(i, k)])}
        for (i, k) in w
    ]
    return pd.DataFrame(rows)


def extract(model, v: dict, data: dict) -> dict[str, pd.DataFrame]:
    """Deterministic extraction."""
    frames = base_frames(model, v)
    frames["assignment"] = assignment_df(model, v)
    return frames


def extract_stochastic_chain(model, v: dict, scenarios: list[dict]) -> dict:
    """Stochastic extraction.

    'first_stage': w[i,k] — item-position assignment, unique across scenarios.
    Columns: item, position, value.
    """
    return extract_stochastic(
        model, v, scenarios,
        first_stage_df_fn=first_stage_df_position,
    )
