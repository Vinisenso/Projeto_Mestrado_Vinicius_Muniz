"""Post-processing of the Model 1 (base) solution."""

import pandas as pd

from .common import base_frames
from .common_stochastic import extract_stochastic


def extract(model, v: dict, data: dict) -> dict[str, pd.DataFrame]:
    """Deterministic extraction."""
    return base_frames(model, v)


def extract_stochastic_base(model, v: dict, scenarios: list[dict]) -> dict:
    """Stochastic extraction. No first-stage investment variable.

    'first_stage' is None: in the base model all investment variables (x, y)
    are second stage, there is no here-and-now configuration decision.
    """
    return extract_stochastic(model, v, scenarios, first_stage_df_fn=None)
