"""Pós-processamento da solução do Modelo 1 (base)."""

import pandas as pd

from .common import base_frames


def extract(model, v: dict, data: dict) -> dict[str, pd.DataFrame]:
    return base_frames(model, v)
