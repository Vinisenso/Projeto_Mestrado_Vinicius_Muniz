"""Pós-processamento da solução do Modelo 3 (flexibilidade como decisão).

Além das variáveis operacionais, extrai as decisões de flexibilidade z[i,j].
"""

import pandas as pd

from .common import base_frames


def flexibility_df(model, v: dict) -> pd.DataFrame:
    """z[i,j]: flexibilidade instalada por item-máquina."""
    z = v["z"]
    rows = [
        {"item": i, "machine": j, "flexibility": model.get_value(z[(i, j)])}
        for (i, j) in z
    ]
    return pd.DataFrame(rows)


def extract(model, v: dict, data: dict) -> dict[str, pd.DataFrame]:
    frames = base_frames(model, v)
    frames["flexibility"] = flexibility_df(model, v)
    return frames
