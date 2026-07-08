"""Pós-processamento da solução do Modelo 2 (long chain).

Além das variáveis operacionais, extrai a atribuição item-posição w[i,k].
"""

import pandas as pd

from .common import base_frames


def assignment_df(model, v: dict) -> pd.DataFrame:
    """w[i,k]: item atribuído a cada posição da cadeia."""
    w = v["w"]
    rows = [
        {"item": i, "position": k, "assigned": model.get_value(w[(i, k)])}
        for (i, k) in w
    ]
    return pd.DataFrame(rows)


def extract(model, v: dict, data: dict) -> dict[str, pd.DataFrame]:
    frames = base_frames(model, v)
    frames["assignment"] = assignment_df(model, v)
    return frames
