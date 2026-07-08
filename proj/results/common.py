"""Extração da solução das variáveis operacionais comuns aos três modelos.

Converte os valores das variáveis x, y, s, b (e o status/custo do modelo) em
DataFrames do pandas. Os extratores específicos de cada modelo reutilizam estas
funções e acrescentam suas variáveis próprias (w, z).
"""

import pandas as pd
import pyoptinterface as poi


def solution_status(model) -> dict:
    """Status de terminação e valor objetivo do modelo resolvido."""
    status = model.get_model_attribute(poi.ModelAttribute.TerminationStatus)
    obj = model.get_model_attribute(poi.ModelAttribute.ObjectiveValue)
    return {"status": status, "objective": obj}


def production_df(model, v: dict) -> pd.DataFrame:
    """x[i,j,t] e y[i,j,t]: lote e setup por item-máquina-período."""
    x, y = v["x"], v["y"]
    rows = [
        {
            "item": i,
            "machine": j,
            "period": t,
            "lot": model.get_value(x[(i, j, t)]),
            "setup": model.get_value(y[(i, j, t)]),
        }
        for (i, j, t) in x
    ]
    return pd.DataFrame(rows)


def inventory_df(model, v: dict) -> pd.DataFrame:
    """s[i,t] e b[i,t]: estoque e backlog por item-período."""
    s, b = v["s"], v["b"]
    rows = [
        {
            "item": i,
            "period": t,
            "inventory": model.get_value(s[(i, t)]),
            "backlog": model.get_value(b[(i, t)]),
        }
        for (i, t) in s
    ]
    return pd.DataFrame(rows)


def base_frames(model, v: dict) -> dict:
    """Conjunto de DataFrames comum a qualquer modelo."""
    return {
        "status": pd.DataFrame([solution_status(model)]),
        "production": production_df(model, v),
        "inventory": inventory_df(model, v),
    }
