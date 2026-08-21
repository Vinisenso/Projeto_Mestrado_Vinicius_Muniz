"""Solution extraction of the operational variables common to the three models.

Converts the values of the variables x, y, s, b (and the model status/cost) into
pandas DataFrames. The model-specific extractors reuse these functions and add
their own variables (w, z).
"""

import math

import pandas as pd
import pyoptinterface as poi


def collect_performance_metrics(
    model,
    filename: str,
    model_name: str,
    lp_obj: float,
    model_size: dict | None = None,
    instance_info: dict | None = None,
) -> dict:
    """Extract solver performance metrics from an optimized model.

    Upper bound  = ObjectiveValue (best feasible incumbent; minimization).
    Lower bound  = ObjectiveBound when available (Gurobi); falls back to the
                   LP relaxation value, which is a valid lower bound for MIPs.
    Gap %        = 100 * (UB - LB) / |UB|, computed from UB and LB above so
                   it is consistent regardless of which solver is used.

    Args:
        model:         pyoptinterface Model instance after optimize().
        filename:      source data file name (used as identifier in the CSV).
        model_name:    one of "base", "chain", "flex".
        lp_obj:        LP relaxation objective value (computed before MIP solve).
        model_size:    optional dict from count_model_size() with keys
                       "n_binary", "n_continuous", "n_constraints". When None,
                       these columns are set to -1 in the output.
        instance_info: optional dict with instance metadata to include as columns.
                       Recognised keys: "n_items", "cap_value", "fmax_value",
                       "fmax_premise". When None, these columns are set to None.

    Returns:
        Dict with one row of metrics, ready for pd.DataFrame([...]).
    """
    def safe_get(attr):
        try:
            v = model.get_model_attribute(attr)
            return float("nan") if v is None else v
        except Exception:
            return float("nan")

    obj    = safe_get(poi.ModelAttribute.ObjectiveValue)
    bound  = safe_get(poi.ModelAttribute.ObjectiveBound)   # nan on HiGHS
    t_sec  = safe_get(poi.ModelAttribute.SolveTimeSec)
    status = model.get_model_attribute(poi.ModelAttribute.TerminationStatus)

    # UB: best feasible incumbent (minimization)
    upper_bound = obj
    # LB: dual bound from solver when available, otherwise LP relaxation
    lower_bound = bound if not math.isnan(bound) else lp_obj
    # Gap: relative gap in % derived from UB and LB
    if not math.isnan(upper_bound) and upper_bound != 0 and not math.isnan(lower_bound):
        gap_pct = 100.0 * (upper_bound - lower_bound) / abs(upper_bound)
    else:
        gap_pct = float("nan")

    # Clean status string (remove enum class prefix if present)
    status_str = str(status).split(".")[-1]

    size = model_size or {}
    info = instance_info or {}
    return {
        "filename":       filename,
        "model":          model_name,
        "n_items":        info.get("n_items"),
        "cap_value":      info.get("cap_value"),
        "fmax_value":     info.get("fmax_value"),
        "fmax_premise":   info.get("fmax_premise"),
        "status":         status_str,
        "solve_time_s":   t_sec,
        "objective":      obj,
        "upper_bound":    upper_bound,
        "lower_bound":    lower_bound,
        "gap_pct":        gap_pct,
        "lp_relaxation":  lp_obj,
        "n_binary":       size.get("n_binary",      -1),
        "n_continuous":   size.get("n_continuous",  -1),
        "n_constraints":  size.get("n_constraints", -1),
    }


def solution_status(model) -> dict:
    """Termination status and objective value of the solved model."""
    status = model.get_model_attribute(poi.ModelAttribute.TerminationStatus)
    obj = model.get_model_attribute(poi.ModelAttribute.ObjectiveValue)
    return {"status": status, "objective": obj}


def production_df(model, v: dict) -> pd.DataFrame:
    """x[i,j,t] and y[i,j,t]: lot and setup per item-machine-period."""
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
    """s[i,t] and b[i,t]: inventory and backlog per item-period."""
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
    """Set of DataFrames common to any model."""
    return {
        "status": pd.DataFrame([solution_status(model)]),
        "production": production_df(model, v),
        "inventory": inventory_df(model, v),
    }
