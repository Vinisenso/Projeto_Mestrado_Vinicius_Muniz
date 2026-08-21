"""Stochastic solution extraction (deterministic equivalent) for any model.

Output structure
----------------
A dict with the following keys:

    "status"         : one-row DataFrame — TerminationStatus and ObjectiveValue
                       (the expected value of the objective, directly from the solver).
    "first_stage"    : DataFrame with the first-stage variables (w or z, depending
                       on the model) or None when there is no investment variable
                       (base model). Same key across all models to ease
                       cross-model comparison.
    "production"     : DataFrame with x[i,j,t] and y[i,j,t] for all scenarios.
                       Columns: item, machine, period, scenario_id, lot, setup.
    "inventory"      : DataFrame with s[i,t] and b[i,t] for all scenarios.
                       Columns: item, period, scenario_id, inventory, backlog.
    "scenario_costs" : DataFrame with one row per scenario.
                       Columns: scenario_id, scenario_prob, obj_scenario,
                       expected_contribution (= prob × obj_scenario).

Usage conventions
-----------------
Every cross-scenario aggregation starts from groupby("scenario_id"). Example:

    # Expected backlog cost per item
    df["inventory"].groupby("item")["backlog"].mean()

    # Expected objective verified from the scenarios (should match solver obj)
    df["scenario_costs"]["expected_contribution"].sum()

    # Compare two models for the same seed
    pd.merge(res_base["scenario_costs"], res_flex["scenario_costs"],
             on="scenario_id", suffixes=("_base", "_flex"))

Adding per-scenario metrics
---------------------------
For new scalar per-scenario metrics (fill rate, utilization, EVPI, ...), add
them as columns of "scenario_costs" before the return in extract_stochastic, or
as new DataFrames with a "scenario_id" column for per-index metrics:

    frames["machine_util"] = machine_utilization_df(model, scenarios, v)
"""

import pandas as pd
import pyoptinterface as poi

from .common import solution_status


# ---------------------------------------------------------------------------
# Per-scenario extraction
# ---------------------------------------------------------------------------

def _production_rows(model, v_scen: dict, scenario_id: int) -> list[dict]:
    """Rows of the production DataFrame for a single scenario.

    v_scen must be the merged dict {**v1, **vp} — x/y may be in v1 (base model,
    first stage) or in vp (chain/flex, second stage); the merge resolves both.
    """
    x, y = v_scen["x"], v_scen["y"]
    return [
        {
            "item": i,
            "machine": j,
            "period": t,
            "scenario_id": scenario_id,
            "lot": model.get_value(x[(i, j, t)]),
            "setup": model.get_value(y[(i, j, t)]),
        }
        for (i, j, t) in x
    ]


def _inventory_rows(model, v_scen: dict, scenario_id: int) -> list[dict]:
    """Rows of the inventory DataFrame for a single scenario."""
    s, b = v_scen["s"], v_scen["b"]
    return [
        {
            "item": i,
            "period": t,
            "scenario_id": scenario_id,
            "inventory": model.get_value(s[(i, t)]),
            "backlog": model.get_value(b[(i, t)]),
        }
        for (i, t) in s
    ]


def _scenario_cost(model, vp: dict, v1: dict, scenario: dict) -> float:
    """Second-stage (recourse) cost for a scenario, evaluated at the solution."""
    from proj.models.objective import second_stage_cost

    v_scen = {**v1, **vp}
    # second_stage_cost returns an ExprBuilder; we evaluate variable by variable.
    data = scenario
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    sc, vc, hc, bc = data["sc"], data["vc"], data["hc"], data["bc"]
    x, y, s, b = v_scen["x"], v_scen["y"], v_scen["s"], v_scen["b"]

    cost = sum(
        sc[(i, j, t)] * model.get_value(y[(i, j, t)])
        + vc[(i, j, t)] * model.get_value(x[(i, j, t)])
        for i in items
        for j in machines_of_item[i]
        for t in periods
    ) + sum(
        hc[(i, t)] * model.get_value(s[(i, t)])
        + bc[(i, t)] * model.get_value(b[(i, t)])
        for i in items
        for t in periods
    )
    return float(cost)


# ---------------------------------------------------------------------------
# First-stage extraction (investment/configuration variable)
# ---------------------------------------------------------------------------

def first_stage_df_position(model, v1: dict) -> pd.DataFrame:
    """w[i,k]: item-position assignment (long chain model)."""
    w = v1["w"]
    rows = [
        {"item": i, "position": k, "value": model.get_value(w[(i, k)])}
        for (i, k) in w
    ]
    return pd.DataFrame(rows)


def first_stage_df_flexibility(model, v1: dict) -> pd.DataFrame:
    """z[i,j]: flexibility investment (flex model)."""
    z = v1["z"]
    rows = [
        {"item": i, "machine": j, "value": model.get_value(z[(i, j)])}
        for (i, j) in z
    ]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stochastic extraction engine
# ---------------------------------------------------------------------------

def extract_stochastic(
    model,
    v: dict,
    scenarios: list[dict],
    first_stage_df_fn=None,
) -> dict[str, pd.DataFrame | None]:
    """Extract the deterministic equivalent solution into DataFrames.

    Args:
        model:            solver instance after optimize().
        v:                nested dict returned by build_stochastic:
                          {"first": v1, "scenarios": {p: vp, ...}}.
        scenarios:        list of K scenario dicts used in the construction
                          (needs 'items', 'periods', 'machines_of_item',
                          'sc', 'vc', 'hc', 'bc', 'scenario_prob').
        first_stage_df_fn: function (model, v1) -> DataFrame that extracts the
                           model's own first-stage variables
                           (first_stage_df_position for chain,
                           first_stage_df_flexibility for flex, None for base).

    Returns:
        Dict with keys: status, first_stage, production, inventory,
        scenario_costs.
    """
    v1 = v["first"]
    v_by_scenario = v["scenarios"]

    prod_rows = []
    inv_rows = []
    cost_rows = []

    for p, scenario in enumerate(scenarios):
        vp = v_by_scenario[p]
        v_scen = {**v1, **vp}  # x/y may be in v1 (base) or vp (chain/flex)
        prod_rows.extend(_production_rows(model, v_scen, scenario_id=p))
        inv_rows.extend(_inventory_rows(model, v_scen, scenario_id=p))

        obj_p = _scenario_cost(model, vp, v1, scenario)
        prob = scenario.get("scenario_prob", 1.0 / len(scenarios))
        cost_rows.append({
            "scenario_id": p,
            "scenario_prob": prob,
            "obj_scenario": obj_p,
            "expected_contribution": prob * obj_p,
        })

    return {
        "status": pd.DataFrame([solution_status(model)]),
        "first_stage": first_stage_df_fn(model, v1) if first_stage_df_fn else None,
        "production": pd.DataFrame(prod_rows),
        "inventory": pd.DataFrame(inv_rows),
        "scenario_costs": pd.DataFrame(cost_rows),
    }
