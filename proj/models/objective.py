"""Objective function of the lot sizing models (common to all three).

Eq. (1)/(7): minimize total cost of setup, production, inventory and backlog.

    Min  sum_{i,j,t} ( sc[i,j,t]*y[i,j,t] + vc[i,j,t]*x[i,j,t] )
       + sum_{i,t}   ( hc[i,t]*s[i,t]     + bc[i,t]*b[i,t]     )

Per-stage decomposition
-----------------------
The cost is split into two parts for the two-stage stochastic model:

    first_stage_cost   : cost of the here-and-now decisions. In the models of
                         this project, the first-stage variables (w / z) have no
                         direct cost in the objective, so this part is 0. The
                         function exists so the stochastic build can compose
                         `first + (1/K)·Σ_p second_p` uniformly.
    second_stage_cost  : recourse cost (setup, production, inventory, backlog),
                         which depends on the scenario. It is the part replicated
                         and weighted by 1/K in the expected value.

`set_objective` composes the two (simple sum) and is the path of the
deterministic build — it stays identical to the previous behavior.
"""

import pyoptinterface as poi


def first_stage_cost(data: dict, v: dict):
    """First-stage part of the objective (solver expression).

    In the current models there is no direct cost on w / z, so it returns 0.0.
    Kept as an extension point: if a configuration/investment cost is introduced
    (e.g. fc[i,j]*z[i,j] migrated from the constraint to the objective), it goes
    here and the rest of the flow does not change.
    """
    return 0.0


def second_stage_cost(data: dict, v: dict):
    """Second-stage (recourse) part of the objective for a given set of variables.

    Sums setup + production + inventory + backlog. Receives `v` already resolved
    for the desired scenario (in the stochastic case, the variable dict of that
    scenario), so the same function serves both the deterministic case and each
    term of the sum over scenarios.
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    sc, vc, hc, bc = data["sc"], data["vc"], data["hc"], data["bc"]
    x, y, s, b = v["x"], v["y"], v["s"], v["b"]

    setup_prod = poi.quicksum(
        sc[(i, j, t)] * y[(i, j, t)] + vc[(i, j, t)] * x[(i, j, t)]
        for i in items
        for j in machines_of_item[i]
        for t in periods
    )
    inv_backlog = poi.quicksum(
        hc[(i, t)] * s[(i, t)] + bc[(i, t)] * b[(i, t)]
        for i in items
        for t in periods
    )
    return setup_prod + inv_backlog


def set_objective(model, data: dict, v: dict) -> None:
    """Deterministic objective (single scenario): first stage + second stage."""
    total = first_stage_cost(data, v) + second_stage_cost(data, v)
    model.set_objective(total, poi.ObjectiveSense.Minimize)
