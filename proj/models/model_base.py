"""Model 1 — lot sizing on parallel machines with fixed limited flexibility.

Eqs. (1)-(6). Flexibility is given by the sets I_j / J_i; the model only decides
production. It is the operational base reused by the other two models.

Two stages
----------
The per-stage classification is declared in STAGE_SPEC and consumed by the build.
To reclassify a variable, move its key between "first" and "second".

For the multi-scenario stochastic case, instantiate the first stage once and,
for each scenario, the second-stage blocks (with suffix) + the
balance/lotsize/capacity constraints referencing the variables of that scenario.
"""

from .solver import create_model

from .variables import add_stage_vars
from .constraints import (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
)
from .objective import set_objective
from .stochastic import build_extensive

# Split of variables per stage (VAR_BUILDERS keys in variables.py).
STAGE_SPEC = {
    "first": ("x", "y"),
    "second": ("s", "b"),
}

# Constraints per stage, consumed by the stochastic build.
# capacity only uses deterministic parameters (cap, st, vt, x, y) → first stage.
# balance and lotsize use demand/sd (stochastic) → replicated per scenario.
FIRST_STAGE_CONSTRAINTS = (
    add_capacity_constraints,
)
SECOND_STAGE_CONSTRAINTS = (
    add_balance_constraints,
    add_lotsize_constraints,
)


def build(data: dict, solver: str = "highs"):
    model = create_model(solver)

    # --- Variables, assembled from the stage spec ---
    v = add_stage_vars(model, data, STAGE_SPEC["first"])
    v.update(add_stage_vars(model, data, STAGE_SPEC["second"]))

    add_balance_constraints(model, data, v)
    add_lotsize_constraints(model, data, v)
    add_capacity_constraints(model, data, v)

    set_objective(model, data, v)
    return model, v


def build_stochastic(scenarios: list[dict], solver: str = "highs"):
    """Deterministic equivalent with K equiprobable scenarios (see stochastic).

    Returns (model, v) with v = {"first": ..., "scenarios": {p: ...}}.
    """
    return build_extensive(
        scenarios,
        STAGE_SPEC,
        FIRST_STAGE_CONSTRAINTS,
        SECOND_STAGE_CONSTRAINTS,
        solver=solver,
    )
