"""Model 3 — flexibility as a decision variable.

Eqs. (7)-(10), (15)-(18). Reuses the operational base of Model 1 and adds the
investment variables z[i,j], the setup-flexibility link (16) and the global
budget (17). Does not use the long chain position variables.

Two stages
----------
The flexibility investment decision (z[i,j]) is the only first stage: chosen
here-and-now, before observing the demand. Production (x, y) and the
inventory/backlog adjustment (s, b) are second stage — recourse, the response
to each scenario.

The classification is declared in STAGE_SPEC and consumed by the build. To
reclassify a variable, move its key between "first" and "second".
"""

from .solver import create_model

from .variables import add_stage_vars
from .constraints import (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
    add_flexibility_link_constraints,
    add_budget_constraint,
)
from .objective import set_objective
from .stochastic import build_extensive

"""Model 3 — flexibility as a decision variable.

Eqs. (7)-(10), (15)-(18). Reuses the operational base of Model 1 and adds the
investment variables z[i,j], the setup-flexibility link (16) and the global
budget (17). Does not use the long chain position variables.

Two stages
----------
The flexibility investment decision (z[i,j]) is the only first stage: chosen
here-and-now, before observing the demand. Production (x, y) and the
inventory/backlog adjustment (s, b) are second stage — recourse, the response
to each scenario.

The classification is declared in STAGE_SPEC and consumed by the build. To
reclassify a variable, move its key between "first" and "second".
"""
FIRST_STAGE_CONSTRAINTS = (
    add_budget_constraint,
)
SECOND_STAGE_CONSTRAINTS = (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
    add_flexibility_link_constraints,
)
STAGE_SPEC = {
    "first": ("z",),
    "second": ("x", "y", "s", "b"),
}

def build(data: dict, solver: str = "highs"):
    model = create_model(solver)

    # --- Variables, assembled from the stage spec ---
    v = add_stage_vars(model, data, STAGE_SPEC["first"])
    v.update(add_stage_vars(model, data, STAGE_SPEC["second"]))

    add_balance_constraints(model, data, v)
    add_lotsize_constraints(model, data, v)
    add_capacity_constraints(model, data, v)
    add_flexibility_link_constraints(model, data, v)
    add_budget_constraint(model, data, v)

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
