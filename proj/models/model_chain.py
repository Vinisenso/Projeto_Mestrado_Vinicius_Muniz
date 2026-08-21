"""Model 2 — best long chain configuration.

Eqs. (7)-(15). Reuses the entire operational base of Model 1 and adds the
position variables w[i,k] and the constraints that impose the long chain
structure (11) and the one-to-one item-position assignment (12)-(13). The model
decides which item occupies which position within the chain imposed by K_j.

Two stages
----------
The chain configuration decision (w[i,k]) is the only first stage: chosen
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
    add_chain_link_constraints,
    add_assignment_constraints,
)
from .objective import set_objective
from .stochastic import build_extensive

# Split of variables per stage (VAR_BUILDERS keys in variables.py).
STAGE_SPEC = {
    "first": ("w",),
    "second": ("x", "y", "s", "b"),
}

# Constraints per stage, consumed by the stochastic build.
# assignment (12)-(13) only involves w → first stage (once).
# chainlink (11) links the unique w to the y of each scenario → second stage (per scenario).
FIRST_STAGE_CONSTRAINTS = (
    add_assignment_constraints,
)
SECOND_STAGE_CONSTRAINTS = (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
    add_chain_link_constraints,
)


def build(data: dict, solver: str = "highs"):
    model = create_model(solver)

    # --- Variables, assembled from the stage spec ---
    v = add_stage_vars(model, data, STAGE_SPEC["first"])
    v.update(add_stage_vars(model, data, STAGE_SPEC["second"]))

    add_balance_constraints(model, data, v)
    add_lotsize_constraints(model, data, v)
    add_capacity_constraints(model, data, v)
    add_chain_link_constraints(model, data, v)
    add_assignment_constraints(model, data, v)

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
