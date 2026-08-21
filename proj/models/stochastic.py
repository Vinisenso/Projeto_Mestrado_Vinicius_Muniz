"""Assembly engine of the deterministic equivalent (extensive formulation).

For an instance with K equiprobable scenarios, it assembles a single monolithic
two-stage model:

    min  first_stage_cost(v1)  +  (1/K) * sum_{p=0..K-1} second_stage_cost(v_p)

    s.t. first-stage constraints           (once, over v1)
         second-stage constraints of scenario p, for each p
                                            (replicated, over {v1, v_p})

where v1 are the first-stage variables (unique, shared) and v_p are the
second-stage variables of scenario p (replicated). The linking constraints
(e.g. y <= z, y <= sum w) are second stage: they go into the replicated block,
tying the unique first-stage variable to the second stage of each scenario.

This engine is model-agnostic: each model_*.py declares its STAGE_SPEC and the
lists of constraint builders per stage and calls `build_extensive`. The
deterministic build of each model stays separate and intact.
"""

import pyoptinterface as poi

from .solver import create_model
from .variables import add_stage_vars, scenario_suffix
from .objective import first_stage_cost, second_stage_cost


def build_extensive(
    scenarios: list[dict],
    stage_spec: dict,
    first_stage_constraints,
    second_stage_constraints,
    solver: str = "highs",
):
    """Assemble the deterministic equivalent of a multi-scenario instance.

    Args:
        scenarios:  list of K scenario dicts (output of sample_demand_uniform).
                    Each carries its own 'demand'/'sd'. They must be
                    equiprobable; the weight used is 1/K.
        stage_spec: {"first": (keys...), "second": (keys...)} of the model.
        first_stage_constraints:  list of functions (model, data, v) -> None that
                    only involve first-stage variables (applied once).
        second_stage_constraints: list of functions (model, data, v) -> None that
                    involve second-stage variables (applied per scenario).
        solver:     backend passed to create_model ("highs" or "gurobi").

    Returns:
        (model, v) where v = {"first": v1, "scenarios": {p: v_p, ...}}.
        The nested structure preserves each scenario's identity for results
        extraction.
    """
    if not scenarios:
        raise ValueError("At least one scenario is required for build_extensive.")

    model = create_model(solver)
    k = len(scenarios)
    # Data common to all scenarios (sets, costs, capacity, ...).
    # Demand/sd vary per scenario; the first stage does not depend on them.
    common = scenarios[0]

    # --- First stage: unique variables and constraints ---
    v1 = add_stage_vars(model, common, stage_spec["first"])
    for add_constraint in first_stage_constraints:
        add_constraint(model, common, v1)

    # --- Second stage: one block replicated per scenario ---
    # Each scenario uses the same suffix (p{p}) on the variables AND the
    # constraints, so names are unique across scenarios (the solver rejects duplicates).
    v_by_scenario = {}
    expected_cost = first_stage_cost(common, v1)
    for p, scenario in enumerate(scenarios):
        suffix = scenario_suffix(p)
        vp = add_stage_vars(model, scenario, stage_spec["second"], suffix=suffix)
        v_scen = {**v1, **vp}  # first stage (unique) + second stage of this scenario
        for add_constraint in second_stage_constraints:
            add_constraint(model, scenario, v_scen, suffix=suffix)
        v_by_scenario[p] = vp
        expected_cost = expected_cost + (1.0 / k) * second_stage_cost(
            scenario, v_scen
        )

    model.set_objective(expected_cost, poi.ObjectiveSense.Minimize)
    return model, {"first": v1, "scenarios": v_by_scenario}
