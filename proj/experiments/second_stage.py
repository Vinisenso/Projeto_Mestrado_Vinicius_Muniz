"""Second-stage model builder for out-of-sample evaluation.

Given the first-stage solution (w or z values) from the two-stage optimisation,
this module builds and solves an independent recourse model for each evaluation
scenario. The first-stage variables are fixed as scalar parameters in the
linking constraints:

    chain: y[i,j,t] <= sum_{k in K_j} w_fixed[i,k]   (scalar RHS)
    flex:  y[i,j,t] <= z_fixed[i,j]                   (scalar RHS / UB on y)

Only second-stage variables (x, y, s, b) are created. The model is a pure
MILP (y binary) with no first-stage decision to make.
"""

import pyoptinterface as poi

from proj.models.constraints import (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
    _long_chain_positions,
)
from proj.models.objective import set_objective
from proj.models.solver import (
    solver_setup,
    create_model,
    solve_lp_relaxation,
    count_model_size,
)
from proj.models.variables import add_production_vars, add_second_stage_vars
from proj.results.common import collect_performance_metrics


# ---------------------------------------------------------------------------
# Linking constraints with fixed first-stage values
# ---------------------------------------------------------------------------

def _add_chain_link_fixed(model, data: dict, v: dict, w_fixed: dict) -> None:
    """Chain linking with w values fixed as scalars.

    y[i,j,t] <= sum_{k in K_j} w_fixed[i,k]

    If the RHS evaluates to 0 for a given (i,j), y[i,j,t] is effectively
    forced to 0 (no setup allowed on that machine for that item).
    """
    items   = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    positions_of_machine = _long_chain_positions(data)
    y = v["y"]

    for i in items:
        for j in machines_of_item[i]:
            rhs = sum(w_fixed.get((i, k), 0.0) for k in positions_of_machine[j])
            for t in periods:
                model.add_linear_constraint(
                    y[(i, j, t)], poi.Leq, rhs,
                    name=f"chainlink_fixed_{i}_{j}_{t}",
                )


def _add_flex_link_fixed(model, data: dict, v: dict, z_fixed: dict) -> None:
    """Flex linking with z values fixed as scalars.

    y[i,j,t] <= z_fixed[i,j]

    Equivalent to tightening the upper bound of y: if z_fixed[i,j] = 0,
    the constraint forces y[i,j,t] = 0 for all t.
    """
    items   = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    y = v["y"]

    for i in items:
        for j in machines_of_item[i]:
            rhs = z_fixed.get((i, j), 0.0)
            for t in periods:
                model.add_linear_constraint(
                    y[(i, j, t)], poi.Leq, rhs,
                    name=f"flexlink_fixed_{i}_{j}_{t}",
                )


# ---------------------------------------------------------------------------
# First-stage value extraction from a two-stage solution
# ---------------------------------------------------------------------------

def extract_first_stage_values(model, v: dict, model_name: str) -> dict:
    """Extract first-stage variable values from a solved two-stage model.

    Args:
        model:      solved pyoptinterface Model instance.
        v:          variable dict as returned by build_stochastic:
                    {"first": v1, "scenarios": {p: vp}}.
        model_name: "chain" or "flex".

    Returns:
        Dict of first-stage values:
        - chain: {(i, k): float} for w[i,k]
        - flex:  {(i, j): float} for z[i,j]
    """
    v1 = v["first"]
    if model_name == "chain":
        return {idx: model.get_value(var) for idx, var in v1["w"].items()}
    if model_name == "flex":
        return {idx: model.get_value(var) for idx, var in v1["z"].items()}
    raise ValueError(f"model_name must be 'chain' or 'flex', got {model_name!r}.")


# ---------------------------------------------------------------------------
# Second-stage model builder
# ---------------------------------------------------------------------------

def build_second_stage(
    scenario: dict,
    first_stage_values: dict,
    model_name: str,
    solver: str = "highs",
):
    """Build the recourse (second-stage only) model for one evaluation scenario.

    Args:
        scenario:           scenario dict (demand realisation + base parameters).
        first_stage_values: dict of first-stage variable values from the
                            two-stage solve. Keys depend on the model:
                            - chain: {(i,k): float} for w[i,k]
                            - flex:  {(i,j): float} for z[i,j]
        model_name:         "chain" or "flex".
        solver:             backend to use.

    Returns:
        (model, v) with v containing only second-stage variables {x, y, s, b}.
    """
    model = create_model(solver)

    v = {}
    v.update(add_production_vars(model, scenario))
    v.update(add_second_stage_vars(model, scenario))

    add_balance_constraints(model, scenario, v)
    add_lotsize_constraints(model, scenario, v)
    add_capacity_constraints(model, scenario, v)

    if model_name == "chain":
        _add_chain_link_fixed(model, scenario, v, first_stage_values)
    elif model_name == "flex":
        _add_flex_link_fixed(model, scenario, v, first_stage_values)
    else:
        raise ValueError(f"model_name must be 'chain' or 'flex', got {model_name!r}.")

    set_objective(model, scenario, v)
    return model, v


# ---------------------------------------------------------------------------
# Solve one evaluation scenario and return metrics
# ---------------------------------------------------------------------------

def solve_second_stage(
    scenario: dict,
    first_stage_values: dict,
    model_name: str,
    filename: str = "unknown",
    solver: str = "highs",
    save_lp: bool = False,
    lp_dir: str | None = None,
    instance_info: dict | None = None,
    lp_prefix: str = "",
    time_limit_s: float = 1800.0,
    mip_rel_gap: float = 0.005,
) -> dict:
    """Build, solve and extract metrics for one second-stage evaluation scenario.

    Args:
        scenario:           evaluation scenario dict.
        first_stage_values: first-stage solution from the two-stage model.
        model_name:         "chain" or "flex".
        filename:           instance name for the metrics row.
        solver:             backend.
        save_lp:            if True, writes the .lp file before optimizing.
        lp_dir:             directory to write the .lp file (required when
                            save_lp=True).
        instance_info:      optional dict with instance metadata (n_items,
                            cap_value, fmax_value, fmax_premise).
        lp_prefix:          prefix for the .lp filename (e.g. "F1_C60_FMax9").
                            When empty, falls back to "{model_name}_scenario_{p}".

    Returns:
        Metrics dict (same columns as collect_performance_metrics) with an
        extra "scenario_id" field.
    """
    model, v = build_second_stage(scenario, first_stage_values, model_name, solver)
    solver_setup(model, solver, time_limit_s=time_limit_s, mip_rel_gap=mip_rel_gap)

    if save_lp and lp_dir is not None:
        import os
        os.makedirs(lp_dir, exist_ok=True)
        p = scenario.get("scenario_id", -1)
        base = f"{lp_prefix}_{model_name}_scenario_{p}" if lp_prefix else f"{model_name}_scenario_{p}"
        model.write(os.path.join(lp_dir, f"{base}.lp"))

    size = count_model_size(model, v)
    lp_obj = solve_lp_relaxation(model, v)
    model.optimize()
    metrics = collect_performance_metrics(
        model, filename, model_name, lp_obj,
        model_size=size, instance_info=instance_info,
    )
    metrics["scenario_id"] = scenario.get("scenario_id", -1)
    return metrics
