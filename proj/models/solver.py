"""Solver factory — decouples model building from the concrete backend.

pyoptinterface exposes the same Model API (add_variables, add_linear_constraint,
set_objective, optimize, write, ...) for every backend, so switching solvers is
just a matter of which Model class gets instantiated. Builders call create_model
instead of hardcoding a backend.

Backends
--------
- "highs"  : open-source, shipped with the highsbox binary (always available).
- "gurobi" : commercial; requires gurobipy installed and a valid license. The
             import is lazy so the project still runs with HiGHS on a machine
             without Gurobi.
"""

SUPPORTED_SOLVERS = ("highs", "gurobi")

# Parameter names differ between backends; map from canonical names to each solver.
_PARAM_MAP = {
    "highs": {
        "time_limit_s": "time_limit",       # seconds (float)
        "mip_rel_gap":  "mip_rel_gap",      # fraction, e.g. 0.05 = 5%
    },
    "gurobi": {
        "time_limit_s": "TimeLimit",        # seconds (float)
        "mip_rel_gap":  "MIPGap",           # fraction, e.g. 0.05 = 5%
    },
}


def solver_setup(
    model,
    solver: str,
    time_limit_s: float = 1800.0,
    mip_rel_gap: float = 0.005,
) -> None:
    """Configure stopping criteria and performance parameters for the solver.

    Args:
        model:        pyoptinterface Model instance.
        solver:       backend name ("highs" or "gurobi"), used to look up
                      the correct parameter names.
        time_limit_s: wall-clock limit in seconds (default 1800 = 30 min).
        mip_rel_gap:  relative MIP gap as a fraction (default 0.005 = 0.5%).
    """
    solver = solver.lower()
    pmap = _PARAM_MAP[solver]
    model.set_raw_parameter(pmap["time_limit_s"], time_limit_s)
    model.set_raw_parameter(pmap["mip_rel_gap"], mip_rel_gap)

    if solver == "gurobi":
        model.set_raw_parameter("MIPFocus", 3)    # focus on improving lower bound
        model.set_raw_parameter("Cuts", 3)         # aggressive cut generation
        model.set_raw_parameter("CutPasses", 10)   # more cut passes at root node


apply_stopping_criteria = solver_setup  # backward-compatible alias


def count_model_size(model, v: dict) -> dict:
    """Count binary variables, continuous variables, and linear constraints.

    Must be called BEFORE solve_lp_relaxation (which temporarily changes
    binary domains to continuous).

    Constraint count uses a sentinel trick: a trivial constraint is added,
    its sequential index is read, then it is deleted. pyoptinterface does not
    expose a direct count attribute.

    Args:
        model: pyoptinterface Model instance.
        v:     variable dict as returned by builders (flat or nested).

    Returns:
        {"n_binary": int, "n_continuous": int, "n_constraints": int}.
    """
    import pyoptinterface as poi

    def iter_vars(node):
        for value in node.values():
            if isinstance(value, dict):
                yield from iter_vars(value)
            else:
                yield value

    n_binary = 0
    n_continuous = 0
    first_var = None
    for var in iter_vars(v):
        if first_var is None:
            first_var = var
        domain = model.get_variable_attribute(var, poi.VariableAttribute.Domain)
        if domain == poi.VariableDomain.Binary:
            n_binary += 1
        else:
            n_continuous += 1

    # Count constraints via sentinel: add a trivial constraint, read its index,
    # remove it. The index equals the number of constraints before it was added.
    n_constraints = -1
    if first_var is not None:
        try:
            sentinel = model.add_linear_constraint(first_var, poi.Geq, -1e30)
            n_constraints = sentinel.index  # index of sentinel = count before it
            model.delete_constraint(sentinel)
        except Exception:
            pass

    return {
        "n_binary":       n_binary,
        "n_continuous":   n_continuous,
        "n_constraints":  n_constraints,
    }


def solve_lp_relaxation(model, v: dict) -> float:
    """Solve the LP relaxation of a MIP model and return the objective value.

    Temporarily relaxes all binary variables to continuous [0, 1], solves,
    captures the objective, then restores the original domains.

    Args:
        model: pyoptinterface Model instance (not yet optimized as MIP).
        v:     variable dict as returned by the builders.

    Returns:
        LP relaxation objective value, or float("nan") if infeasible/error.
    """
    import pyoptinterface as poi

    def iter_vars(node):
        """Recursively yield every solver variable from a (possibly nested) dict.

        Handles both the deterministic layout {key: {index: var}} and the
        stochastic one {"first": v1, "scenarios": {p: vp}}. A value that is a
        dict is descended into; any non-dict value is taken as a variable.
        """
        for value in node.values():
            if isinstance(value, dict):
                yield from iter_vars(value)
            else:
                yield value

    binary_vars = [
        var
        for var in iter_vars(v)
        if model.get_variable_attribute(var, poi.VariableAttribute.Domain)
        == poi.VariableDomain.Binary
    ]

    for var in binary_vars:
        model.set_variable_attribute(var, poi.VariableAttribute.Domain, poi.VariableDomain.Continuous)
        model.set_variable_attribute(var, poi.VariableAttribute.UpperBound, 1.0)

    model.optimize()

    try:
        lp_obj = model.get_model_attribute(poi.ModelAttribute.ObjectiveValue)
    except Exception:
        lp_obj = float("nan")

    for var in binary_vars:
        model.set_variable_attribute(var, poi.VariableAttribute.Domain, poi.VariableDomain.Binary)

    return lp_obj


def create_model(solver: str = "gurobi"):
    """Return a fresh, empty pyoptinterface Model for the requested backend.

    Args:
        solver: "highs" (default) or "gurobi".

    Raises:
        ValueError:  unknown solver name.
        ImportError: gurobi requested but gurobipy/license is unavailable
                     (re-raised with a hint).
    """
    solver = solver.lower()
    if solver == "highs":
        from pyoptinterface import highs

        return highs.Model()
    if solver == "gurobi":
        try:
            from pyoptinterface import gurobi
        except ImportError as exc:  # gurobipy not installed
            raise ImportError(
                "Gurobi backend requested but gurobipy is not available. "
                "Install it with `poetry add 'pyoptinterface[gurobi]'` (or "
                "`pip install gurobipy`) and make sure a valid license is active."
            ) from exc
        return gurobi.Model()
    raise ValueError(
        f"Unknown solver {solver!r}. Supported: {', '.join(SUPPORTED_SOLVERS)}."
    )
