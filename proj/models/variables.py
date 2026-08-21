"""Decision variable blocks of the lot sizing models.

Each function adds a cohesive group of variables to the model and returns a dict
with those variables. The orchestrators compose the blocks each model uses.

Paper notation (Fiorotto et al., 2018):
    x[i, j, t]  lot of item i on machine j in period t            (continuous >= 0)
    y[i, j, t]  setup: 1 if machine j is prepared for i in t       (binary)
    s[i, t]     inventory of item i at the end of period t         (continuous >= 0)
    b[i, t]     backlog of item i at the end of period t           (continuous >= 0)
    w[i, k]     1 if item i is assigned to position k              (binary) — long chain
    z[i, j]     1 if machine j can produce item i                  (binary) — flex. decision

Two stages
----------
The split between first and second stage is NOT fixed per variable: each model
declares its own classification in `STAGE_SPEC` (see the model_*.py files) and
the build assembles the blocks from that spec, via `add_stage_vars`.
Reclassifying a variable means moving its key between "first" and "second" in
the model's spec.

    - base : first = {x, y}     ; second = {s, b}
    - chain: first = {w}        ; second = {x, y, s, b}
    - flex : first = {z}        ; second = {x, y, s, b}

The second stage may have multiple blocks (one per scenario); the production
(x/y) and inventory/backlog (s/b) blocks accept a scenario suffix. Use
`scenario_suffix(p)` for the standardized suffix ('p{p}') and
`add_stage_vars(..., suffix=...)` to instantiate the block of that scenario.
"""

import pyoptinterface as poi


# ---------------------------------------------------------------------------
# Production block (x, y)
# ---------------------------------------------------------------------------

def add_production_vars(model, data: dict, suffix: str = "") -> dict:
    """Production variables: x[i,j,t] (lot) and y[i,j,t] (setup).

    They exist only for the (i, j) pairs allowed by J_i. The per-stage
    classification depends on the model (first stage in base; second stage,
    replicated per scenario, in chain/flex), so the block accepts `suffix`.

    Args:
        suffix: suffix appended to the solver name. "" in the deterministic
                case; scenario identifier (e.g. "p0") when replicated.
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    sep = f"_{suffix}" if suffix else ""

    x = {}
    y = {}
    for i in items:
        for j in machines_of_item[i]:
            for t in periods:
                x[(i, j, t)] = model.add_variable(
                    lb=0.0, name=f"x_{i}_{j}_{t}{sep}"
                )
                y[(i, j, t)] = model.add_variable(
                    domain=poi.VariableDomain.Binary, name=f"y_{i}_{j}_{t}{sep}"
                )

    return {"x": x, "y": y}


# Historical alias: the x/y block used to be the first stage of the three models.
add_first_stage_vars = add_production_vars


# ---------------------------------------------------------------------------
# Inventory/backlog block (s, b)
# ---------------------------------------------------------------------------

def add_second_stage_vars(model, data: dict, suffix: str = "") -> dict:
    """Inventory/backlog variables: s[i,t] and b[i,t] (always second stage).

    Args:
        model:  solver instance.
        data:   data dict (needs 'items' and 'periods').
        suffix: suffix appended to the variable names in the solver. Use "" for
                the deterministic/single-scenario case and a scenario identifier
                (e.g. "p0", "p1") when there are multiple blocks.

    Returns:
        Dict with keys "s" and "b", each mapping (i, t) -> variable.
    """
    items = data["items"]
    periods = data["periods"]
    sep = f"_{suffix}" if suffix else ""

    s = {}
    b = {}
    for i in items:
        for t in periods:
            s[(i, t)] = model.add_variable(lb=0.0, name=f"s_{i}_{t}{sep}")
            b[(i, t)] = model.add_variable(lb=0.0, name=f"b_{i}_{t}{sep}")

    return {"s": s, "b": b}


def scenario_suffix(scenario_id: int) -> str:
    """Standardized scenario suffix: 'p{id}' (e.g. p0, p3).

    'p' is the scenario index in the project notation (i=item, j=machine,
    t=period, k=position, p=scenario). Centralized here so build and extraction
    use the same name pattern in the .lp.
    """
    return f"p{scenario_id}"


# ---------------------------------------------------------------------------
# Aliases and grouping for compatibility
# ---------------------------------------------------------------------------

def add_base_vars(model, data: dict) -> dict:
    """All base variables of a deterministic model: x, y, s, b.

    Equivalent to calling add_production_vars + add_second_stage_vars and
    merging the results. Kept for compatibility with the deterministic flow.
    """
    v = {}
    v.update(add_production_vars(model, data))
    v.update(add_second_stage_vars(model, data))
    return v


# ---------------------------------------------------------------------------
# Variables exclusive to the long chain model
# ---------------------------------------------------------------------------

def add_position_vars(model, data: dict) -> dict:
    """Item-position assignment variables of the long chain model: w[i, k]."""
    items = data["items"]
    positions = data["positions"]

    w = {}
    for i in items:
        for k in positions:
            w[(i, k)] = model.add_variable(
                domain=poi.VariableDomain.Binary, name=f"w_{i}_{k}"
            )

    return {"w": w}


# ---------------------------------------------------------------------------
# Variables exclusive to the flexibility-as-decision model
# ---------------------------------------------------------------------------

def add_flexibility_vars(model, data: dict) -> dict:
    """Flexibility investment variables: z[i, j], for all (i, j).

    The paper notes that, given constraints (16)-(17), the binary condition of
    z can be relaxed; we keep it continuous in [0, 1].
    """
    items = data["items"]
    machines = data["machines"]

    z = {}
    for i in items:
        for j in machines:
            z[(i, j)] = model.add_variable(lb=0.0, ub=1.0, name=f"z_{i}_{j}")

    return {"z": z}


# ---------------------------------------------------------------------------
# Block registry and stage-spec driven assembly
# ---------------------------------------------------------------------------
#
# Each variable key maps to the builder of its block. This way, a model declares
# which keys are first and second stage (see STAGE_SPEC in each model_*.py) and
# the build assembles the blocks from that spec — reclassifying a variable is
# moving the key from one side to the other in the spec, without touching the build.
#
# The production (x/y) and inventory/backlog (s/b) blocks accept a per-scenario
# suffix; the configuration ones (w, z) do not — they are unique first-stage
# decisions. That is why `add_stage_vars` only forwards the suffix to the blocks
# that support it.

VAR_BUILDERS = {
    "x": add_production_vars,     # returns {"x", "y"} — x/y block is indivisible
    "y": add_production_vars,
    "s": add_second_stage_vars,  # returns {"s", "b"} — s/b block is indivisible
    "b": add_second_stage_vars,
    "w": add_position_vars,      # returns {"w"}
    "z": add_flexibility_vars,   # returns {"z"}
}

# Blocks whose builder accepts the `suffix` parameter (per-scenario identification).
_SUFFIXABLE_BUILDERS = {add_production_vars, add_second_stage_vars}


def add_stage_vars(model, data: dict, keys, suffix: str = "") -> dict:
    """Instantiate the variable blocks corresponding to `keys`.

    Resolves each key to its block builder in VAR_BUILDERS, calls each builder a
    single time (blocks that produce multiple keys — x/y, s/b — are not
    duplicated) and returns the merged dict of all created variables.

    Args:
        model:  solver instance.
        data:   data dict.
        keys:   iterable of variable keys (e.g. ("x", "y", "s", "b")).
        suffix: per-scenario suffix; applied only to the blocks that support it
                (production x/y and inventory/backlog s/b). First-stage blocks
                (w, z) ignore the suffix.

    Returns:
        Dict with all variables of the requested blocks.
    """
    v = {}
    seen_builders = set()
    for key in keys:
        builder = VAR_BUILDERS[key]
        if builder in seen_builders:
            continue  # block already created by a sibling key (e.g. "y" after "x")
        seen_builders.add(builder)
        if builder in _SUFFIXABLE_BUILDERS:
            v.update(builder(model, data, suffix=suffix))
        else:
            v.update(builder(model, data))
    return v
