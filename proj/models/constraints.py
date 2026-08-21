"""Constraint blocks of the lot sizing models (Fiorotto et al., 2018).

Each function adds a family of constraints to the model. The orchestrators
select which families each model uses.

Equation reference:
    (2)/(8)   inventory balance
    (3)/(9)   setup forcing + lot bound
    (4)/(10)  machine capacity
    (11)      links setup to position (long chain)
    (12)-(13) item-position assignment (long chain)
    (16)      links setup to flexibility (flex. decision)
    (17)      flexibility budget (flex. decision)

Names and scenarios
-------------------
Every builder accepts `suffix=""`, appended to each constraint name. In the
stochastic build, the second-stage constraints are created once per scenario;
the suffix (e.g. "p0", "p1") ensures unique names — without it, the solver
rejects serialization (.lp/.mps) due to constraints with duplicate names.
"""

import pyoptinterface as poi


def _cname(base: str, suffix: str) -> str:
    """Constraint name with optional scenario suffix: base[_suffix]."""
    return f"{base}_{suffix}" if suffix else base


def add_balance_constraints(model, data: dict, v: dict, suffix: str = "") -> None:
    """(2)/(8) inventory balance:

        s[i,t-1] + b[i,t] + sum_j x[i,j,t] = d[i,t] + s[i,t] + b[i,t-1]

    Initial conditions: s[i,0] = 0 and b[i,0] = 0 (treated as constant 0).
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    demand = data["demand"]
    x, s, b = v["x"], v["s"], v["b"]

    for i in items:
        for idx, t in enumerate(periods):
            prev_t = periods[idx - 1] if idx > 0 else None
            s_prev = s[(i, prev_t)] if prev_t is not None else 0.0  # s[i,0] = 0
            b_prev = b[(i, prev_t)] if prev_t is not None else 0.0  # b[i,0] = 0

            production = poi.quicksum(
                x[(i, j, t)] for j in machines_of_item[i]
            )
            lhs = s_prev + b[(i, t)] + production
            rhs = demand[(i, t)] + s[(i, t)] + b_prev
            model.add_linear_constraint(
                lhs - rhs, poi.Eq, 0.0, name=_cname(f"balance_{i}_{t}", suffix)
            )


def add_lotsize_constraints(model, data: dict, v: dict, suffix: str = "") -> None:
    """(3)/(9) setup forcing and lot upper bound:

        x[i,j,t] <= min{ (Cap[j,t] - st[i,j,t]) / vt[i,j,t], sd[i,t] } * y[i,j,t]

    The (big-M) coefficient is a pre-computed parameter; it forces x = 0 when
    there is no setup (y = 0) and bounds the lot when there is.
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    cap, st, vt, sd = data["cap"], data["st"], data["vt"], data["sd"]
    x, y = v["x"], v["y"]

    for i in items:
        for j in machines_of_item[i]:
            for t in periods:
                cap_bound = (cap[(j, t)] - st[(i, j, t)]) / vt[(i, j, t)]
                ub = min(cap_bound, sd[(i, t)])
                model.add_linear_constraint(
                    x[(i, j, t)] - ub * y[(i, j, t)],
                    poi.Leq,
                    0.0,
                    name=_cname(f"lotsize_{i}_{j}_{t}", suffix),
                )


def add_capacity_constraints(model, data: dict, v: dict, suffix: str = "") -> None:
    """(4)/(10) machine capacity:

        sum_i ( st[i,j,t]*y[i,j,t] + vt[i,j,t]*x[i,j,t] ) <= Cap[j,t]
    """
    machines = data["machines"]
    periods = data["periods"]
    items_of_machine = data["items_of_machine"]
    cap, st, vt = data["cap"], data["st"], data["vt"]
    x, y = v["x"], v["y"]

    for j in machines:
        for t in periods:
            usage = poi.quicksum(
                st[(i, j, t)] * y[(i, j, t)] + vt[(i, j, t)] * x[(i, j, t)]
                for i in items_of_machine[j]
            )
            model.add_linear_constraint(
                usage, poi.Leq, cap[(j, t)], name=_cname(f"capacity_{j}_{t}", suffix)
            )


# --- Constraints exclusive to the long chain model -----------------------------

def add_chain_link_constraints(model, data: dict, v: dict, suffix: str = "") -> None:
    """(11) links setup to position assignment:

        y[i,j,t] <= sum_{k in K_j} w[i,k]

    K_j (positions linked to machine j) imposes the long chain structure:
        K_1 = {1, n};  K_j = {j-1, j} for j != 1.

    First<->second stage linking constraint: in the stochastic build it is
    created per scenario (y is second stage; w is first stage, unique).
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    positions_of_machine = _long_chain_positions(data)
    y, w = v["y"], v["w"]

    for i in items:
        for j in machines_of_item[i]:
            for t in periods:
                assigned = poi.quicksum(
                    w[(i, k)] for k in positions_of_machine[j]
                )
                model.add_linear_constraint(
                    y[(i, j, t)] - assigned,
                    poi.Leq,
                    0.0,
                    name=_cname(f"chainlink_{i}_{j}_{t}", suffix),
                )


def add_assignment_constraints(model, data: dict, v: dict, suffix: str = "") -> None:
    """(12)-(13) one-to-one item <-> position assignment:

        (12) sum_k w[i,k] = 1  for each item i
        (13) sum_i w[i,k] = 1  for each position k

    Only involves w (first stage): in the stochastic build it is created a
    single time, without suffix. The parameter exists only to keep the
    signature uniform.
    """
    items = data["items"]
    positions = data["positions"]
    w = v["w"]

    for i in items:
        model.add_linear_constraint(
            poi.quicksum(w[(i, k)] for k in positions),
            poi.Eq, 1.0, name=_cname(f"assign_item_{i}", suffix),
        )
    for k in positions:
        model.add_linear_constraint(
            poi.quicksum(w[(i, k)] for i in items),
            poi.Eq, 1.0, name=_cname(f"assign_pos_{k}", suffix),
        )


def _long_chain_positions(data: dict) -> dict:
    """K_j: positions linked to each machine j in the long chain structure.

    Assumes machines and positions are 1..n in the same order. For machine 1,
    K_1 = {1, n}; for the others, K_j = {j-1, j}.
    """
    positions = data["positions"]
    machines = data["machines"]
    n = len(positions)
    first, last = positions[0], positions[-1]

    kj = {}
    for idx, j in enumerate(machines):
        if idx == 0:
            kj[j] = [first, last]
        else:
            kj[j] = [positions[idx - 1], positions[idx]]
    return kj


# --- Constraints exclusive to the flexibility-as-decision model ----------------

def add_flexibility_link_constraints(model, data: dict, v: dict, suffix: str = "") -> None:
    """(16) setup is only possible if the flexibility exists:

        y[i,j,t] <= z[i,j]

    First<->second stage linking constraint: in the stochastic build it is
    created per scenario (y is second stage; z is first stage, unique).
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    y, z = v["y"], v["z"]

    for i in items:
        for j in machines_of_item[i]:
            for t in periods:
                model.add_linear_constraint(
                    y[(i, j, t)] - z[(i, j)],
                    poi.Leq, 0.0, name=_cname(f"flexlink_{i}_{j}_{t}", suffix),
                )


def add_budget_constraint(model, data: dict, v: dict, suffix: str = "") -> None:
    """(17) global flexibility budget:

        sum_{i,j} fc[i,j] * z[i,j] <= Fmax

    Only involves z (first stage): in the stochastic build it is created a
    single time, without suffix. The parameter exists only to keep the
    signature uniform.
    """
    items = data["items"]
    machines = data["machines"]
    fc, fmax = data["fc"], data["fmax"]
    z = v["z"]

    total = poi.quicksum(
        fc[(i, j)] * z[(i, j)] for i in items for j in machines
    )
    model.add_linear_constraint(total, poi.Leq, fmax, name=_cname("budget", suffix))
