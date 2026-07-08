"""Blocos de restrições dos modelos de lot sizing (Fiorotto et al., 2018).

Cada função adiciona uma família de restrições ao modelo. Os orquestradores
selecionam quais famílias cada modelo usa.

Referência das equações:
    (2)/(8)   balanço de estoque
    (3)/(9)   setup forcing + limite de lote
    (4)/(10)  capacidade da máquina
    (11)      liga setup à posição (long chain)
    (12)-(13) atribuição item-posição (long chain)
    (16)      liga setup à flexibilidade (flex. decisão)
    (17)      orçamento de flexibilidade (flex. decisão)
"""

import pyoptinterface as poi


def add_balance_constraints(model, data: dict, v: dict) -> None:
    """(2)/(8) balanço de estoque:

        s[i,t-1] + b[i,t] + sum_j x[i,j,t] = d[i,t] + s[i,t] + b[i,t-1]

    Condições iniciais: s[i,0] = 0 e b[i,0] = 0 (tratadas como constante 0).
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
                lhs - rhs, poi.Eq, 0.0, name=f"balance_{i}_{t}"
            )


def add_lotsize_constraints(model, data: dict, v: dict) -> None:
    """(3)/(9) setup forcing e limite superior de lote:

        x[i,j,t] <= min{ (Cap[j,t] - st[i,j,t]) / vt[i,j,t], sd[i,t] } * y[i,j,t]

    O coeficiente (big-M) é um parâmetro pré-calculado; força x = 0 quando não
    há setup (y = 0) e limita o lote quando há.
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
                    name=f"lotsize_{i}_{j}_{t}",
                )


def add_capacity_constraints(model, data: dict, v: dict) -> None:
    """(4)/(10) capacidade da máquina:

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
                usage, poi.Leq, cap[(j, t)], name=f"capacity_{j}_{t}"
            )


# --- Restrições exclusivas do modelo long chain --------------------------------

def add_chain_link_constraints(model, data: dict, v: dict) -> None:
    """(11) liga o setup à atribuição de posição:

        y[i,j,t] <= sum_{k in K_j} w[i,k]

    K_j (posições ligadas à máquina j) impõe a estrutura de long chain:
        K_1 = {1, n};  K_j = {j-1, j} para j != 1.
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
                    name=f"chainlink_{i}_{j}_{t}",
                )


def add_assignment_constraints(model, data: dict, v: dict) -> None:
    """(12)-(13) atribuição biunívoca item <-> posição:

        (12) sum_k w[i,k] = 1  para cada item i
        (13) sum_i w[i,k] = 1  para cada posição k
    """
    items = data["items"]
    positions = data["positions"]
    w = v["w"]

    for i in items:
        model.add_linear_constraint(
            poi.quicksum(w[(i, k)] for k in positions),
            poi.Eq, 1.0, name=f"assign_item_{i}",
        )
    for k in positions:
        model.add_linear_constraint(
            poi.quicksum(w[(i, k)] for i in items),
            poi.Eq, 1.0, name=f"assign_pos_{k}",
        )


def _long_chain_positions(data: dict) -> dict:
    """K_j: posições ligadas a cada máquina j na estrutura de long chain.

    Assume que máquinas e posições são 1..n na mesma ordem. Para a máquina 1,
    K_1 = {1, n}; para as demais, K_j = {j-1, j}.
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


# --- Restrições exclusivas do modelo de flexibilidade como decisão -------------

def add_flexibility_link_constraints(model, data: dict, v: dict) -> None:
    """(16) só é possível fazer setup se a flexibilidade existir:

        y[i,j,t] <= z[i,j]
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
                    poi.Leq, 0.0, name=f"flexlink_{i}_{j}_{t}",
                )


def add_budget_constraint(model, data: dict, v: dict) -> None:
    """(17) orçamento global de flexibilidade:

        sum_{i,j} fc[i,j] * z[i,j] <= Fmax
    """
    items = data["items"]
    machines = data["machines"]
    fc, fmax = data["fc"], data["fmax"]
    z = v["z"]

    total = poi.quicksum(
        fc[(i, j)] * z[(i, j)] for i in items for j in machines
    )
    model.add_linear_constraint(total, poi.Leq, fmax, name="budget")
