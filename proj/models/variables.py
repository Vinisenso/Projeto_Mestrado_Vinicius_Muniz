"""Blocos de variáveis de decisão dos modelos de lot sizing.

Cada função adiciona um grupo coeso de variáveis ao modelo e devolve um dict
com essas variáveis. Os orquestradores compõem os blocos que cada modelo usa.

Notação do artigo (Fiorotto et al., 2018):
    x[i, j, t]  lote do item i na máquina j no período t          (contínua >= 0)
    y[i, j, t]  setup: 1 se a máquina j é preparada para i em t    (binária)
    s[i, t]     estoque do item i ao fim do período t              (contínua >= 0)
    b[i, t]     backlog do item i ao fim do período t              (contínua >= 0)
    w[i, k]     1 se o item i é atribuído à posição k              (binária) — long chain
    z[i, j]     1 se a máquina j pode produzir o item i            (binária) — flex. decisão
"""

import pyoptinterface as poi


def add_base_vars(model, data: dict) -> dict:
    """Variáveis operacionais comuns aos três modelos: x, y, s, b.

    x e y existem apenas para os pares (i, j) permitidos por J_i. Estoque s e
    backlog b são indexados por (i, t), com s[i, 0] = b[i, 0] = 0 (condição
    inicial) — modelados como parâmetros implícitos, não como variáveis.
    """
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]

    x = {}
    y = {}
    for i in items:
        for j in machines_of_item[i]:
            for t in periods:
                x[(i, j, t)] = model.add_variable(
                    lb=0.0, name=f"x_{i}_{j}_{t}"
                )
                y[(i, j, t)] = model.add_variable(
                    domain=poi.VariableDomain.Binary, name=f"y_{i}_{j}_{t}"
                )

    s = {}
    b = {}
    for i in items:
        for t in periods:
            s[(i, t)] = model.add_variable(lb=0.0, name=f"s_{i}_{t}")
            b[(i, t)] = model.add_variable(lb=0.0, name=f"b_{i}_{t}")

    return {"x": x, "y": y, "s": s, "b": b}


def add_position_vars(model, data: dict) -> dict:
    """Variáveis de atribuição item-posição do modelo long chain: w[i, k]."""
    items = data["items"]
    positions = data["positions"]

    w = {}
    for i in items:
        for k in positions:
            w[(i, k)] = model.add_variable(
                domain=poi.VariableDomain.Binary, name=f"w_{i}_{k}"
            )

    return {"w": w}


def add_flexibility_vars(model, data: dict) -> dict:
    """Variáveis de investimento em flexibilidade: z[i, j], para todos (i, j).

    O artigo observa que, dadas as restrições (16)-(17), a condição binária de
    z pode ser relaxada; mantemos como contínua em [0, 1].
    """
    items = data["items"]
    machines = data["machines"]

    z = {}
    for i in items:
        for j in machines:
            z[(i, j)] = model.add_variable(lb=0.0, ub=1.0, name=f"z_{i}_{j}")

    return {"z": z}
