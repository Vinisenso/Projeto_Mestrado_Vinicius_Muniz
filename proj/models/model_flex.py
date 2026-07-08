"""Modelo 3 — flexibilidade como variável de decisão.

Eqs. (7)-(10), (15)-(18). Reutiliza a base operacional do Modelo 1 e acrescenta
as variáveis de investimento z[i,j], a ligação setup-flexibilidade (16) e o
orçamento global (17). Não usa as variáveis de posição do long chain.
"""

from pyoptinterface import highs

from .variables import add_base_vars, add_flexibility_vars
from .constraints import (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
    add_flexibility_link_constraints,
    add_budget_constraint,
)
from .objective import set_objective


def build(data: dict):
    model = highs.Model()

    v = {}
    v.update(add_base_vars(model, data))
    v.update(add_flexibility_vars(model, data))

    add_balance_constraints(model, data, v)
    add_lotsize_constraints(model, data, v)
    add_capacity_constraints(model, data, v)
    add_flexibility_link_constraints(model, data, v)
    add_budget_constraint(model, data, v)

    set_objective(model, data, v)
    return model, v
