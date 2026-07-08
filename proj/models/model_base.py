"""Modelo 1 — lot sizing em máquinas paralelas com flexibilidade limitada fixa.

Eqs. (1)-(6). A flexibilidade é dada pelos conjuntos I_j / J_i; o modelo apenas
decide a produção. É a base operacional reutilizada pelos outros dois modelos.
"""

from pyoptinterface import highs

from .variables import add_base_vars
from .constraints import (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
)
from .objective import set_objective


def build(data: dict):
    model = highs.Model()

    v = {}
    v.update(add_base_vars(model, data))

    add_balance_constraints(model, data, v)
    add_lotsize_constraints(model, data, v)
    add_capacity_constraints(model, data, v)

    set_objective(model, data, v)
    return model, v
