"""Modelo 2 — melhor configuração long chain.

Eqs. (7)-(15). Reutiliza toda a base operacional do Modelo 1 e acrescenta as
variáveis de posição w[i,k] e as restrições que impõem a estrutura de long
chain (11) e a atribuição biunívoca item-posição (12)-(13). O modelo decide
qual item ocupa qual posição dentro da cadeia imposta por K_j.
"""

from pyoptinterface import highs

from .variables import add_base_vars, add_position_vars
from .constraints import (
    add_balance_constraints,
    add_lotsize_constraints,
    add_capacity_constraints,
    add_chain_link_constraints,
    add_assignment_constraints,
)
from .objective import set_objective


def build(data: dict):
    model = highs.Model()

    v = {}
    v.update(add_base_vars(model, data))
    v.update(add_position_vars(model, data))

    add_balance_constraints(model, data, v)
    add_lotsize_constraints(model, data, v)
    add_capacity_constraints(model, data, v)
    add_chain_link_constraints(model, data, v)
    add_assignment_constraints(model, data, v)

    set_objective(model, data, v)
    return model, v
