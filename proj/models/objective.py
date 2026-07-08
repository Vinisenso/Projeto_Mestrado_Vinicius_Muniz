"""Função objetivo dos modelos de lot sizing (comum aos três).

Eq. (1)/(7): minimizar custo total de setup, produção, estoque e backlog.

    Min  sum_{i,j,t} ( sc[i,j,t]*y[i,j,t] + vc[i,j,t]*x[i,j,t] )
       + sum_{i,t}   ( hc[i,t]*s[i,t]     + bc[i,t]*b[i,t]     )
"""

import pyoptinterface as poi


def set_objective(model, data: dict, v: dict) -> None:
    items = data["items"]
    periods = data["periods"]
    machines_of_item = data["machines_of_item"]
    sc, vc, hc, bc = data["sc"], data["vc"], data["hc"], data["bc"]
    x, y, s, b = v["x"], v["y"], v["s"], v["b"]

    setup_prod = poi.quicksum(
        sc[(i, j, t)] * y[(i, j, t)] + vc[(i, j, t)] * x[(i, j, t)]
        for i in items
        for j in machines_of_item[i]
        for t in periods
    )
    inv_backlog = poi.quicksum(
        hc[(i, t)] * s[(i, t)] + bc[(i, t)] * b[(i, t)]
        for i in items
        for t in periods
    )

    model.set_objective(setup_prod + inv_backlog, poi.ObjectiveSense.Minimize)
