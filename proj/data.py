"""Carregamento e geração dos dados de entrada dos modelos de lot sizing.

Os dados são representados por um dicionário com os conjuntos, parâmetros e
estruturas de flexibilidade que os modelos consomem. Enquanto não há instâncias
reais (ex.: conjuntos F/G de Trigeiro et al.), `make_dummy_data` gera uma
instância pequena e determinística para testes end-to-end.
"""


def make_dummy_data() -> dict:
    """Instância fictícia pequena: 2 itens, 2 máquinas, 2 períodos, 2 posições.

    Todas as combinações item-máquina e posição-máquina são permitidas
    (flexibilidade total como base). Valores escolhidos para produzir uma
    solução não trivial (capacidade apertada gera algum backlog/estoque).
    """
    items = [1, 2]
    machines = [1, 2]
    periods = [1, 2]
    positions = [1, 2]  # K: posições dos itens (usado no modelo long chain)

    # I_j: itens que podem ser produzidos na máquina j (todas as combinações)
    items_of_machine = {j: list(items) for j in machines}
    # J_i: máquinas que podem produzir o item i (todas as combinações)
    machines_of_item = {i: list(machines) for i in items}

    # d[i, t]: demanda do item i no período t
    demand = {
        (1, 1): 40, (1, 2): 60,
        (2, 1): 50, (2, 2): 30,
    }

    # sd[i, t]: demanda acumulada do período t até o fim do horizonte m.
    #           usada no limite superior do lote (restrições 3/9).
    sd = _cumulative_demand(demand, items, periods)

    # Custos indexados por (i, t)
    hc = {(i, t): 1.0 for i in items for t in periods}      # estoque
    bc = {(i, t): 100.0 for i in items for t in periods}    # backlog (alto)

    # Custos e tempos indexados por (i, j, t)
    sc = {(i, j, t): 20.0 for i in items for j in machines for t in periods}   # setup
    vc = {(i, j, t): 1.0 for i in items for j in machines for t in periods}    # produção
    st = {(i, j, t): 0.0 for i in items for j in machines for t in periods}    # tempo setup
    vt = {(i, j, t): 1.0 for i in items for j in machines for t in periods}    # tempo produção

    # Cap[j, t]: capacidade (em unidades de tempo) da máquina j no período t.
    #            apertada de propósito para tornar a flexibilidade relevante.
    cap = {(j, t): 70.0 for j in machines for t in periods}

    # --- Parâmetros exclusivos do modelo de flexibilidade como decisão ---
    # fc[i, j]: custo de investir em flexibilidade para (i, j)
    fc = {(i, j): 10.0 for i in items for j in machines}
    fmax = 40.0  # orçamento global de flexibilidade

    return {
        "items": items,
        "machines": machines,
        "periods": periods,
        "positions": positions,
        "items_of_machine": items_of_machine,
        "machines_of_item": machines_of_item,
        "demand": demand,
        "sd": sd,
        "hc": hc,
        "bc": bc,
        "sc": sc,
        "vc": vc,
        "st": st,
        "vt": vt,
        "cap": cap,
        "fc": fc,
        "fmax": fmax,
    }


def _cumulative_demand(demand: dict, items: list, periods: list) -> dict:
    """sd[i, t] = soma de d[i, t'] para t' de t até o último período."""
    last = periods[-1]
    sd = {}
    for i in items:
        for t in periods:
            sd[(i, t)] = sum(
                demand[(i, tau)] for tau in periods if t <= tau <= last
            )
    return sd


def load_data(path: str) -> dict:
    """Carrega uma instância real a partir de arquivo (a implementar)."""
    raise NotImplementedError(
        "Carregamento de instâncias reais ainda não implementado; "
        "use make_dummy_data() para testes."
    )
