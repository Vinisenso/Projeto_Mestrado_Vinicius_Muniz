"""Loading and generation of the input data for the lot sizing models.

The data is represented by a dictionary with the sets, parameters and
flexibility structures that the models consume. While there are no real
instances (e.g. F/G sets from Trigeiro et al.), `make_dummy_data` generates a
small, deterministic instance for end-to-end testing.

Two-stage stochastic optimization
---------------------------------
The demand d[i,t] is treated as an uncertain parameter. `sample_demand_uniform`
generates N equiprobable scenarios sampled from Uniform(d_min, d_max), where the
bounds are derived from factors applied to the nominal demand. Each scenario is
a self-contained dict — it can be passed directly to any `build()` or stacked
into `datasets` for `run()`.
"""

import random


def make_dummy_data() -> dict:
    """Small dummy instance: 2 items, 2 machines, 2 periods, 2 positions.

    All item-machine and position-machine combinations are allowed (full
    flexibility as baseline). Values chosen to produce a non-trivial solution
    (tight capacity generates some backlog/inventory).
    """
    items = [1, 2]
    machines = [1, 2]
    periods = [1, 2]
    positions = [1, 2]  # K: item positions (used in the long chain model)

    # I_j: items that can be produced on machine j (all combinations)
    items_of_machine = {j: list(items) for j in machines}
    # J_i: machines that can produce item i (all combinations)
    machines_of_item = {i: list(machines) for i in items}

    # d[i, t]: demand of item i in period t
    demand = {
        (1, 1): 40, (1, 2): 60,
        (2, 1): 50, (2, 2): 30,
    }

    # sd[i, t]: cumulative demand from period t to the end of horizon m.
    #           used in the lot upper bound (constraints 3/9).
    sd = _cumulative_demand(demand, items, periods)

    # Costs indexed by (i, t)
    hc = {(i, t): 1.0 for i in items for t in periods}      # inventory
    bc = {(i, t): 100.0 for i in items for t in periods}    # backlog (high)

    # Costs and times indexed by (i, j, t)
    sc = {(i, j, t): 20.0 for i in items for j in machines for t in periods}   # setup
    vc = {(i, j, t): 1.0 for i in items for j in machines for t in periods}    # production
    st = {(i, j, t): 0.0 for i in items for j in machines for t in periods}    # setup time
    vt = {(i, j, t): 1.0 for i in items for j in machines for t in periods}    # production time

    # Cap[j, t]: capacity (in time units) of machine j in period t.
    #            deliberately tight to make flexibility relevant.
    cap = {(j, t): 70.0 for j in machines for t in periods}

    # --- Parameters exclusive to the flexibility-as-decision model ---
    # fc[i, j]: cost of investing in flexibility for (i, j)
    fc = {(i, j): 10.0 for i in items for j in machines}
    fmax = 40.0  # global flexibility budget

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
    """sd[i, t] = sum of d[i, t'] for t' from t to the last period."""
    last = periods[-1]
    sd = {}
    for i in items:
        for t in periods:
            sd[(i, t)] = sum(
                demand[(i, tau)] for tau in periods if t <= tau <= last
            )
    return sd


def sample_demand_uniform(
    base_data: dict,
    n_scenarios: int = 5,
    *,
    factor: float = 0.2,
    seed: int | None = None,
) -> list[dict]:
    """Generate N demand scenarios sampled from Uniform(d_min, d_max).

    For each pair (i, t), the symmetric bounds around the nominal demand are:
        d_min[i,t] = (1 - factor) * d_nominal[i,t]
        d_max[i,t] = (1 + factor) * d_nominal[i,t]

    Each scenario is a full dict — a shallow copy of base_data with 'demand' and
    'sd' replaced — and can be passed directly to any build() or stacked into
    datasets for run(). The scenarios are equiprobable (prob=1/N).

    Args:
        base_data:   reference nominal data (output of make_dummy_data or
                     load_data).
        n_scenarios: number of scenarios to generate (default 5).
        factor:      symmetric spread around the nominal demand, as a fraction
                     (default 0.2 = ±20%). The interval is
                     [(1-factor)·d, (1+factor)·d].
        seed:        seed for reproducibility. None = no fixed seed.

    Returns:
        List of n_scenarios dicts, each with the additional keys 'scenario_id'
        (integer 0..N-1) and 'scenario_prob' (float = 1/N).
    """
    rng = random.Random(seed)
    items = base_data["items"]
    periods = base_data["periods"]
    nominal = base_data["demand"]
    low_factor = 1.0 - factor
    high_factor = 1.0 + factor

    scenarios = []
    for s_id in range(n_scenarios):
        demand_s = {
            (i, t): round(rng.uniform(
                low_factor * nominal[(i, t)],
                high_factor * nominal[(i, t)],
            ))
            for i in items
            for t in periods
        }
        scenario = dict(base_data)
        scenario["demand"] = demand_s
        scenario["sd"] = _cumulative_demand(demand_s, items, periods)
        scenario["scenario_id"] = s_id
        scenario["scenario_prob"] = 1.0 / n_scenarios
        scenarios.append(scenario)

    return scenarios


def load_data(path: str) -> dict:
    """Load a real instance from a file (to be implemented)."""
    raise NotImplementedError(
        "Loading of real instances is not implemented yet; "
        "use make_dummy_data() for testing."
    )
