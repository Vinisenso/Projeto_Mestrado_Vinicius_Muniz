"""Loading and preprocessing of real lot sizing instances (Trigeiro, 1989).

Each .DAT file follows the format:
    Line 1 : N  T          (n_items, n_periods)
    Line 2 : n_stages      (ignored — always 1 in the F/G set)
    Line 3 : Cap           (total capacity per period)
    N lines: Bi  hi  st  sc   (prod. time, inventory cost, setup time, setup cost)
    N×T vals: demand — T lines × N columns (period × item)
    2 lines: column labels (discarded)

The returned dictionary follows exactly the same schema as `make_dummy_data` in
proj/data.py, so it can be passed directly to any build() or to
sample_demand_uniform() to generate stochastic scenarios.

Parameters not present in the file and their defaults
------------------------------------------------------
vc  (variable production cost)  : 0.0   — not reported by Trigeiro
bc  (backlog cost)              : 300.0 — default penalty (adjustable)
fc  (flexibility cost)          : 1.0   — default for the flex model
fmax (flexibility budget)       : 100.0 — default for the flex model

Multi-machine modelling assumptions
-------------------------------------
- n_machines == n_items (project assumption for chain and flex)
- Cap per machine = Cap_file / n_machines
- All items can be produced on all machines (full flexibility as starting point;
  the flex model decides which flexibility to install)
- vt, st, sc, hc are equal for all periods and machines
"""


FMAX_METHODS = ("n_machines", "1.5n", "2n", "n2")


def load_data(
    filename: str,
    n_machines: int,
    *,
    bc_default: float = 300.0,
    vc_default: float = 0.0,
    fc_default: float = 1.0,
    fmax_method: str = "1.5n",
    cap_per_machine: float | None = None,
) -> dict:
    """Load an instance from the F/G set of Trigeiro (1989).

    Args:
        filename:        path to the .DAT file.
        n_machines:      number of parallel machines. The file capacity is
                         divided equally among them. By project assumption,
                         must equal the number of items N.
        bc_default:      backlog cost (not present in the file).
        vc_default:      variable production cost (not present in the file).
        fc_default:      unit flexibility cost for the flex model.
        fmax_method:     method to compute the flexibility budget.
                         Options: "n_machines" (= n), "1.5n" (= 1.5*n), "2n" (= 2*n),
                         "n2" (= n²).
        cap_per_machine: capacity per machine per period. If None, uses
                         cap_total_from_file / n_machines.

    Returns:
        Dict in the same format as make_dummy_data(), ready for any build().
        Also includes the keys: "n_items", "cap_value", "fmax_value", "fmax_premise".
    """
    if fmax_method not in FMAX_METHODS:
        raise ValueError(
            f"Invalid fmax_method: {fmax_method!r}. Options: {FMAX_METHODS}."
        )
    tokens = _tokenize(filename)
    idx = 0

    # --- Block 1: dimensions ---
    n_items, n_periods = int(tokens[idx]), int(tokens[idx + 1])
    idx += 2

    # --- Block 2: number of stages (ignored) ---
    idx += 1

    # --- Block 3: total capacity ---
    cap_total_file = float(tokens[idx])
    idx += 1

    # --- Block 4: per-item parameters ---
    vt_raw = {}   # production time
    hc_raw = {}   # inventory cost
    st_raw = {}   # setup time
    sc_raw = {}   # setup cost

    items = list(range(1, n_items + 1))
    for i in items:
        vt_raw[i] = float(tokens[idx])
        hc_raw[i] = float(tokens[idx + 1])
        st_raw[i] = float(tokens[idx + 2])
        sc_raw[i] = float(tokens[idx + 3])
        idx += 4

    # --- Block 5: demand matrix (T lines × N columns) ---
    # Discard the last two token blocks that are text labels
    # ("Bi", "hi", "su", "su", "time", "cost") — _tokenize already treats them
    # as separate tokens; just consume exactly N*T numeric values.
    periods = list(range(1, n_periods + 1))
    demand = {}
    for t in periods:
        for i in items:
            demand[(i, t)] = float(tokens[idx])
            idx += 1

    # --- Build sets and parameters in the project format ---
    machines = list(range(1, n_machines + 1))
    positions = list(range(1, n_items + 1))   # n_positions == n_items

    items_of_machine = {j: list(items) for j in machines}
    machines_of_item = {i: list(machines) for i in items}

    # Capacity per machine: explicit parameter or derived from the file
    cap_value = cap_per_machine if cap_per_machine is not None else cap_total_file / n_machines

    # Parameters indexed by (i, j, t) — equal for all periods and machines
    vt = {(i, j, t): vt_raw[i] for i in items for j in machines for t in periods}
    st = {(i, j, t): st_raw[i] for i in items for j in machines for t in periods}
    sc = {(i, j, t): sc_raw[i] for i in items for j in machines for t in periods}
    vc = {(i, j, t): vc_default  for i in items for j in machines for t in periods}

    # Parameters indexed by (i, t)
    hc = {(i, t): hc_raw[i] for i in items for t in periods}
    bc = {(i, t): bc_default    for i in items for t in periods}

    # Capacity per (j, t)
    cap = {(j, t): cap_value for j in machines for t in periods}

    # Flex model parameters
    fc   = {(i, j): fc_default for i in items for j in machines}
    n = n_machines
    if fmax_method == "n_machines":
        fmax_value = float(n)
        fmax_premise = f"n={n}"
    elif fmax_method == "1.5n":
        fmax_value = 1.5 * n
        fmax_premise = f"1.5*n={n}"
    elif fmax_method == "2n":
        fmax_value = 2.0 * n
        fmax_premise = f"2*n={n}"
    else:  # "n2"
        fmax_value = float(n * n)
        fmax_premise = f"n^2={n}"
    fmax = fmax_value

    sd = _cumulative_demand(demand, items, periods)

    return {
        "items":            items,
        "machines":         machines,
        "periods":          periods,
        "positions":        positions,
        "items_of_machine": items_of_machine,
        "machines_of_item": machines_of_item,
        "demand":           demand,
        "sd":               sd,
        "hc":               hc,
        "bc":               bc,
        "sc":               sc,
        "vc":               vc,
        "st":               st,
        "vt":               vt,
        "cap":              cap,
        "fc":               fc,
        "fmax":             fmax,
        # Instance metadata — propagated to the metrics
        "n_items":          n_items,
        "cap_value":        cap_value,
        "fmax_value":       fmax_value,
        "fmax_premise":     fmax_premise,
    }


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _tokenize(filename: str) -> list[str]:
    """Read the file and return a list of numeric tokens (discards labels)."""
    tokens = []
    with open(filename, encoding="latin-1") as f:
        for line in f:
            for tok in line.split():
                # Discard tokens that cannot be converted to float
                # (labels such as "Bi", "hi", "su", "time", "cost")
                try:
                    float(tok.rstrip("."))
                    tokens.append(tok)
                except ValueError:
                    pass
    return tokens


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
