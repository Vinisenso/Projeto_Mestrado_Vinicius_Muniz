"""Generation and persistence of demand scenarios for the experiment framework.

Scenarios are stored as CSV files, one file per scenario, under:
    experiments/Exp_{instance}/scenarios/K{n}/scenario_{p}.csv
    experiments/Exp_{instance}/scenarios/K_evaluation/scenario_{p}.csv

Each CSV has one row per (item, period) with columns: item, period, demand.
The scenario metadata (id, prob, factor, seed) is stored in the filename's
companion header rows so the dict can be fully reconstructed on load.
"""

import csv
import os

from proj.data import sample_demand_uniform


# ---------------------------------------------------------------------------
# Save / load individual scenarios
# ---------------------------------------------------------------------------

def save_scenario(scenario: dict, path: str) -> None:
    """Persist a single scenario dict to a CSV file.

    Saves only the demand values (item, period, demand). All other fields
    (costs, capacity, sets) come from the base instance at load time.

    Args:
        scenario: scenario dict as returned by sample_demand_uniform.
        path:     full path to the .csv file to write.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    demand = scenario["demand"]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "period", "demand",
                         "scenario_id", "scenario_prob"])
        prob = scenario.get("scenario_prob", float("nan"))
        sid  = scenario.get("scenario_id", -1)
        for (i, t), d in sorted(demand.items()):
            writer.writerow([i, t, d, sid, prob])


def load_scenario(path: str, base_data: dict) -> dict:
    """Reconstruct a scenario dict from a CSV file.

    Merges the saved demand values with base_data (costs, capacity, sets),
    exactly mirroring the output of sample_demand_uniform.

    Args:
        path:      full path to the .csv scenario file.
        base_data: nominal data dict (make_dummy_data / load_data output).

    Returns:
        Scenario dict compatible with any build() or build_stochastic().
    """
    demand = {}
    scenario_id = -1
    scenario_prob = float("nan")

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            i = int(row["item"])
            t = int(row["period"])
            demand[(i, t)] = float(row["demand"])
            scenario_id   = int(row["scenario_id"])
            scenario_prob = float(row["scenario_prob"])

    from proj.data import _cumulative_demand
    items   = base_data["items"]
    periods = base_data["periods"]

    scenario = dict(base_data)
    scenario["demand"]        = demand
    scenario["sd"]            = _cumulative_demand(demand, items, periods)
    scenario["scenario_id"]   = scenario_id
    scenario["scenario_prob"] = scenario_prob
    return scenario


# ---------------------------------------------------------------------------
# Batch generation for an experiment
# ---------------------------------------------------------------------------

def generate_scenarios(
    base_data: dict,
    instance_name: str,
    k_values: list[int],
    k_eval: int,
    factor: float = 0.2,
    seed_train: int | None = 0,
    seed_eval: int | None = 1,
    root: str = "experiments",
) -> dict[str, str]:
    """Generate and save all scenario sets for one experiment instance.

    Creates:
        {root}/Exp_{instance_name}/scenarios/K{k}/scenario_{p}.csv
        {root}/Exp_{instance_name}/scenarios/K_evaluation/scenario_{p}.csv

    Args:
        base_data:     nominal instance data dict.
        instance_name: name used for the experiment folder (e.g. "F1").
        k_values:      list of training set sizes (e.g. [5, 10, 20]).
        k_eval:        number of evaluation scenarios (K').
        factor:        symmetric demand spread ±factor (default 0.2).
        seed_train:    RNG seed for training scenario generation.
        seed_eval:     RNG seed for evaluation scenario generation.
        root:          root folder for experiments (default "experiments").

    Returns:
        Dict mapping set name to folder path, e.g.
        {"K5": "experiments/Exp_F1/scenarios/K5", "K_evaluation": ...}.
    """
    base_dir = os.path.join(root, f"Exp_{instance_name}", "scenarios")
    paths = {}

    # --- Training sets ---
    for k in k_values:
        folder = os.path.join(base_dir, f"K{k}")
        scenarios = sample_demand_uniform(
            base_data, k, factor=factor, seed=seed_train
        )
        for scenario in scenarios:
            p = scenario["scenario_id"]
            save_scenario(scenario, os.path.join(folder, f"scenario_{p}.csv"))
        paths[f"K{k}"] = folder

    # --- Evaluation set ---
    eval_folder = os.path.join(base_dir, "K_evaluation")
    eval_scenarios = sample_demand_uniform(
        base_data, k_eval, factor=factor, seed=seed_eval
    )
    for scenario in eval_scenarios:
        p = scenario["scenario_id"]
        save_scenario(scenario, os.path.join(eval_folder, f"scenario_{p}.csv"))
    paths["K_evaluation"] = eval_folder

    return paths


def load_scenario_set(folder: str, base_data: dict) -> list[dict]:
    """Load all scenario CSVs from a folder, sorted by scenario id.

    Args:
        folder:    path to a K{n}/ or K_evaluation/ folder.
        base_data: nominal instance data dict.

    Returns:
        List of scenario dicts sorted by scenario_id.
    """
    files = sorted(
        f for f in os.listdir(folder) if f.startswith("scenario_") and f.endswith(".csv")
    )
    return [load_scenario(os.path.join(folder, f), base_data) for f in files]
