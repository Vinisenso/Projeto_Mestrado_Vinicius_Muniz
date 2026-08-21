"""Entry point: solves the three lot sizing models over a dataset.

Flow per dataset: get data -> build model -> save .lp -> optimize -> post-process.

Data sources
------------
- Dummy:  make_dummy_data() — small synthetic instance for quick tests.
- Real:   load_real_instances(filenames, n_machines) loads .DAT files from
          Trigeiro (1989) via data/processed/loader.py.
          n_machines defaults to n_items (project premise for chain/flex),
          which is inferred from each file automatically when None.
"""

import os

import pandas as pd

from proj.data import make_dummy_data, sample_demand_uniform
from proj.models import model_base, model_chain, model_flex
from proj.models.solver import solver_setup, solve_lp_relaxation, count_model_size
from proj.results import (
    model_base as results_base,
    model_chain as results_chain,
    model_flex as results_flex,
)
from proj.results.common import collect_performance_metrics

LP_OUTPUT_DIR = "outputs"

# Each entry links an orchestrator to its deterministic and stochastic
# results extractors. The stochastic extractors have model-specific names,
# so the function is stored explicitly here.
MODELS = {
    "base":  (model_base,  results_base,  results_base.extract_stochastic_base),
    "chain": (model_chain, results_chain, results_chain.extract_stochastic_chain),
    "flex":  (model_flex,  results_flex,  results_flex.extract_stochastic_flex),
}


def load_real_instances(
    filenames: list[str],
    n_machines: int | None = None,
) -> list[dict]:
    """Load real Trigeiro (1989) instances from .DAT files.

    Args:
        filenames:  list of paths to .DAT files (e.g. ["data/raw/G10.DAT"]).
        n_machines: number of parallel machines. When None, defaults to n_items
                    (the project premise for chain and flex models), inferred
                    from the first token pair of each file.

    Returns:
        List of data dicts ready for any build() or sample_demand_uniform().
    """
    from data.processed.loader import load_data, _tokenize

    datasets = []
    for filename in filenames:
        if n_machines is None:
            n_items = int(_tokenize(filename)[0])
            n_mach = n_items
        else:
            n_mach = n_machines
        datasets.append(load_data(filename, n_mach))
    return datasets


def run_model(
    name: str,
    data: dict,
    filename: str = "unknown",
    d_idx: int = 0,
    save_lp: bool = True,
    solver: str = "highs",
    stochastic: bool = False,
    scenarios: list[dict] | None = None,
) -> tuple[dict, dict]:
    """Build, optimize and post-process a model by name.

    Args:
        filename:   source data file name, recorded in the metrics CSV.
        save_lp:    if True, writes the .lp file before optimizing.
        solver:     optimization backend, "highs" (default) or "gurobi".
        stochastic: if True, builds the deterministic-equivalent (extensive)
                    two-stage model over `scenarios` instead of the
                    deterministic model over `data`.
        scenarios:  list of scenario dicts (required when stochastic=True).

    Returns:
        (frames, metrics) where frames is {df_name: DataFrame} and metrics is
        the performance metrics dict for this run.
    """
    builder, extractor, extract_stochastic_fn = MODELS[name]

    if stochastic:
        if not scenarios:
            raise ValueError("stochastic=True requires a non-empty scenarios list.")
        model, v = builder.build_stochastic(scenarios, solver=solver)
    else:
        model, v = builder.build(data, solver=solver)

    solver_setup(model, solver)
    if save_lp:
        os.makedirs(LP_OUTPUT_DIR, exist_ok=True)
        suffix = "stoch" if stochastic else "det"
        lp_path = os.path.join(LP_OUTPUT_DIR, f"model_{name}_{suffix}_dataset{d_idx}.lp")
        model.write(lp_path)

    size = count_model_size(model, v)
    lp_obj = solve_lp_relaxation(model, v)
    model.optimize()

    if stochastic:
        frames = extract_stochastic_fn(model, v, scenarios)
    else:
        frames = extractor.extract(model, v, data)

    metrics = collect_performance_metrics(model, filename, name, lp_obj, model_size=size)
    metrics["stochastic"] = stochastic
    metrics["n_scenarios"] = len(scenarios) if stochastic else 0
    return frames, metrics


METRICS_CSV = "outputs/metrics.csv"


def run(
    datasets: list[dict] | None = None,
    filenames: list[str] | None = None,
    n_machines: int | None = None,
    save_lp: bool = True,
    solver: str = "highs",
    stochastic: bool = False,
    n_scenarios: int = 5,
    factor: float = 0.2,
    seed: int | None = None,
) -> dict:
    """Run all models for each dataset and return the results.

    Data source (mutually exclusive; datasets takes priority):
        datasets:   pre-built list of data dicts (e.g. from make_dummy_data or
                    sample_demand_uniform). If None and filenames is also None,
                    falls back to the dummy instance.
        filenames:  list of .DAT file paths to load as real instances.
        n_machines: passed to load_real_instances (default: n_items per file).

    Args:
        save_lp:     forwarded to run_model (see there).
        solver:      "highs" (default) or "gurobi".
        stochastic:  if True, each base instance is expanded into n_scenarios
                     demand scenarios via sample_demand_uniform and solved as a
                     two-stage deterministic-equivalent model.
        n_scenarios: number of demand scenarios per instance (default 5).
        factor:      symmetric demand spread for the scenarios (default 0.2).
        seed:        RNG seed for scenario generation (reproducibility).

    Returns:
        {dataset_index: {model_name: {df_name: DataFrame}}}.
        Also writes outputs/metrics.csv with one row per (dataset, model).
    """
    if datasets is not None:
        source_names = [f"dataset_{i}" for i in range(len(datasets))]
    elif filenames is not None:
        datasets = load_real_instances(filenames, n_machines)
        source_names = [os.path.basename(f) for f in filenames]
    else:
        datasets = [make_dummy_data()]
        source_names = ["dummy"]

    all_results = {}
    all_metrics = []
    for d_idx, (data, fname) in enumerate(zip(datasets, source_names)):
        scenarios = (
            sample_demand_uniform(data, n_scenarios, factor=factor, seed=seed)
            if stochastic
            else None
        )
        all_results[d_idx] = {}
        for name in MODELS:
            frames, metrics = run_model(
                name, data, filename=fname, d_idx=d_idx,
                save_lp=save_lp, solver=solver,
                stochastic=stochastic, scenarios=scenarios,
            )
            all_results[d_idx][name] = frames
            all_metrics.append(metrics)

    os.makedirs(os.path.dirname(METRICS_CSV), exist_ok=True)
    pd.DataFrame(all_metrics).to_csv(METRICS_CSV, index=False)

    return all_results


if __name__ == "__main__":
    run(datasets=None, filenames=["data/raw/F1.DAT"], n_machines=None, save_lp=True)
    metrics_df = pd.read_csv(METRICS_CSV)
    print(metrics_df.to_string(index=False))
