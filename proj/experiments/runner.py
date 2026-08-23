"""Experiment runner for the two-stage stochastic lot sizing evaluation.

Experiment flow
---------------
Phase 1 — Scenario generation (run once, persisted to disk):
    generate_experiment_scenarios()

Phase 2 — Two-stage optimisation (one model per K value, per model type):
    run_two_stage()

Phase 3 — Out-of-sample evaluation (one model per evaluation scenario,
    per K value, per model type):
    run_evaluation()

Folder structure produced
-------------------------
experiments/
└── Exp_{instance}/
    ├── scenarios/
    │   ├── K5/              scenario_0.csv … scenario_4.csv
    │   ├── K10/             …
    │   └── K_evaluation/   scenario_0.csv … scenario_{K'-1}.csv
    └── results/
        ├── K5_results/
        │   ├── two_stage/   chain_metrics.csv, flex_metrics.csv
        │   └── evaluation/  chain_scenario_0.csv … flex_scenario_{K'-1}.csv
        └── K10_results/
            └── …
"""

import os

import pandas as pd

from proj.experiments.scenario_generator import (
    generate_scenarios,
    load_scenario_set,
)
from proj.experiments.second_stage import (
    extract_first_stage_values,
    solve_second_stage,
)
from proj.models import model_chain, model_flex
from proj.models.solver import solver_setup, solve_lp_relaxation, count_model_size
from proj.results.common import collect_performance_metrics
from proj.results.model_chain import extract_stochastic_chain
from proj.results.model_flex import extract_stochastic_flex

STOCHASTIC_MODELS = {
    "chain": (model_chain, extract_stochastic_chain),
    "flex":  (model_flex,  extract_stochastic_flex),
}


# ---------------------------------------------------------------------------
# Phase 1 — Scenario generation
# ---------------------------------------------------------------------------

def generate_experiment_scenarios(
    base_data: dict,
    instance_name: str,
    k_values: list[int],
    k_eval: int,
    factor: float = 0.2,
    seed_train: int = 0,
    seed_eval: int = 1,
    root: str = "experiments",
) -> None:
    """Generate and persist all scenario sets for an experiment instance.

    Args:
        base_data:     nominal instance data dict.
        instance_name: name for the experiment folder (e.g. "F1").
        k_values:      list of training set sizes (e.g. [5, 10, 20]).
        k_eval:        number of evaluation scenarios (K').
        factor:        symmetric demand spread ±factor (default 0.2).
        seed_train:    RNG seed for training sets.
        seed_eval:     RNG seed for evaluation set (different from train).
        root:          root folder for experiments (default "experiments").
    """
    paths = generate_scenarios(
        base_data, instance_name, k_values, k_eval,
        factor=factor, seed_train=seed_train, seed_eval=seed_eval, root=root,
    )
    print(f"Scenarios generated for {instance_name}:")
    for name, path in paths.items():
        n = len([f for f in os.listdir(path) if f.endswith(".csv")])
        print(f"  {name}: {n} scenarios → {path}")


# ---------------------------------------------------------------------------
# Phase 2 — Two-stage optimisation
# ---------------------------------------------------------------------------

def run_two_stage(
    base_data: dict,
    instance_name: str,
    k_values: list[int],
    solver: str = "highs",
    save_lp: bool = False,
    root: str = "experiments",
    active_models: dict | None = None,
    time_limit_s: float = 1800.0,
    mip_rel_gap: float = 0.005,
) -> dict:
    """Solve the two-stage stochastic model for each K value and model type.

    Reads scenario CSVs from disk, builds and solves the deterministic
    equivalent, saves metrics and first-stage values to results folders.

    Args:
        base_data:     nominal instance data dict.
        instance_name: experiment instance name.
        k_values:      list of training scenario counts to run.
        solver:        optimisation backend.
        save_lp:       if True, writes .lp files for each model.
        root:          root folder for experiments.

    Returns:
        Nested dict: {k: {model_name: {"metrics": dict, "first_stage": dict}}}.
    """
    models_to_run = active_models if active_models is not None else STOCHASTIC_MODELS
    exp_dir = os.path.join(root, f"Exp_{instance_name}")
    all_results = {}

    for k in k_values:
        scenario_folder = os.path.join(exp_dir, "scenarios", f"K{k}")
        result_dir = os.path.join(exp_dir, "results", f"K{k}_results", "two_stage")
        os.makedirs(result_dir, exist_ok=True)

        scenarios = load_scenario_set(scenario_folder, base_data)
        all_results[k] = {}

        instance_info = {
            key: base_data.get(key)
            for key in ("n_items", "cap_value", "fmax_value", "fmax_premise")
        }
        cap_val  = instance_info.get("cap_value")
        fmax_val = instance_info.get("fmax_value")
        cap_str  = f"C{int(cap_val)}"  if cap_val  is not None else "C?"
        fmax_str = f"FMax{fmax_val:g}" if fmax_val is not None else "FMax?"
        file_prefix = f"{instance_name}_{cap_str}_{fmax_str}"

        for model_name, (builder, _) in models_to_run.items():
            model, v = builder.build_stochastic(scenarios, solver=solver)
            solver_setup(model, solver, time_limit_s=time_limit_s, mip_rel_gap=mip_rel_gap)

            if save_lp:
                lp_path = os.path.join(result_dir, f"{file_prefix}_{model_name}.lp")
                model.write(lp_path)

            size = count_model_size(model, v)
            lp_obj = solve_lp_relaxation(model, v)
            model.optimize()

            metrics = collect_performance_metrics(
                model, instance_name, model_name, lp_obj,
                model_size=size, instance_info=instance_info,
            )
            metrics["k_scenarios"] = k

            fs_values = extract_first_stage_values(model, v, model_name)

            # --- Persist metrics ---
            pd.DataFrame([metrics]).to_csv(
                os.path.join(result_dir, f"{file_prefix}_{model_name}_metrics.csv"), index=False
            )

            # --- Persist first-stage values ---
            fs_rows = [
                {"index_0": idx[0], "index_1": idx[1], "value": val}
                for idx, val in fs_values.items()
            ]
            pd.DataFrame(fs_rows).to_csv(
                os.path.join(result_dir, f"{file_prefix}_{model_name}_first_stage.csv"), index=False
            )

            all_results[k][model_name] = {
                "metrics":     metrics,
                "first_stage": fs_values,
            }

            print(f"  [K={k}] {model_name}: obj={metrics['objective']:.4f} "
                  f"gap={metrics['gap_pct']:.2f}% t={metrics['solve_time_s']:.1f}s")

    return all_results


# ---------------------------------------------------------------------------
# Phase 3 — Out-of-sample evaluation
# ---------------------------------------------------------------------------

def run_evaluation(
    base_data: dict,
    instance_name: str,
    k_values: list[int],
    two_stage_results: dict | None = None,
    solver: str = "highs",
    save_lp: bool = False,
    root: str = "experiments",
    active_models: dict | None = None,
    eval_scenario_start: dict | None = None,
    time_limit_s: float = 1800.0,
    mip_rel_gap: float = 0.005,
) -> dict:
    """Solve independent second-stage models for each evaluation scenario.

    For each (K value, model type, evaluation scenario): builds a recourse
    model with first-stage values fixed as parameters, solves it, and saves
    per-scenario metrics.

    Args:
        base_data:            nominal instance data dict.
        instance_name:        experiment instance name.
        k_values:             list of K values to evaluate (must have been solved
                              in Phase 2 already).
        two_stage_results:    output of run_two_stage(). If None, first-stage
                              values are loaded from disk.
        solver:               optimisation backend.
        save_lp:              if True, writes one .lp file per evaluation scenario.
        root:                 root folder for experiments.
        eval_scenario_start:  nested dict {k: {model_name: int}} with the first
                              scenario_id to process. Scenarios with id strictly
                              below this value are skipped (already done).
                              When None, all scenarios are processed.

    Returns:
        Nested dict: {k: {model_name: [metrics_per_scenario]}}.
    """
    models_to_run = active_models if active_models is not None else STOCHASTIC_MODELS
    exp_dir = os.path.join(root, f"Exp_{instance_name}")
    eval_folder = os.path.join(exp_dir, "scenarios", "K_evaluation")
    eval_scenarios = load_scenario_set(eval_folder, base_data)

    all_eval = {}

    for k in k_values:
        ts_dir = os.path.join(exp_dir, "results", f"K{k}_results", "two_stage")
        eval_dir = os.path.join(exp_dir, "results", f"K{k}_results", "evaluation")
        os.makedirs(eval_dir, exist_ok=True)

        all_eval[k] = {}

        instance_info = {
            key: base_data.get(key)
            for key in ("n_items", "cap_value", "fmax_value", "fmax_premise")
        }
        cap_val  = instance_info.get("cap_value")
        fmax_val = instance_info.get("fmax_value")
        cap_str  = f"C{int(cap_val)}"  if cap_val  is not None else "C?"
        fmax_str = f"FMax{fmax_val:g}" if fmax_val is not None else "FMax?"
        file_prefix = f"{instance_name}_{cap_str}_{fmax_str}"

        for model_name in models_to_run:
            # Load first-stage values (from memory or disk)
            if two_stage_results and k in two_stage_results and model_name in two_stage_results[k]:
                fs_values = two_stage_results[k][model_name]["first_stage"]
            else:
                fs_values = _load_first_stage_from_disk(
                    os.path.join(ts_dir, f"{file_prefix}_{model_name}_first_stage.csv")
                )

            start = (eval_scenario_start or {}).get(k, {}).get(model_name, 0)

            # Collect IDs already on disk so resume skips exact files (not count-based)
            done_ids: set[int] = set()
            if start > 0:
                for fname in os.listdir(eval_dir):
                    if (fname.startswith(f"{file_prefix}_{model_name}_scenario_")
                            and fname.endswith(".csv")):
                        try:
                            sid = int(fname.split("_scenario_")[1].replace(".csv", ""))
                            done_ids.add(sid)
                        except ValueError:
                            pass

            # Load already-completed scenario metrics for a complete summary
            scenario_metrics: list[dict] = []
            if done_ids:
                for fname in sorted(
                    f for f in os.listdir(eval_dir)
                    if f.startswith(f"{file_prefix}_{model_name}_scenario_") and f.endswith(".csv")
                ):
                    try:
                        row_df = pd.read_csv(os.path.join(eval_dir, fname))
                        scenario_metrics.extend(row_df.to_dict("records"))
                    except Exception:
                        pass

            for scenario in eval_scenarios:
                p = scenario["scenario_id"]
                if p in done_ids:
                    continue
                metrics = solve_second_stage(
                    scenario, fs_values, model_name,
                    filename=instance_name, solver=solver,
                    save_lp=save_lp, lp_dir=eval_dir,
                    instance_info=instance_info,
                    lp_prefix=file_prefix,
                    time_limit_s=time_limit_s,
                    mip_rel_gap=mip_rel_gap,
                )
                metrics["k_scenarios"] = k

                pd.DataFrame([metrics]).to_csv(
                    os.path.join(eval_dir, f"{file_prefix}_{model_name}_scenario_{p}.csv"),
                    index=False,
                )
                scenario_metrics.append(metrics)

            # Summary across all evaluation scenarios (including previously completed ones)
            summary_df = pd.DataFrame(scenario_metrics)
            summary_df.to_csv(
                os.path.join(eval_dir, f"{file_prefix}_{model_name}_summary.csv"), index=False
            )

            mean_obj = summary_df["objective"].mean() if not summary_df.empty else float("nan")
            print(f"  [K={k}] {model_name} eval: mean_obj={mean_obj:.4f} "
                  f"over {len(summary_df)} scenarios")

            all_eval[k][model_name] = scenario_metrics

    return all_eval


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_first_stage_from_disk(path: str) -> dict:
    """Load first-stage values from CSV written by run_two_stage."""
    df = pd.read_csv(path)
    return {
        (int(row["index_0"]), int(row["index_1"])): float(row["value"])
        for _, row in df.iterrows()
    }


# ---------------------------------------------------------------------------
# Convenience: run all phases
# ---------------------------------------------------------------------------

def run_experiment(
    base_data: dict,
    instance_name: str,
    k_values: list[int],
    k_eval: int,
    factor: float = 0.2,
    seed_train: int = 0,
    seed_eval: int = 1,
    solver: str = "highs",
    save_lp: bool = False,
    root: str = "experiments",
    regenerate_scenarios: bool = False,
    models: list[str] | None = None,
    run_saa: bool = True,
    run_evaluation_phase: bool = True,
) -> dict:
    """Run the full experiment pipeline for one instance.

    Phases:
        1. Generate scenarios (skipped if already on disk and
           regenerate_scenarios=False).
        2. SAA — solve two-stage model for each K value and selected models
           (skipped if run_saa=False).
        3. Evaluation — out-of-sample second-stage solve for each K value
           and selected models (skipped if run_evaluation_phase=False).

    Args:
        models:               list of model names to run: any subset of
                              ["chain", "flex"]. Default: both.
        run_saa:              if True, runs Phase 2 (two-stage optimisation).
        run_evaluation_phase: if True, runs Phase 3 (out-of-sample evaluation).

    Returns:
        {"two_stage": ..., "evaluation": ...} nested dicts. Keys not run are
        empty dicts.
    """
    # Validate and resolve model selection
    valid = set(STOCHASTIC_MODELS)
    selected = list(models) if models is not None else list(valid)
    unknown = set(selected) - valid
    if unknown:
        raise ValueError(
            f"Unknown model(s): {unknown}. Valid options: {valid}."
        )

    # Restrict global registry to the selected models for this run
    active_models = {k: v for k, v in STOCHASTIC_MODELS.items() if k in selected}

    scen_base = os.path.join(root, f"Exp_{instance_name}", "scenarios")
    needs_generation = regenerate_scenarios or not os.path.isdir(scen_base)

    if needs_generation:
        print(f"\n=== Phase 1: Generating scenarios for {instance_name} ===")
        generate_experiment_scenarios(
            base_data, instance_name, k_values, k_eval,
            factor=factor, seed_train=seed_train, seed_eval=seed_eval, root=root,
        )
    else:
        print(f"\n=== Phase 1: Scenarios already on disk, skipping generation ===")

    ts_results = {}
    if run_saa:
        print(f"\n=== Phase 2: SAA — two-stage optimisation "
              f"(models: {list(active_models)}) ===")
        ts_results = run_two_stage(
            base_data, instance_name, k_values,
            solver=solver, save_lp=save_lp, root=root,
            active_models=active_models,
        )

    eval_results = {}
    if run_evaluation_phase:
        print(f"\n=== Phase 3: Evaluation — out-of-sample "
              f"(models: {list(active_models)}) ===")
        eval_results = run_evaluation(
            base_data, instance_name, k_values,
            two_stage_results=ts_results, solver=solver, save_lp=save_lp,
            root=root, active_models=active_models,
        )

    return {"two_stage": ts_results, "evaluation": eval_results}
