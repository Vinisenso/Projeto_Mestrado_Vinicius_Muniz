import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["GUROBI_HOME"] = r"C:\gurobi1301\win64"

import time
import traceback
import pandas as pd

from data.processed.loader import load_data, _tokenize
from proj.experiments.runner import (
    generate_experiment_scenarios,
    run_two_stage,
    run_evaluation,
    STOCHASTIC_MODELS,
)

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------

INSTANCES = [
    "data/raw/F1.DAT",
    "data/raw/G51.DAT",
    "data/raw/G56.DAT",
]

K_VALUES        = [2, 5, 10, 50]
K_EVAL          = 100
FACTOR          = 0.2
SEED_TRAIN      = 0
SEED_EVAL       = 1
SOLVER          = "gurobi"
SOLVER_TIME_LIMIT_S = 1800.0   # time limit per individual optimisation (seconds)
SOLVER_MIP_GAP      = 0.005    # relative optimality gap (0.005 = 0.5%)
SAVE_LP         = False
REGENERATE      = True
MODELS          = ["flex", "chain"]
RUN_SAA         = True
RUN_EVALUATION  = True
ROOT            = "experiments"

CAP_VALUES      = [140, 100, 60]
FMAX_METHODS    = ["1.5n", "2n", "n2"]

# Maximum execution time in minutes — only used if USE_TIME_LIMIT=True
USE_TIME_LIMIT  = True
TIME_LIMIT_MIN  = 20 * 60  # 20 hours

PROGRESS_FILE   = os.path.join(ROOT, "progress.xlsx")

# ---------------------------------------------------------------------------
# Progress helpers
# ---------------------------------------------------------------------------

PROGRESS_COLS = ["Arquivo", "Modelo", "K", "CAP", "FMAX", "SAA", "Evaluation"]


def _load_progress() -> pd.DataFrame:
    if os.path.exists(PROGRESS_FILE):
        return pd.read_excel(PROGRESS_FILE, dtype={"SAA": int, "Evaluation": int})
    return pd.DataFrame(columns=PROGRESS_COLS)


def _save_progress(df: pd.DataFrame) -> None:
    os.makedirs(ROOT, exist_ok=True)
    df.to_excel(PROGRESS_FILE, index=False)


def _get_row(df: pd.DataFrame, arquivo: str, modelo: str, k: int,
             cap: float, fmax: float) -> pd.Series | None:
    mask = (
        (df["Arquivo"] == arquivo) &
        (df["Modelo"]  == modelo)  &
        (df["K"]       == k)       &
        (df["CAP"]     == cap)     &
        (df["FMAX"]    == fmax)
    )
    rows = df[mask]
    return rows.iloc[0] if len(rows) else None


def _upsert_row(df: pd.DataFrame, arquivo: str, modelo: str, k: int,
                cap: float, fmax: float, saa: int, evaluation: int) -> pd.DataFrame:
    mask = (
        (df["Arquivo"] == arquivo) &
        (df["Modelo"]  == modelo)  &
        (df["K"]       == k)       &
        (df["CAP"]     == cap)     &
        (df["FMAX"]    == fmax)
    )
    if mask.any():
        df.loc[mask, "SAA"]        = saa
        df.loc[mask, "Evaluation"] = evaluation
    else:
        new_row = pd.DataFrame([{
            "Arquivo": arquivo, "Modelo": modelo, "K": k,
            "CAP": cap, "FMAX": fmax, "SAA": saa, "Evaluation": evaluation,
        }])
        df = pd.concat([df, new_row], ignore_index=True)
    return df


def _time_exceeded(t_start: float) -> bool:
    """Returns True if the time limit has been reached and USE_TIME_LIMIT=True."""
    if not USE_TIME_LIMIT:
        return False
    return (time.time() - t_start) >= TIME_LIMIT_MIN * 60


def _elapsed_str(t_start: float) -> str:
    secs = int(time.time() - t_start)
    return f"{secs // 60}m{secs % 60:02d}s"


def _elapsed_min(t_start: float) -> float:
    return (time.time() - t_start) / 60.0


def _print_run_header(phase: str, arquivo: str, modelo: str, k: int,
                      cap: float, fmax: float, t_start: float) -> None:
    """Print a traceability header before each optimisation run."""
    elapsed = _elapsed_min(t_start)
    print(
        f"\n    {'─'*52}\n"
        f"    Phase      : {phase}\n"
        f"    Instance   : {arquivo}\n"
        f"    Model      : {modelo}\n"
        f"    K          : {k}\n"
        f"    CAP        : {cap}\n"
        f"    FMAX       : {fmax:g}\n"
        f"    Elapsed    : {elapsed:.1f} min\n"
        f"    {'─'*52}"
    )


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

valid    = set(STOCHASTIC_MODELS)
selected = [m for m in MODELS if m in valid]

progress = _load_progress()
t_start  = time.time()
stopped_by_time = False

# ---------------------------------------------------------------------------
# Phase 1 — generate scenarios for all instances before optimising
# ---------------------------------------------------------------------------

for filename in INSTANCES:
    n_items       = int(_tokenize(filename)[0])
    instance_name = os.path.splitext(os.path.basename(filename))[0]
    nominal_data  = load_data(filename, n_machines=n_items)
    scen_base     = os.path.join(ROOT, f"Exp_{instance_name}", "scenarios")

    if REGENERATE or not os.path.isdir(scen_base):
        print(f"\n--- Phase 1: Generating scenarios for {instance_name} ---")
        generate_experiment_scenarios(
            nominal_data, instance_name, K_VALUES, K_EVAL,
            factor=FACTOR, seed_train=SEED_TRAIN, seed_eval=SEED_EVAL, root=ROOT,
        )
    else:
        print(f"\n--- Phase 1: {instance_name} — scenarios already exist, skipping ---")

# ---------------------------------------------------------------------------
# Phases 2 and 3 — outer loop over K, then instance, then (cap x fmax)
# Order: K=2 for everything → K=5 for everything → ... → K=50 for everything
# Within each combination: SAA immediately followed by Evaluation
# ---------------------------------------------------------------------------

for k in K_VALUES:
    if stopped_by_time:
        break

    print(f"\n{'='*60}")
    print(f"K = {k}")
    print(f"{'='*60}")

    for filename in INSTANCES:
        if stopped_by_time:
            break

        n_items       = int(_tokenize(filename)[0])
        instance_name = os.path.splitext(os.path.basename(filename))[0]

        for cap in CAP_VALUES:
            if stopped_by_time:
                break
            for fmax_method in FMAX_METHODS:
                if stopped_by_time:
                    break

                data     = load_data(filename, n_machines=n_items,
                                     cap_per_machine=float(cap), fmax_method=fmax_method)
                fmax_val = data["fmax_value"]

                print(f"\n  >> K={k} | {instance_name} | Cap={cap} | "
                      f"Fmax={fmax_method} ({fmax_val:g})")

                ts_results: dict = {k: {}}

                # ---- SAA (per model) ------------------------------------
                for model_name in selected:
                    if stopped_by_time:
                        break

                    if not RUN_SAA:
                        break

                    row = _get_row(progress, instance_name, model_name,
                                   k, float(cap), fmax_val)

                    # Check the SAA metrics file on disk (source of truth for resume)
                    cap_str_saa   = f"C{int(cap)}"
                    fmax_str_saa  = f"FMax{fmax_val:g}"
                    prefix_saa    = f"{instance_name}_{cap_str_saa}_{fmax_str_saa}"
                    ts_dir_saa    = os.path.join(ROOT, f"Exp_{instance_name}",
                                                 "results", f"K{k}_results", "two_stage")
                    saa_on_disk   = os.path.isfile(
                        os.path.join(ts_dir_saa, f"{prefix_saa}_{model_name}_metrics.csv")
                    )

                    excel_saa_done = row is not None and int(row["SAA"]) == 1

                    if excel_saa_done or saa_on_disk:
                        print(f"    [SAA] {model_name} K={k} — already completed, skipping.")
                        # Sync Excel if the metrics file exists but Excel is behind
                        if saa_on_disk and not excel_saa_done:
                            current_eval = int(row["Evaluation"]) if row is not None else 0
                            progress = _upsert_row(
                                progress, instance_name, model_name,
                                k, float(cap), fmax_val,
                                saa=1, evaluation=current_eval,
                            )
                            _save_progress(progress)
                        continue

                    if _time_exceeded(t_start):
                        print(f"    [TIME] Limit reached before SAA "
                              f"{model_name} K={k}. Stopping.")
                        stopped_by_time = True
                        break

                    active       = {model_name: STOCHASTIC_MODELS[model_name]}
                    current_eval = int(row["Evaluation"]) if row is not None else 0
                    _print_run_header("SAA", instance_name, model_name,
                                      k, float(cap), fmax_val, t_start)
                    try:
                        result = run_two_stage(
                            data, instance_name, [k],
                            solver=SOLVER, save_lp=SAVE_LP, root=ROOT,
                            active_models=active,
                            time_limit_s=SOLVER_TIME_LIMIT_S,
                            mip_rel_gap=SOLVER_MIP_GAP,
                        )
                        ts_results[k][model_name] = result[k][model_name]
                        progress = _upsert_row(
                            progress, instance_name, model_name,
                            k, float(cap), fmax_val,
                            saa=1, evaluation=current_eval,
                        )
                        _save_progress(progress)
                        print(f"    [SAA] {model_name} K={k} completed "
                              f"| t={_elapsed_str(t_start)}")
                    except Exception:
                        print(f"    [ERROR] SAA {model_name} K={k}:")
                        traceback.print_exc()
                        progress = _upsert_row(
                            progress, instance_name, model_name,
                            k, float(cap), fmax_val,
                            saa=0, evaluation=current_eval,
                        )
                        _save_progress(progress)

                # ---- Evaluation (per model) — immediately after SAA -------------
                for model_name in selected:
                    if stopped_by_time:
                        break

                    if not RUN_EVALUATION:
                        break

                    row = _get_row(progress, instance_name, model_name,
                                   k, float(cap), fmax_val)

                    if row is None or int(row["SAA"]) != 1:
                        print(f"    [Eval] {model_name} K={k} — SAA not completed, skipping.")
                        continue

                    # Count completed scenarios from disk (source of truth for resume)
                    cap_str_chk  = f"C{int(cap)}"
                    fmax_str_chk = f"FMax{fmax_val:g}"
                    prefix_chk   = f"{instance_name}_{cap_str_chk}_{fmax_str_chk}"
                    eval_dir_chk = os.path.join(ROOT, f"Exp_{instance_name}",
                                                "results", f"K{k}_results", "evaluation")
                    done = len([
                        f for f in os.listdir(eval_dir_chk)
                        if f.startswith(f"{prefix_chk}_{model_name}_scenario_")
                           and f.endswith(".csv")
                    ]) if os.path.isdir(eval_dir_chk) else 0

                    if done >= K_EVAL:
                        print(f"    [Eval] {model_name} K={k} — already completed "
                              f"({done}/{K_EVAL}), skipping.")
                        # Sync Excel if it's behind
                        if row is None or int(row["Evaluation"]) < K_EVAL:
                            progress = _upsert_row(
                                progress, instance_name, model_name,
                                k, float(cap), fmax_val, saa=1, evaluation=done,
                            )
                            _save_progress(progress)
                        continue

                    if _time_exceeded(t_start):
                        print(f"    [TIME] Limit reached before Eval "
                              f"{model_name} K={k}. Stopping.")
                        stopped_by_time = True
                        break

                    active = {model_name: STOCHASTIC_MODELS[model_name]}
                    start  = {k: {model_name: done}}

                    _print_run_header("Evaluation", instance_name, model_name,
                                      k, float(cap), fmax_val, t_start)
                    if done > 0:
                        print(f"    Resuming from scenario {done} ({done}/{K_EVAL} already done).")
                    try:
                        run_evaluation(
                            data, instance_name, [k],
                            two_stage_results=ts_results if ts_results.get(k, {}).get(model_name) else None,
                            solver=SOLVER, save_lp=SAVE_LP, root=ROOT,
                            active_models=active,
                            eval_scenario_start=start,
                            time_limit_s=SOLVER_TIME_LIMIT_S,
                            mip_rel_gap=SOLVER_MIP_GAP,
                        )
                        progress = _upsert_row(
                            progress, instance_name, model_name,
                            k, float(cap), fmax_val,
                            saa=1, evaluation=K_EVAL,
                        )
                        _save_progress(progress)
                        print(f"    [Eval] {model_name} K={k} completed "
                              f"| t={_elapsed_str(t_start)}")
                    except Exception:
                        completed = len([
                            f for f in os.listdir(eval_dir_chk)
                            if f.startswith(f"{prefix_chk}_{model_name}_scenario_")
                               and f.endswith(".csv")
                        ]) if os.path.isdir(eval_dir_chk) else done

                        print(f"    [ERROR] Eval {model_name} K={k} "
                              f"(completed: {completed}/{K_EVAL}) | t={_elapsed_str(t_start)}:")
                        traceback.print_exc()
                        progress = _upsert_row(
                            progress, instance_name, model_name,
                            k, float(cap), fmax_val,
                            saa=1, evaluation=completed,
                        )
                        _save_progress(progress)

# ---------------------------------------------------------------------------
# Finalisation
# ---------------------------------------------------------------------------

total_elapsed = _elapsed_str(t_start)

print(f"\n{'='*60}")
if stopped_by_time:
    print(f"Execution interrupted by time limit ({TIME_LIMIT_MIN}min / USE_TIME_LIMIT=True).")
else:
    print("Experiment finished.")
print(f"Total time: {total_elapsed}")
print(f"Progress saved to: {PROGRESS_FILE}")
print(f"{'='*60}")

print("\nProgress summary:")
print(progress.to_string(index=False))
_save_progress(progress)
