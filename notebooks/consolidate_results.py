import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

ROOT        = "experiments"
OUTPUT_FILE = os.path.join(ROOT, "consolidated_results.xlsx")

# ---------------------------------------------------------------------------
# Reading CSV files
# ---------------------------------------------------------------------------

frames = []

for exp_dir in sorted(os.listdir(ROOT)):
    if not exp_dir.startswith("Exp_"):
        continue
    results_root = os.path.join(ROOT, exp_dir, "results")
    if not os.path.isdir(results_root):
        continue

    for k_dir in sorted(os.listdir(results_root)):
        if not k_dir.endswith("_results"):
            continue

        # --- SAA: *_metrics.csv em two_stage/ ---
        two_stage_dir = os.path.join(results_root, k_dir, "two_stage")
        if os.path.isdir(two_stage_dir):
            for f in sorted(os.listdir(two_stage_dir)):
                if f.endswith("_metrics.csv"):
                    path = os.path.join(two_stage_dir, f)
                    try:
                        df = pd.read_csv(path)
                        df.insert(0, "phase", "SAA")
                        frames.append(df)
                    except Exception as e:
                        print(f"[WARNING] Could not read {path}: {e}")

        # --- Evaluation: *_summary.csv em evaluation/ ---
        eval_dir = os.path.join(results_root, k_dir, "evaluation")
        if os.path.isdir(eval_dir):
            for f in sorted(os.listdir(eval_dir)):
                if f.endswith("_summary.csv"):
                    path = os.path.join(eval_dir, f)
                    try:
                        df = pd.read_csv(path)
                        df.insert(0, "phase", "Evaluation")
                        frames.append(df)
                    except Exception as e:
                        print(f"[WARNING] Could not read {path}: {e}")

# ---------------------------------------------------------------------------
# Concatenation
# ---------------------------------------------------------------------------

result_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

saa_count  = (result_df["phase"] == "SAA").sum()        if not result_df.empty else 0
eval_count = (result_df["phase"] == "Evaluation").sum() if not result_df.empty else 0
print(f"SAA:        {saa_count} rows")
print(f"Evaluation: {eval_count} rows")
print(f"Total:      {len(result_df)} rows from {len(frames)} files")

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

os.makedirs(ROOT, exist_ok=True)
with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
    result_df.to_excel(writer, sheet_name="Results", index=False)

print(f"\nSaved to: {OUTPUT_FILE}")
