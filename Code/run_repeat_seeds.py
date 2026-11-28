import csv
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

root = (
    Path.home()
    / "OneDrive/Documents/Masters Projects/DIP/Pulmonary_CT_Project"
)
code = root / "Code"
batch = root / "Experiments" / (
    "repeat_seeds_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)
batch.mkdir(parents=True, exist_ok=False)

methods = ["baseline", "lung_context", "lung_distance"]
jobs = []

# Prepare and syntax-check all scripts before starting training.
for seed in (43, 44):
    for method in methods:
        source = code / f"train_{method}_leaky_trial.py"
        text = source.read_text(encoding="utf-8-sig")

        if text.count("SEED = 42") != 1:
            raise RuntimeError(f"Unexpected seed setting in {source.name}")
        text = text.replace("SEED = 42", f"SEED = {seed}", 1)

        old = f'"{method}_leaky_trial_"'
        new = f'"{method}_leaky_seed{seed}_trial_"'
        if text.count(old) != 1:
            raise RuntimeError(f"Unexpected run prefix in {source.name}")
        text = text.replace(old, new, 1)

        path = code / f"train_{method}_leaky_seed{seed}.py"
        compile(text, str(path), "exec")
        path.write_text(text, encoding="utf-8")
        jobs.append((method, seed, path))

plan = {
    "seeds": [42, 43, 44],
    "new_seeds": [43, 44],
    "methods": methods,
    "epochs_per_run": 5,
    "threshold": 0.5,
    "split_file": "Experiments/coronacases_development_split.json",
    "purpose": "Development sensitivity to training seed",
    "reporting": "Retain every run; no best-seed selection",
    "limitations": [
        "Same two validation cases across seeds",
        "Seed variability is not uncertainty across patients",
        "Supplied reference lung masks",
        "COVID infection supporting experiments, not trauma validation"
    ]
}
(batch / "plan.json").write_text(
    json.dumps(plan, indent=2), encoding="utf-8"
)

for method, seed, script in jobs:
    log_path = batch / f"{method}_seed{seed}.log"
    print(f"\nSTARTING {method}, seed {seed}", flush=True)

    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", str(script)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace"
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()

    if return_code != 0:
        raise SystemExit(
            f"Stopped: {method}, seed {seed} failed. See {log_path}"
        )

print("\nALL SIX REPEAT TRIALS FINISHED")
print("Saved plan and console logs:", batch)
