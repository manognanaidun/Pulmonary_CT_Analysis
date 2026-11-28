from pathlib import Path
import subprocess
import sys

root = (
    Path.home()
    / "OneDrive/Documents/Masters Projects/DIP/Pulmonary_CT_Project"
)
code = root / "Code"
source = (code / "train_baseline_trial.py").read_text(
    encoding="utf-8-sig"
)

def replace_once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one occurrence of {old!r}; found {count}. "
            "No training launched."
        )
    return text.replace(old, new, 1)

variants = [
    ("lung_context", ["ct", "lung"]),
    ("lung_distance", ["ct", "lung", "distance"]),
]

scripts = []
for name, keys in variants:
    text = source

    old_input = (
        'x = np.ascontiguousarray(d["ct"][:, None], dtype=np.float32)'
    )
    new_input = (
        f'x = np.ascontiguousarray(np.stack('
        f'[d[k] for k in {keys!r}], axis=1), dtype=np.float32)'
    )
    text = replace_once(text, old_input, new_input)
    text = replace_once(
        text,
        "model = CompactUNet(in_channels=1, base=8)",
        f"model = CompactUNet(in_channels={len(keys)}, base=8)"
    )
    text = replace_once(
        text, '"in_channels": 1,',
        f'"in_channels": {len(keys)},'
    )
    text = replace_once(
        text, '"baseline_trial_"', f'"{name}_trial_"'
    )
    text = replace_once(
        text, '"input": "CT only",',
        f'"input": "{name}: supplied reference lung anatomy",'
    )
    text = replace_once(
        text,
        '"scope": "COVID infection baseline development trial"',
        f'"scope": "COVID infection {name} development trial; reference lung masks"'
    )

    script = code / f"train_{name}_trial.py"
    script.write_text(text, encoding="utf-8")
    scripts.append(script)
    print("Created:", script, flush=True)

for script in scripts:
    print("\nSTARTING:", script.name, flush=True)
    result = subprocess.run([sys.executable, str(script)])
    if result.returncode != 0:
        raise SystemExit(
            f"{script.name} stopped with an error. "
            "Later training was not started."
        )

print("\nBOTH ANATOMICAL-INPUT TRIALS FINISHED", flush=True)
