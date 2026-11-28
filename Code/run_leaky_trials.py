import subprocess
import sys
from pathlib import Path

root = (
    Path.home()
    / "OneDrive/Documents/Masters Projects/DIP/Pulmonary_CT_Project"
)
code = root / "Code"

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected script structure: {old!r}")
    return text.replace(old, new, 1)

# Separate architecture file; original model remains unchanged.
architecture = (code / "compact_unet.py").read_text(encoding="utf-8-sig")
if architecture.count("nn.ReLU(inplace=True)") != 2:
    raise RuntimeError("Unexpected activation definitions.")
architecture = architecture.replace(
    "nn.ReLU(inplace=True)",
    "nn.LeakyReLU(negative_slope=0.01, inplace=True)"
)
compile(architecture, "compact_unet_leaky.py", "exec")
(code / "compact_unet_leaky.py").write_text(
    architecture, encoding="utf-8"
)

variants = [
    ("baseline", 1),
    ("lung_context", 2),
    ("lung_distance", 3)
]
scripts = []

for name, channels in variants:
    source = code / f"train_{name}_trial.py"
    text = source.read_text(encoding="utf-8-sig")

    text = replace_once(
        text,
        "from compact_unet import CompactUNet",
        "from compact_unet_leaky import CompactUNet"
    )
    text = replace_once(
        text, f'"{name}_trial_"', f'"{name}_leaky_trial_"'
    )
    text = replace_once(
        text,
        "for bx, by in loader:",
        "for batch_index, (bx, by) in enumerate(loader, 1):"
    )

    progress_line = "        total_loss += float(loss.detach()) * len(bx)"
    text = replace_once(
        text, progress_line,
        progress_line + '''
        if batch_index % 100 == 0 or batch_index == len(loader):
            print(
                f"Epoch {epoch}/5 | batch {batch_index}/{len(loader)}",
                flush=True
            )
'''
    )

    # Save the last completed epoch even when all Dice scores tie.
    latest = f'''
    torch.save({{
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "validation_case_mean_dice": mean_dice,
        "in_channels": {channels},
        "base": 8,
        "seed": SEED,
        "split": split,
        "activation": "LeakyReLU(0.01)",
        "scope": "COVID infection development trial; not trauma validation"
    }}, run / "latest_model.pt")

'''
    text = replace_once(
        text, "    if mean_dice > best:",
        latest + "    if mean_dice > best:"
    )
    text = replace_once(
        text,
        '"architecture": "CompactUNet",',
        '"architecture": "CompactUNet",\n'
        '    "activation": "LeakyReLU(0.01)",'
    )

    script = code / f"train_{name}_leaky_trial.py"
    compile(text, str(script), "exec")
    script.write_text(text, encoding="utf-8")
    scripts.append(script)
    print("Prepared:", script.name, flush=True)

for script in scripts:
    print("\nSTARTING:", script.name, flush=True)
    result = subprocess.run([sys.executable, str(script)])
    if result.returncode:
        raise SystemExit(
            f"{script.name} failed. Remaining runs were not started."
        )

print("\nALL THREE LEAKYRELU TRIALS FINISHED", flush=True)
