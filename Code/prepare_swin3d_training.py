from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code"

source = CODE / "train_unet3d_baseline.py"
destination = CODE / "train_swin3d_baseline.py"

text = source.read_text(encoding="utf-8-sig")


def replace_once(old, new):
    global text

    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old}"
        )

    text = text.replace(old, new, 1)


replace_once(
    "from compact_unet3d import CompactUNet3D",
    "from compact_swin3d import CompactSwin3D"
)

replace_once(
    '"unet3d_baseline_seed42_"',
    '"swin3d_baseline_seed42_"'
)

replace_once(
    """model = CompactUNet3D(
    in_channels=1, base=8
)""",
    """model = CompactSwin3D(
    in_channels=1, dim=16
)"""
)

replace_once(
    '"architecture": "Compact 3D U-Net"',
    '"architecture": "Compact Swin-inspired 3D"'
)

replace_once(
    '"evaluation": "Full resized volume, averaged patch probabilities"',
    '"evaluation": "Full resized volume, original patch averaging"'
)

replace_once(
    "STARTING REAL 3D TRAINING",
    "STARTING SUPERVISED 3D SWIN TRAINING"
)

replace_once(
    "3D BASELINE TRAINING COMPLETE",
    "3D SWIN TRAINING COMPLETE"
)

# Keep original inference during checkpoint selection
# to match the existing U-Net training protocol.
# Gaussian overlap and threshold selection will be
# applied to the selected checkpoint afterward.

compile(text, str(destination), "exec")

with destination.open("x", encoding="utf-8") as f:
    f.write(text)

print("SWIN TRAINING SCRIPT CREATED")
print("Saved:", destination)
print("Syntax validation: PASS")
print("Original U-Net script unchanged.")

