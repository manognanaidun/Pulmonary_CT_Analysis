from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code"

source = CODE / "evaluate_unet3d_thresholds.py"
destination = CODE / "evaluate_swin3d_thresholds.py"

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
    "unet3d_baseline_seed42_20261126_193943_513807",
    "swin3d_baseline_seed42_20261126_211721_895382"
)

replace_once(
    '"unet3d_threshold_overlap_"',
    '"swin3d_threshold_overlap_"'
)

replace_once(
    "model = CompactUNet3D(in_channels=1, base=8)",
    "model = CompactSwin3D(in_channels=1, dim=16)"
)

replace_once(
    "3D THRESHOLD ANALYSIS COMPLETE",
    "3D SWIN THRESHOLD ANALYSIS COMPLETE"
)

compile(text, str(destination), "exec")

with destination.open("x", encoding="utf-8") as f:
    f.write(text)

print("SWIN EVALUATION SCRIPT CREATED")
print("Syntax validation: PASS")
print("Original U-Net evaluation unchanged.")
print("Saved:", destination)

