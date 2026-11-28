import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
expected_ct = (
    ROOT / "archive/ct_scans/coronacases_org_008.nii"
).resolve()

matches = []
for folder in (ROOT / "Results").glob("nifti_inference_*"):
    report_path = folder / "report.json"
    if not report_path.is_file():
        continue
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        Path(report["ct"]).resolve() == expected_ct
        and report.get("seed") == 42
        and report.get("prepared_inputs_verified") is True
        and report.get("export_geometry_and_data_verified") is True
    ):
        matches.append(folder)

if not matches:
    raise RuntimeError("No successfully verified case 008 inference found")

run = sorted(matches)[-1]

# Create a separate evaluator; preserve the case 007 script.
source = ROOT / "Code/evaluate_nifti_validation.py"
destination = ROOT / "Code/evaluate_nifti_validation_008.py"
text = source.read_text(encoding="utf-8-sig")

old_run = 'RUN = ROOT / "Results/nifti_inference_20261122_132938_147583"'
old_case = 'CASE = "coronacases_007"'

if text.count(old_run) != 1 or text.count(old_case) != 1:
    raise RuntimeError(
        "Evaluator differs from the expected version. "
        "No evaluator has been overwritten."
    )

text = text.replace(
    old_run,
    "RUN = ROOT / " + repr(run.relative_to(ROOT).as_posix()),
    1,
)
text = text.replace(old_case, 'CASE = "coronacases_008"', 1)
compile(text, str(destination), "exec")
destination.write_text(text, encoding="utf-8")

subprocess.run([sys.executable, str(destination)], check=True)

figure = run / "source_grid_evaluation/source_grid_verification.png"
print("\nCASE 008 VERIFICATION COMPLETE")
print("Figure:", figure)

# Open the saved figure without a blocking plotting window.
import os
os.startfile(str(figure))
