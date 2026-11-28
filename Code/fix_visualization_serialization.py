from pathlib import Path
import shutil

root = Path(__file__).resolve().parents[1]

path = root / "Code/visualize_final_3d_lesions.py"

text = path.read_text(encoding="utf-8-sig")

old = 'image.header.get_zooms()[:3]'
new = '[float(v) for v in image.header.get_zooms()[:3]]'

assert text.count(old) == 1, "Expected expression not found."

fixed = text.replace(old, new, 1)

compile(fixed, str(path), "exec")

backup = path.with_suffix(".py.bak")

if not backup.exists():
    shutil.copy2(path, backup)

path.write_text(fixed, encoding="utf-8")

print("NumPy float32 serialization: FIXED")
print("Syntax validation: PASS")
print("Original script backed up.")
print("Saved:", path)

