from pathlib import Path

root = Path(__file__).resolve().parents[1]
evaluation = root / "Code/evaluate_automatic_lung_downstream.py"
text = evaluation.read_text(encoding="utf-8-sig")

old = '    state = torch.load(path, map_location="cpu", weights_only=True)'
new = '''    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        state = torch.load(path, map_location="cpu", weights_only=True)'''

if old in text:
    if text.count(old) != 1:
        raise RuntimeError("Unexpected loader structure; no changes made.")
    evaluation.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("Fixed checkpoint metadata loading.")
elif new in text:
    print("Loader fix already applied.")
else:
    raise RuntimeError("Expected loader not found; no changes made.")

training = root / "Code/train_automatic_lung.py"
text = training.read_text(encoding="utf-8-sig")
text = text.replace(
    '"torch_version": torch.__version__,',
    '"torch_version": str(torch.__version__),'
)
training.write_text(text, encoding="utf-8")
print("Future training runs will save the version as plain text.")
print("Existing checkpoint files unchanged.")
