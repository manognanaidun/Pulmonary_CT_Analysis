from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code"

source = CODE / "train_swin3d_baseline.py"
destination = CODE / "train_swin3d_ssl_finetune.py"

text = source.read_text(encoding="utf-8-sig")


def replace_once(old, new):
    global text

    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old}"
        )

    text = text.replace(old, new, 1)


replace_once(
    "import json",
    "import json\nimport hashlib"
)

replace_once(
    '"swin3d_baseline_seed42_"',
    '"swin3d_ssl_finetune_seed42_"'
)

replace_once(
    """model = CompactSwin3D(
    in_channels=1, dim=16
)""",
    """model = CompactSwin3D(
    in_channels=1, dim=16
)

PRETRAIN = ROOT / "Experiments" / (
    "swin3d_mim_inspired_pretrain_seed42_20261126_212108_085803"
) / "pretrained_encoder.pt"

expected_hash = (
    "9d5e1d9bb5e9ba4c015ecc9ae0f1510"
    "cdcaafd4d1c4be8093c6e7ad4a931627c"
)

actual_hash = hashlib.sha256(
    PRETRAIN.read_bytes()
).hexdigest()

assert actual_hash == expected_hash

pretrained = torch.load(
    PRETRAIN,
    map_location="cpu",
    weights_only=True
)

assert pretrained["config"]["infection_labels_used"] is False
assert pretrained["config"]["lung_labels_used"] is False
assert pretrained["config"]["reserved_cases_accessed"] is False
assert set(pretrained["config"]["training_cases"]) == set(train_ids)

encoder = pretrained["encoder_state_dict"]

prefixes = (
    "embed.", "stage1.", "down.", "stage2."
)

expected_keys = {
    key for key in model.state_dict()
    if key.startswith(prefixes)
}

assert set(encoder) == expected_keys

decoder_before = {
    key: value.clone()
    for key, value in model.state_dict().items()
    if key not in expected_keys
}

result = model.load_state_dict(
    encoder, strict=False
)

assert not result.unexpected_keys
assert set(result.missing_keys) == set(decoder_before)

for key, value in encoder.items():
    assert torch.equal(
        model.state_dict()[key], value
    )

for key, value in decoder_before.items():
    assert torch.equal(
        model.state_dict()[key], value
    )

for parameter in model.parameters():
    parameter.requires_grad = True

print("PRETRAINED ENCODER TRANSFER: PASS")
print("Transferred tensors:", len(encoder))
print("Decoder initialization preserved: PASS")
print("Checkpoint SHA256 verified: PASS")
print("All parameters trainable: PASS")
"""
)

replace_once(
    '"architecture": "Compact Swin-inspired 3D",',
    '''"architecture": "Compact Swin-inspired 3D",
    "initialization": "MiM-inspired self-supervised encoder",
    "pretrained_encoder": PRETRAIN.relative_to(ROOT).as_posix(),
    "pretrained_encoder_sha256": actual_hash,
    "pretraining_updates": 600,
    "decoder_initialization": "Random, seed 42",
    "encoder_frozen": False,
    "exact_published_mim_reproduction": False,'''
)

replace_once(
    "STARTING SUPERVISED 3D SWIN TRAINING",
    "STARTING SELF-SUPERVISED SWIN FINE-TUNING"
)

replace_once(
    "3D SWIN TRAINING COMPLETE",
    "SSL SWIN FINE-TUNING COMPLETE"
)

compile(text, str(destination), "exec")

with destination.open("x", encoding="utf-8") as f:
    f.write(text)

print("SSL FINE-TUNING SCRIPT CREATED")
print("Syntax validation: PASS")
print("Saved:", destination)
print("Original supervised baseline unchanged.")

