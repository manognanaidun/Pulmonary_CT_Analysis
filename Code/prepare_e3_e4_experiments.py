from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Code"

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one match: {old}"
        )
    return text.replace(old, new, 1)

def save_script(name, text):
    path = CODE / name
    compile(text, str(path), "exec")
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
    print("Created:", path)

# ==========================================
# PART A: E3 inference evaluation
# ==========================================

text = (
    CODE / "evaluate_swin3d_thresholds.py"
).read_text(encoding="utf-8-sig")

text = replace_once(
    text,
    "swin3d_baseline_seed42_20261126_211721_895382",
    "swin3d_ssl_finetune_seed42_20261126_212400_540213"
)

text = replace_once(
    text,
    '"swin3d_threshold_overlap_"',
    '"swin3d_ssl_threshold_overlap_"'
)

save_script(
    "evaluate_swin3d_ssl_thresholds.py",
    text
)

# ==========================================
# PART B: E4 anatomical SSL model
# ==========================================

text = (
    CODE / "train_swin3d_ssl_finetune.py"
).read_text(encoding="utf-8-sig")

text = replace_once(
    text,
    '"swin3d_ssl_finetune_seed42_"',
    '"swin3d_ssl_anatomy_seed42_"'
)

# Load three anatomical input channels.
text = replace_once(
    text,
    '''ct = f["ct"].astype(np.float32)
        target = f["target"].astype(np.uint8)''',
    '''ct = f["ct"].astype(np.float32)
        lung = f["lung"].astype(np.float32)
        distance = f["distance"].astype(np.float32)
        target = f["target"].astype(np.uint8)

    assert ct.shape == lung.shape == distance.shape
    assert np.isfinite(distance).all()
    assert np.isin(lung, [0, 1]).all()
    assert distance.min() >= 0
    assert distance.max() <= 1.00001'''
)

text = replace_once(
    text,
    "return ct, target",
    '''inputs = np.stack(
        [ct, lung, distance], axis=0
    )
    return inputs, target'''
)

# Training patch sampling.
text = replace_once(
    text,
    "center, PATCH, ct.shape",
    "center, PATCH, target.shape"
)

text = replace_once(
    text,
    "zip(ct.shape, PATCH)\n        ]",
    "zip(target.shape, PATCH)\n        ]"
)

text = replace_once(
    text,
    '''ct[region].copy()
    )[None, None]''',
    '''ct[(slice(None),) + region].copy()
    )[None]'''
)

# Full-volume inference.
text = replace_once(
    text,
    '''model.eval()

    probabilities''',
    '''model.eval()

    spatial_shape = ct.shape[1:]

    probabilities'''
)

text = replace_once(
    text,
    "ct.shape, dtype=np.float32",
    "spatial_shape, dtype=np.float32"
)

text = replace_once(
    text,
    "ct.shape, dtype=np.uint16",
    "spatial_shape, dtype=np.uint16"
)

for axis in range(3):
    text = replace_once(
        text,
        f"patch_starts(ct.shape[{axis}], PATCH[{axis}])",
        f"patch_starts(spatial_shape[{axis}], PATCH[{axis}])"
    )

text = replace_once(
    text,
    '''ct[region].copy()
                )[None, None]''',
    '''ct[(slice(None),) + region].copy()
                )[None]'''
)

# Expand input embedding to three channels.
text = replace_once(
    text,
    "in_channels=1, dim=16",
    "in_channels=3, dim=16"
)

# Preserve pretrained CT weights and initialize
# additional anatomical channels to zero.
text = replace_once(
    text,
    'encoder = pretrained["encoder_state_dict"]',
    '''encoder = dict(pretrained["encoder_state_dict"])

old_weight = encoder["embed.weight"]

assert old_weight.shape[1] == 1

expanded_weight = torch.zeros_like(
    model.embed.weight
)

expanded_weight[:, 0:1] = old_weight

encoder["embed.weight"] = expanded_weight

assert torch.equal(
    expanded_weight[:, 0:1], old_weight
)

assert torch.count_nonzero(
    expanded_weight[:, 1:]
).item() == 0

print("Three-channel embedding expansion: PASS")'''
)

text = replace_once(
    text,
    '"input": "CT only",',
    '''"input": "CT + supplied lung mask + normalized 3D distance",
    "input_channels": 3,
    "anatomical_embedding_initialization": "Zero",
    "lung_source": "Supplied reference lung segmentation",'''
)

text = replace_once(
    text,
    "STARTING SELF-SUPERVISED SWIN FINE-TUNING",
    "STARTING ANATOMICALLY GUIDED SSL SWIN TRAINING"
)

text = replace_once(
    text,
    "SSL SWIN FINE-TUNING COMPLETE",
    "ANATOMICAL SSL SWIN TRAINING COMPLETE"
)

save_script(
    "train_swin3d_ssl_anatomy.py",
    text
)

print("\nE3 AND E4 SCRIPTS PREPARED")
print("Syntax validation: PASS")
print("Existing experiments unchanged.")

