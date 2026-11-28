from pathlib import Path
import subprocess
import sys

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

    if path.exists():
        assert path.read_text(
            encoding="utf-8-sig"
        ) == text
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(text)

    print("Prepared:", path, flush=True)
    return path

def execute(path):
    subprocess.run(
        [sys.executable, str(path)],
        check=True
    )

# =========================================
# PART A: Anatomical SSL inference
# =========================================

text = (
    CODE / "evaluate_swin3d_ssl_thresholds.py"
).read_text(encoding="utf-8-sig")

text = replace_once(
    text,
    "swin3d_ssl_finetune_seed42_20261126_212400_540213",
    "swin3d_ssl_anatomy_seed42_20261126_212622_039642"
)

text = replace_once(
    text,
    '"swin3d_ssl_threshold_overlap_"',
    '"swin3d_ssl_anatomy_threshold_overlap_"'
)

text = replace_once(
    text,
    "in_channels=1, dim=16",
    "in_channels=3, dim=16"
)

text = replace_once(
    text,
    '''lung = f["lung"] > 0''',
    '''lung = f["lung"] > 0
        distance = f["distance"].astype(np.float32)

    ct = np.stack(
        [ct, lung.astype(np.float32), distance],
        axis=0
    )'''
)

text = replace_once(
    text,
    '''def infer(ct, overlap):''',
    '''def infer(ct, overlap):

    spatial_shape = ct.shape[1:]'''
)

text = replace_once(
    text,
    "ct.shape, dtype=np.float32",
    "spatial_shape, dtype=np.float32"
)

text = replace_once(
    text,
    "ct.shape, PATCH, stride",
    "spatial_shape, PATCH, stride"
)

text = replace_once(
    text,
    '''ct[region].copy()
                )[None, None]''',
    '''ct[(slice(None),) + region].copy()
                )[None]'''
)

e4_eval = save_script(
    "evaluate_swin3d_ssl_anatomy_thresholds.py",
    text
)

# =========================================
# PART B: Anatomy-only control
# =========================================

control = (
    CODE / "train_swin3d_ssl_anatomy.py"
).read_text(encoding="utf-8-sig")

control = replace_once(
    control,
    '"swin3d_ssl_anatomy_seed42_"',
    '"swin3d_supervised_anatomy_seed42_"'
)

# Remove the pretrained encoder transfer.
start = control.index("PRETRAIN = ROOT")
end = control.index(
    "optimizer = torch.optim.Adam", start
)

control = (
    control[:start]
    + '''with torch.no_grad():
    model.embed.weight[:, 1:].zero_()

print("Random CT encoder initialization")
print("Anatomical channels initialized to zero")

'''
    + control[end:]
)

control = replace_once(
    control,
    '''"initialization": "MiM-inspired self-supervised encoder",
    "pretrained_encoder": PRETRAIN.relative_to(ROOT).as_posix(),
    "pretrained_encoder_sha256": actual_hash,
    "pretraining_updates": 600,''',
    '''"initialization": "Random supervised encoder",
    "pretraining_updates": 0,'''
)

control = replace_once(
    control,
    "STARTING ANATOMICALLY GUIDED SSL SWIN TRAINING",
    "STARTING SUPERVISED ANATOMICAL SWIN TRAINING"
)

control = replace_once(
    control,
    "ANATOMICAL SSL SWIN TRAINING COMPLETE",
    "SUPERVISED ANATOMICAL SWIN TRAINING COMPLETE"
)

control_train = save_script(
    "train_swin3d_supervised_anatomy.py",
    control
)

# =========================================
# PART C: Execute E4 evaluation
# =========================================

print("\n===== E4 SSL ANATOMY EVALUATION =====",
      flush=True)

execute(e4_eval)

# =========================================
# PART D: Train anatomical control
# =========================================

experiments = ROOT / "Experiments"

before = set(experiments.glob(
    "swin3d_supervised_anatomy_seed42_*"
))

print("\n===== ANATOMY CONTROL TRAINING =====",
      flush=True)

execute(control_train)

after = set(experiments.glob(
    "swin3d_supervised_anatomy_seed42_*"
))

new_runs = after - before

assert len(new_runs) == 1

control_run = new_runs.pop()

assert (control_run / "best_model.pt").exists()
assert (control_run / "summary.json").exists()

# =========================================
# PART E: Evaluate anatomical control
# =========================================

control_eval = replace_once(
    text,
    "swin3d_ssl_anatomy_seed42_20261126_212622_039642",
    control_run.name
)

control_eval = replace_once(
    control_eval,
    '"swin3d_ssl_anatomy_threshold_overlap_"',
    '"swin3d_supervised_anatomy_threshold_overlap_"'
)

control_eval_path = save_script(
    "evaluate_swin3d_supervised_anatomy_"
    + control_run.name.split("seed42_")[1]
    + ".py",
    control_eval
)

print("\n===== ANATOMY CONTROL EVALUATION =====",
      flush=True)

execute(control_eval_path)

print("\nE4 EVALUATION AND ANATOMICAL CONTROL COMPLETE")

