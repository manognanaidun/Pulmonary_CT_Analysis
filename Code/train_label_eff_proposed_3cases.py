import json
import hashlib
import csv
import time
import random
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from compact_swin3d import CompactSwin3D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"

SEED = 42
EPOCHS = 5
STEPS = 120
PATCH = (32, 64, 64)
LR = 0.001

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)

rng = np.random.default_rng(SEED)

split = json.loads(
    (ROOT / "Experiments/coronacases_development_split.json")
    .read_text(encoding="utf-8-sig")
)

train_ids = ['coronacases_001', 'coronacases_002', 'coronacases_006']
val_ids = split["validation"]
reserved_ids = split["reserved"]

assert not set(train_ids) & set(val_ids)
assert not set(train_ids) & set(reserved_ids)
assert not set(val_ids) & set(reserved_ids)

OUT = ROOT / "Experiments" / (
    "label_eff_proposed_3cases_seed42_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
OUT.mkdir(parents=True, exist_ok=False)


def load_case(case):
    with np.load(DATA / f"{case}.npz") as f:
        ct = f["ct"].astype(np.float32)
        lung = f["lung"].astype(np.float32)
        distance = f["distance"].astype(np.float32)
        target = f["target"].astype(np.uint8)

    assert ct.shape == lung.shape == distance.shape
    assert np.isfinite(distance).all()
    assert np.isin(lung, [0, 1]).all()
    assert distance.min() >= 0
    assert distance.max() <= 1.00001

    assert ct.shape == target.shape
    assert ct.ndim == 3
    assert np.isfinite(ct).all()
    assert np.isin(target, [0, 1]).all()
    assert all(s >= p for s, p in zip(ct.shape, PATCH))

    inputs = np.stack(
        [ct, lung, distance], axis=0
    )
    return inputs, target


print("Loading training cases...", flush=True)

training = {}

for case in train_ids:
    ct, target = load_case(case)

    positive = np.argwhere(target > 0)

    training[case] = (ct, target, positive)

    print(
        case, ct.shape,
        "Lesion voxels:", len(positive),
        flush=True
    )

validation = {
    case: load_case(case)
    for case in val_ids
}


def sample_patch(case, foreground):

    ct, target, positive = training[case]

    if foreground and len(positive):

        center = positive[
            rng.integers(len(positive))
        ]

        starts = [
            int(np.clip(
                c - p // 2,
                0, s - p
            ))
            for c, p, s in zip(
                center, PATCH, target.shape
            )
        ]

    else:

        starts = [
            int(rng.integers(0, s-p+1))
            for s, p in zip(target.shape, PATCH)
        ]

    region = tuple(
        slice(a, a+p)
        for a, p in zip(starts, PATCH)
    )

    x = torch.from_numpy(
        ct[(slice(None),) + region].copy()
    )[None]

    y = torch.from_numpy(
        target[region].astype(np.float32)
    )[None, None]

    return x, y


def loss_function(logits, target):

    bce = F.binary_cross_entropy_with_logits(
        logits, target
    )

    prob = torch.sigmoid(logits)

    soft_dice = (
        2 * (prob * target).sum() + 1
    ) / (
        prob.sum() + target.sum() + 1
    )

    return bce + 1 - soft_dice


def patch_starts(length, size):

    starts = list(
        range(0, length-size+1, size)
    )

    if starts[-1] != length-size:
        starts.append(length-size)

    return starts


@torch.inference_mode()
def predict_volume(model, ct):

    model.eval()

    spatial_shape = ct.shape[1:]

    probabilities = np.zeros(
        spatial_shape, dtype=np.float32
    )

    counts = np.zeros(
        spatial_shape, dtype=np.uint16
    )

    for z in patch_starts(spatial_shape[0], PATCH[0]):
        for y in patch_starts(spatial_shape[1], PATCH[1]):
            for x in patch_starts(spatial_shape[2], PATCH[2]):

                region = (
                    slice(z, z+PATCH[0]),
                    slice(y, y+PATCH[1]),
                    slice(x, x+PATCH[2])
                )

                tensor = torch.from_numpy(
                    ct[(slice(None),) + region].copy()
                )[None]

                prob = torch.sigmoid(
                    model(tensor)
                )[0, 0].numpy()

                probabilities[region] += prob
                counts[region] += 1

    assert np.all(counts > 0)

    probabilities /= counts

    return probabilities


def calculate_metrics(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))
    tn = int(np.count_nonzero(~pred & ~target))

    def ratio(a, b):
        return float(a / b) if b else None

    return {
        "dice": ratio(2*tp, 2*tp+fp+fn),
        "iou": ratio(tp, tp+fp+fn),
        "precision": ratio(tp, tp+fp),
        "recall": ratio(tp, tp+fn),
        "specificity": ratio(tn, tn+fp),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


model = CompactSwin3D(
    in_channels=3, dim=16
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
assert set(pretrained["config"]["training_cases"]) == set(split["train"])

encoder = dict(pretrained["encoder_state_dict"])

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

print("Three-channel embedding expansion: PASS")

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


optimizer = torch.optim.Adam(
    model.parameters(), lr=LR
)

config = {
    "architecture": "Compact Swin-inspired 3D",
    "initialization": "MiM-inspired self-supervised encoder",
    "pretrained_encoder": PRETRAIN.relative_to(ROOT).as_posix(),
    "pretrained_encoder_sha256": actual_hash,
    "pretraining_updates": 600,
    "decoder_initialization": "Random, seed 42",
    "encoder_frozen": False,
    "exact_published_mim_reproduction": False,
    "input": "CT + supplied lung mask + normalized 3D distance",
    "input_channels": 3,
    "anatomical_embedding_initialization": "Zero",
    "lung_source": "Supplied reference lung segmentation",
    "seed": SEED,
    "epochs": EPOCHS,
    "steps_per_epoch": STEPS,
    "patch_size": list(PATCH),
    "batch_size": 1,
    "learning_rate": LR,
    "loss": "BCE + soft Dice",
    "foreground_centered_sampling": 0.5,
    "threads": 4,
    "device": "CPU",
    "train": train_ids,
    "validation": val_ids,
    "reserved": reserved_ids,
    "threshold": 0.5,
    "checkpoint_selection": "Validation case-mean Dice",
    "evaluation": "Full resized volume, original patch averaging",
    "scope": "COVID supporting experiment, not trauma validation"
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

best_dice = -1.0
history = []

start_all = time.perf_counter()

print("\nSTARTING ANATOMICALLY GUIDED SSL SWIN TRAINING", flush=True)
print("Output:", OUT, flush=True)

for epoch in range(1, EPOCHS+1):

    model.train()

    losses = []
    start = time.perf_counter()

    # Equal number of patches from each training case.
    order = np.resize(
        np.arange(len(train_ids)), STEPS
    )
    rng.shuffle(order)

    for step, index in enumerate(order, 1):

        case = train_ids[int(index)]

        x, y = sample_patch(
            case,
            foreground=(step % 2 == 0)
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)
        loss = loss_function(logits, y)

        assert torch.isfinite(loss).item()

        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if step % 20 == 0:
            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Step {step}/{STEPS} | "
                f"Loss {np.mean(losses):.4f}",
                flush=True
            )

    rows = []
    predictions = {}

    for case, (ct, target) in validation.items():

        prob = predict_volume(model, ct)
        pred = prob >= 0.5

        metrics = calculate_metrics(
            pred, target
        )

        rows.append({
            "case": case,
            **metrics
        })

        predictions[case] = pred.astype(np.uint8)

        print(
            f"Validation {case}: "
            f"Dice={metrics['dice']:.4f}",
            flush=True
        )

    mean_dice = float(
        np.mean([r["dice"] for r in rows])
    )

    record = {
        "epoch": epoch,
        "training_loss": float(np.mean(losses)),
        "validation_dice": mean_dice,
        "epoch_seconds": time.perf_counter()-start
    }

    history.append(record)

    with (OUT / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(record)
        )
        writer.writeheader()
        writer.writerows(history)

    if mean_dice > best_dice:

        best_dice = mean_dice

        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_dice": best_dice,
            "config": config
        }, OUT / "best_model.pt")

        with (OUT / "best_validation_metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(
                f, fieldnames=list(rows[0])
            )
            writer.writeheader()
            writer.writerows(rows)

        for case, pred in predictions.items():
            np.savez_compressed(
                OUT / f"{case}_prediction.npz",
                prediction=pred
            )

        print("Saved best checkpoint.", flush=True)

    print(
        f"EPOCH {epoch} COMPLETE | "
        f"Loss={record['training_loss']:.4f} | "
        f"Validation Dice={mean_dice:.4f} | "
        f"Time={record['epoch_seconds']:.1f}s",
        flush=True
    )

summary = {
    "best_validation_dice": best_dice,
    "total_runtime_seconds":
        time.perf_counter()-start_all,
    "epochs_completed": len(history),
    "reserved_cases_accessed": False,
    "scope": config["scope"]
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nANATOMICAL SSL SWIN TRAINING COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)

