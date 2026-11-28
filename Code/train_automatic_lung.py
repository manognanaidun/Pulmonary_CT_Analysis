import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from compact_unet_leaky import CompactUNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"
OUT = ROOT / "Experiments" / (
    "automatic_lung_seed42_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
SEED = 42
TRAIN = [f"coronacases_{i:03d}" for i in range(1, 7)]
VALIDATION = ["coronacases_007", "coronacases_008"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(4)


def load(case):
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as data:
        # Infection labels are not accessed.
        x = np.ascontiguousarray(data["ct"][:, None], dtype=np.float32)
        y = np.ascontiguousarray(data["lung"][:, None], dtype=np.float32)
    if (
        x.shape != y.shape or x.shape[1:] != (1, 128, 128)
        or not np.isfinite(x).all()
        or not np.isin(y, [0, 1]).all()
        or x.min() < 0 or x.max() > 1
    ):
        raise RuntimeError(f"Invalid prepared data: {case}")
    return torch.from_numpy(x), torch.from_numpy(y)


training = [load(case) for case in TRAIN]
x = torch.cat([item[0] for item in training])
y = torch.cat([item[1] for item in training])
del training
validation = {case: load(case) for case in VALIDATION}

loader = DataLoader(
    TensorDataset(x, y),
    batch_size=8,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),
)
model = CompactUNet(in_channels=1, base=8)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


def loss_function(logits, target):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target
    )
    probability = torch.sigmoid(logits)
    dimensions = (1, 2, 3)
    intersection = (probability * target).sum(dimensions)
    dice = (2 * intersection + 1) / (
        probability.sum(dimensions) + target.sum(dimensions) + 1
    )
    return bce + 1 - dice.mean()


@torch.inference_mode()
def evaluate():
    model.eval()
    rows = []
    for case, (vx, vy) in validation.items():
        tp = fp = fn = 0
        for start in range(0, len(vx), 8):
            prediction = torch.sigmoid(model(vx[start:start+8])) >= 0.5
            target = vy[start:start+8] > 0.5
            tp += int((prediction & target).sum())
            fp += int((prediction & ~target).sum())
            fn += int((~prediction & target).sum())
        rows.append({
            "case": case,
            "dice": 2 * tp / (2 * tp + fp + fn)
                    if 2 * tp + fp + fn else 1.0,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
        })
    return rows


OUT.mkdir(parents=True, exist_ok=False)
config = {
    "task": "Automatic binary lung segmentation",
    "input": "Prepared CT only",
    "target": "Supplied lung mask union",
    "architecture": "CompactUNet, base=8, LeakyReLU(0.01)",
    "seed": SEED,
    "epochs": 5,
    "batch_size": 8,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "threshold": 0.5,
    "training_cases": TRAIN,
    "validation_cases": VALIDATION,
    "checkpoint_selection": "Highest validation case-mean lung Dice",
    "evaluation_grid": "128x128, all slices",
    "heldout_cases_accessed": False,
    "infection_labels_accessed": False,
    "torch_version": str(torch.__version__),
    "limitations": [
        "Small-cohort development component, one seed",
        "Case-to-patient mapping not independently audited",
        "Validation lung Dice does not establish downstream infection accuracy",
        "Diseased peripheral lung coverage requires inspection",
        "No trauma validation",
    ],
}
(OUT / "config.json").write_text(
    json.dumps(config, indent=2), encoding="utf-8"
)

history = []
best = -1.0
print("Training slices:", len(x), flush=True)
print("Run:", OUT, flush=True)

for epoch in range(1, 6):
    model.train()
    total = 0.0
    start_time = time.perf_counter()
    for batch_index, (bx, by) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(bx), by)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(bx)
        if batch_index % 100 == 0:
            print(
                f"Epoch {epoch}/5 | batch {batch_index}/{len(loader)}",
                flush=True
            )

    scores = evaluate()
    mean_dice = float(np.mean([row["dice"] for row in scores]))
    entry = {
        "epoch": epoch,
        "train_loss": total / len(x),
        "validation_mean_lung_dice": mean_dice,
        "seconds": time.perf_counter() - start_time,
        **{row["case"]: row["dice"] for row in scores},
    }
    history.append(entry)

    state = {
        "task": "lung_segmentation",
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "seed": SEED,
        "in_channels": 1,
        "base": 8,
        "activation": "LeakyReLU(0.01)",
        "validation_mean_lung_dice": mean_dice,
        "config": config,
    }
    torch.save(state, OUT / "latest_model.pt")

    if mean_dice > best:
        best = mean_dice
        torch.save(state, OUT / "best_model.pt")
        (OUT / "best_validation_metrics.json").write_text(
            json.dumps(scores, indent=2), encoding="utf-8"
        )

    with (OUT / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(entry))
        writer.writeheader()
        writer.writerows(history)

    print(
        f"Epoch {epoch}/5 | loss={entry['train_loss']:.4f} | "
        f"validation lung Dice={mean_dice:.4f} | "
        f"{entry['seconds']:.1f}s",
        flush=True
    )
    for row in scores:
        print(f"  {row['case']}: lung Dice={row['dice']:.4f}", flush=True)

print("\nAUTOMATIC LUNG TRAINING FINISHED")
print("Best validation lung Dice:", best)
print("Saved:", OUT)
print("Existing infection checkpoints unchanged.")
