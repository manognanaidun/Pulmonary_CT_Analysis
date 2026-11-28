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
SEED = 43
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Chosen before training; do not change in response to performance.
split = {
    "train": ["coronacases_001", "coronacases_002", "coronacases_003",
              "coronacases_004", "coronacases_005", "coronacases_006"],
    "validation": ["coronacases_007", "coronacases_008"],
    "reserved": ["coronacases_009", "coronacases_010"],
    "status": "Provisional case separation; patient independence unverified",
    "scope": "COVID infection supporting experiment, not trauma validation"
}
split_path = ROOT / "Experiments/coronacases_development_split.json"
split_path.parent.mkdir(exist_ok=True)
if split_path.exists():
    if json.loads(split_path.read_text(encoding="utf-8")) != split:
        raise RuntimeError("Existing split differs; refusing to overwrite.")
else:
    split_path.write_text(json.dumps(split, indent=2), encoding="utf-8")

def load_case(case):
    with np.load(DATA / f"{case}.npz", allow_pickle=False) as d:
        x = np.ascontiguousarray(np.stack([d[k] for k in ['ct', 'lung', 'distance']], axis=1), dtype=np.float32)
        y = np.ascontiguousarray(d["target"][:, None], dtype=np.float32)
    return torch.from_numpy(x), torch.from_numpy(y)

training = [load_case(case) for case in split["train"]]
x = torch.cat([item[0] for item in training])
y = torch.cat([item[1] for item in training])
del training
validation = {case: load_case(case) for case in split["validation"]}

generator = torch.Generator().manual_seed(SEED)
loader = DataLoader(
    TensorDataset(x, y), batch_size=4, shuffle=True,
    num_workers=0, generator=generator
)

model = CompactUNet(in_channels=3, base=8)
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

@torch.no_grad()
def validate():
    model.eval()
    scores = {}
    for case, (vx, vy) in validation.items():
        intersection = 0
        predicted_count = 0
        reference_count = 0
        for start in range(0, len(vx), 8):
            target = vy[start:start + 8] > 0.5
            prediction = torch.sigmoid(
                model(vx[start:start + 8])
            ) >= 0.5
            intersection += int((prediction & target).sum())
            predicted_count += int(prediction.sum())
            reference_count += int(target.sum())
        denominator = predicted_count + reference_count
        scores[case] = (
            2 * intersection / denominator if denominator else 1.0
        )
    return scores

run = ROOT / "Experiments" / (
    "lung_distance_leaky_seed43_trial_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)
run.mkdir(parents=True)
history = []
best = -1.0
print("Training slices:", len(x), flush=True)
print("Run folder:", run, flush=True)
print("Reserved cases will not be loaded.", flush=True)

for epoch in range(1, 6):
    start = time.perf_counter()
    model.train()
    total_loss = 0.0
    for batch_index, (bx, by) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(bx), by)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()) * len(bx)
        if batch_index % 100 == 0 or batch_index == len(loader):
            print(
                f"Epoch {epoch}/5 | batch {batch_index}/{len(loader)}",
                flush=True
            )


    scores = validate()
    mean_dice = float(np.mean(list(scores.values())))
    entry = {
        "epoch": epoch,
        "train_loss": total_loss / len(x),
        "validation_case_mean_dice": mean_dice,
        "seconds": time.perf_counter() - start,
        **{f"dice_{case}": score for case, score in scores.items()}
    }
    history.append(entry)


    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "validation_case_mean_dice": mean_dice,
        "in_channels": 3,
        "base": 8,
        "seed": SEED,
        "split": split,
        "activation": "LeakyReLU(0.01)",
        "scope": "COVID infection development trial; not trauma validation"
    }, run / "latest_model.pt")

    if mean_dice > best:
        best = mean_dice
        torch.save({
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "validation_case_mean_dice": best,
            "in_channels": 3,
            "base": 8,
            "seed": SEED,
            "split": split,
            "scope": "COVID infection lung_distance development trial; reference lung masks"
        }, run / "best_model.pt")

    with (run / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(entry))
        writer.writeheader()
        writer.writerows(history)

    print(
        f"Epoch {epoch}/5 | loss={entry['train_loss']:.4f} | "
        f"validation case-mean Dice={mean_dice:.4f} | "
        f"{entry['seconds']:.1f}s",
        flush=True
    )

config = {
    "architecture": "CompactUNet",
    "activation": "LeakyReLU(0.01)",
    "base": 8,
    "input": "lung_distance: supplied reference lung anatomy",
    "epochs": 5,
    "batch_size": 4,
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "seed": SEED,
    "threshold": 0.5,
    "evaluation": "Per-case volumetric Dice on resized 128x128 grid",
    "split": split,
    "torch_version": torch.__version__,
    "limitations": [
        "Short development trial, not final evaluation",
        "Patient independence and source units remain unverified",
        "No contusion performance established"
    ]
}
(run / "config.json").write_text(
    json.dumps(config, indent=2), encoding="utf-8"
)
print("\nTRIAL FINISHED")
print("Best validation case-mean Dice:", best)
print("Saved checkpoint, history and configuration:", run)
