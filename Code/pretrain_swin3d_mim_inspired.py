import json
import csv
import time
import hashlib
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compact_swin3d import CompactSwin3D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Processed_Data/CoronaCases128"

SEED = 42
EPOCHS = 5
STEPS = 120
PATCH = (32, 64, 64)
MASK_RATIO = 0.5
ALIGNMENT_WEIGHT = 0.1

torch.manual_seed(SEED)
torch.set_num_threads(4)
rng = np.random.default_rng(SEED)

split = json.loads(
    (ROOT / "Experiments/coronacases_development_split.json")
    .read_text(encoding="utf-8-sig")
)

train_ids = split["train"]

assert not set(train_ids) & set(split["validation"])
assert not set(train_ids) & set(split["reserved"])

OUT = ROOT / "Experiments" / (
    "swin3d_mim_inspired_pretrain_seed42_" +
    datetime.now().strftime("%Y%m%d_%H%M%S_%f")
)

OUT.mkdir(parents=True, exist_ok=False)

training = {}

print("Loading unlabeled CT inputs...", flush=True)

for case in train_ids:

    with np.load(DATA / f"{case}.npz") as f:
        ct = f["ct"].astype(np.float32)

    assert np.isfinite(ct).all()
    assert ct.ndim == 3
    assert all(s >= p for s, p in zip(ct.shape, PATCH))
    assert ct.min() >= 0 and ct.max() <= 1

    training[case] = ct

    print(case, ct.shape, flush=True)


def sample_patch(case, generator):

    ct = training[case]

    starts = [
        int(generator.integers(0, s-p+1))
        for s, p in zip(ct.shape, PATCH)
    ]

    region = tuple(
        slice(a, a+p)
        for a, p in zip(starts, PATCH)
    )

    return torch.from_numpy(
        ct[region].copy()
    )[None, None]


def block_mask(x, block, generator):

    d, h, w = x.shape[-3:]

    shape = (
        1, 1,
        d//block,
        h//block,
        w//block
    )

    mask = (
        torch.rand(
            shape, generator=generator
        ) < MASK_RATIO
    ).float()

    mask = F.interpolate(
        mask,
        size=(d, h, w),
        mode="nearest"
    )

    return mask


def masked_l1(pred, target, mask):

    return (
        ((pred-target).abs()*mask).sum()
        / mask.sum().clamp_min(1)
    )


def decode(model, e1, e2):

    decoded = model.up(e2)

    decoded = model.fusion(
        torch.cat([decoded, e1], dim=1)
    )

    return model.decoder(decoded)


def ssl_forward(model, x, fine_mask, coarse_mask):

    fine_input = x * (1-fine_mask)
    coarse_input = x * (1-coarse_mask)

    f1, f2 = model.encode(fine_input)
    c1, c2 = model.encode(coarse_input)

    fine_prediction = torch.sigmoid(
        decode(model, f1, f2)
    )

    coarse_prediction = torch.sigmoid(
        decode(model, c1, c2)
    )

    fine_loss = masked_l1(
        fine_prediction, x, fine_mask
    )

    coarse_loss = masked_l1(
        coarse_prediction, x, coarse_mask
    )

    fine_features = F.normalize(
        f2.flatten(2).mean(dim=2),
        dim=1
    )

    coarse_features = F.normalize(
        c2.flatten(2).mean(dim=2),
        dim=1
    )

    alignment = (
        1 - (
            fine_features * coarse_features
        ).sum(dim=1)
    ).mean()

    loss = (
        fine_loss
        + coarse_loss
        + ALIGNMENT_WEIGHT*alignment
    )

    return (
        loss, fine_loss, coarse_loss,
        alignment,
        fine_prediction,
        coarse_prediction
    )


model = CompactSwin3D(
    in_channels=1, dim=16
)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

mask_generator = torch.Generator()
mask_generator.manual_seed(SEED+100)

config = {
    "method": "MiM-inspired two-scale masked reconstruction",
    "reference_doi": "10.1109/TMI.2025.3564382",
    "exact_published_reproduction": False,
    "architecture": "Compact Swin-inspired 3D",
    "patch_size": list(PATCH),
    "fine_mask_block": [4,4,4],
    "coarse_mask_block": [8,8,8],
    "expected_mask_fraction": MASK_RATIO,
    "alignment_weight": ALIGNMENT_WEIGHT,
    "epochs": EPOCHS,
    "steps_per_epoch": STEPS,
    "learning_rate": 0.001,
    "seed": SEED,
    "training_cases": train_ids,
    "infection_labels_used": False,
    "lung_labels_used": False,
    "reserved_cases_accessed": False,
    "device": "CPU",
    "scope": "COVID supporting experiment"
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

# Fixed training-case example for qualitative monitoring.
preview_rng = np.random.default_rng(2026)

preview = sample_patch(
    train_ids[0], preview_rng
)

preview_generator = torch.Generator()
preview_generator.manual_seed(2026)

preview_fine = block_mask(
    preview, 4, preview_generator
)

preview_coarse = block_mask(
    preview, 8, preview_generator
)

history = []

start_all = time.perf_counter()

print("\nSTARTING SELF-SUPERVISED PRETRAINING")
print("No segmentation labels are loaded.")
print("Output:", OUT, flush=True)

for epoch in range(1, EPOCHS+1):

    model.train()

    values = []
    start = time.perf_counter()

    order = np.resize(
        np.arange(len(train_ids)), STEPS
    )

    rng.shuffle(order)

    for step, index in enumerate(order, 1):

        case = train_ids[int(index)]

        x = sample_patch(case, rng)

        fine_mask = block_mask(
            x, 4, mask_generator
        )

        coarse_mask = block_mask(
            x, 8, mask_generator
        )

        optimizer.zero_grad(set_to_none=True)

        loss, fine, coarse, align, _, _ = ssl_forward(
            model, x, fine_mask, coarse_mask
        )

        assert torch.isfinite(loss).item()

        loss.backward()
        optimizer.step()

        values.append([
            loss.item(),
            fine.item(),
            coarse.item(),
            align.item()
        ])

        if step % 20 == 0:

            means = np.mean(values, axis=0)

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Step {step}/{STEPS} | "
                f"Loss={means[0]:.4f} | "
                f"Fine={means[1]:.4f} | "
                f"Coarse={means[2]:.4f}",
                flush=True
            )

    means = np.mean(values, axis=0)

    record = {
        "epoch": epoch,
        "total_loss": float(means[0]),
        "fine_reconstruction_mae": float(means[1]),
        "coarse_reconstruction_mae": float(means[2]),
        "feature_alignment_loss": float(means[3]),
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

    print(
        f"EPOCH {epoch} COMPLETE | "
        f"Loss={means[0]:.4f} | "
        f"Time={record['epoch_seconds']:.1f}s",
        flush=True
    )

# Fixed final epoch; no segmentation validation used
# to select the pretrained checkpoint.
encoder_prefixes = (
    "embed.", "stage1.", "down.", "stage2."
)

encoder_state = {
    key: value.cpu()
    for key, value in model.state_dict().items()
    if key.startswith(encoder_prefixes)
}

assert encoder_state

torch.save({
    "encoder_state_dict": encoder_state,
    "epoch": EPOCHS,
    "config": config
}, OUT / "pretrained_encoder.pt")

torch.save({
    "model_state_dict": model.state_dict(),
    "epoch": EPOCHS,
    "config": config
}, OUT / "pretrained_reconstruction_model.pt")

model.eval()

with torch.inference_mode():

    loss, fine, coarse, align, pf, pc = ssl_forward(
        model, preview,
        preview_fine, preview_coarse
    )

    fine_filled = (
        preview*(1-preview_fine)
        + pf*preview_fine
    )

    coarse_filled = (
        preview*(1-preview_coarse)
        + pc*preview_coarse
    )

z = PATCH[0]//2

images = [
    preview,
    preview*(1-preview_fine),
    fine_filled,
    preview,
    preview*(1-preview_coarse),
    coarse_filled
]

titles = [
    "Original CT",
    "Fine-scale masking",
    "Fine reconstruction",
    "Original CT",
    "Coarse-scale masking",
    "Coarse reconstruction"
]

fig, axes = plt.subplots(
    2, 3, figsize=(8, 5.5),
    constrained_layout=True
)

for ax, image, title in zip(
    axes.flat, images, titles
):

    ax.imshow(
        image[0,0,z].numpy(),
        cmap="gray", vmin=0, vmax=1
    )

    ax.set_title(title)
    ax.axis("off")

fig.suptitle(
    "Hierarchical masked CT reconstruction | Training example"
)

fig.savefig(
    OUT / "ssl_reconstruction.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "ssl_reconstruction.pdf",
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(
    figsize=(6,4),
    constrained_layout=True
)

for key, label in [
    ("total_loss", "Total loss"),
    ("fine_reconstruction_mae", "Fine reconstruction"),
    ("coarse_reconstruction_mae", "Coarse reconstruction"),
    ("feature_alignment_loss", "Feature alignment")
]:

    ax.plot(
        [r["epoch"] for r in history],
        [r[key] for r in history],
        marker="o", label=label
    )

ax.set_xlabel("Pretraining epoch")
ax.set_ylabel("Loss")
ax.legend(frameon=False)
ax.spines[["top","right"]].set_visible(False)

fig.savefig(
    OUT / "ssl_learning_curves.png",
    dpi=600, bbox_inches="tight"
)

fig.savefig(
    OUT / "ssl_learning_curves.pdf",
    bbox_inches="tight"
)

plt.close(fig)

summary = {
    "epochs_completed": EPOCHS,
    "optimizer_updates": EPOCHS*STEPS,
    "initial_epoch_loss": history[0]["total_loss"],
    "final_epoch_loss": history[-1]["total_loss"],
    "final_fine_mae":
        history[-1]["fine_reconstruction_mae"],
    "final_coarse_mae":
        history[-1]["coarse_reconstruction_mae"],
    "runtime_seconds":
        time.perf_counter()-start_all,
    "encoder_sha256": hashlib.sha256(
        (OUT / "pretrained_encoder.pt").read_bytes()
    ).hexdigest(),
    "infection_labels_used": False,
    "validation_cases_accessed": False,
    "reserved_cases_accessed": False,
    "exact_published_mim_reproduction": False
}

(OUT / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\nSELF-SUPERVISED PRETRAINING COMPLETE")
print(json.dumps(summary, indent=2))
print("Saved:", OUT)

