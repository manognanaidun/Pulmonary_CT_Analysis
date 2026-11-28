from pathlib import Path
import json
import numpy as np
import torch
from compact_unet import CompactUNet

root = Path(__file__).resolve().parents[1]
run = root / "Experiments/lung_distance_trial_20261120_225226_180176"
torch.set_num_threads(4)

print("GENERATED SCRIPT SETTINGS")
script = (root / "Code/train_lung_distance_trial.py").read_text(
    encoding="utf-8-sig"
)
for line in script.splitlines():
    if any(text in line for text in (
        "np.stack", "CompactUNet(", "in_channels",
        "range(1,", "batch_size=", "learning_rate"
    )):
        print(line.strip())

checkpoint = torch.load(
    run / "best_model.pt", map_location="cpu", weights_only=True
)
model = CompactUNet(
    in_channels=checkpoint["in_channels"], base=checkpoint["base"]
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nSaved best epoch:", checkpoint["epoch"])
print("Input channels:", checkpoint["in_channels"])
print("Parameters:", sum(p.numel() for p in model.parameters()))

results = []
for case in checkpoint["split"]["validation"]:
    with np.load(
        root / "Processed_Data/CoronaCases128" / f"{case}.npz",
        allow_pickle=False
    ) as data:
        x = np.stack(
            [data[k] for k in ("ct", "lung", "distance")], axis=1
        ).astype(np.float32)
        target = data["target"] > 0

    print("\nCase:", case, "Input shape:", x.shape)
    for channel, name in enumerate(("ct", "lung", "distance")):
        a = x[:, channel]
        print(name, "range:", float(a.min()), float(a.max()),
              "finite:", bool(np.isfinite(a).all()))

    outputs = []
    with torch.inference_mode():
        for start in range(0, len(x), 8):
            outputs.append(
                model(torch.from_numpy(
                    np.ascontiguousarray(x[start:start+8])
                ))[:, 0].numpy()
            )
    logits = np.concatenate(outputs)
    if not np.isfinite(logits).all():
        raise RuntimeError("Non-finite logits.")
    probability = torch.sigmoid(torch.from_numpy(logits)).numpy()
    prediction = probability >= 0.5
    intersection = int((prediction & target).sum())
    denominator = int(prediction.sum() + target.sum())

    result = {
        "case": case,
        "logit_percentiles": np.percentile(
            logits, [0, 1, 50, 99, 100]
        ).tolist(),
        "probability_percentiles": np.percentile(
            probability, [0, 1, 50, 99, 100]
        ).tolist(),
        "mean_probability_on_reference": float(probability[target].mean()),
        "mean_probability_off_reference": float(probability[~target].mean()),
        "predicted_voxels_at_0_5": int(prediction.sum()),
        "reference_voxels": int(target.sum()),
        "dice_at_0_5": 2 * intersection / denominator if denominator else 1.0
    }
    print(json.dumps(result, indent=2))
    results.append(result)

# Gradient check on a fresh model, without modifying the saved model.
torch.manual_seed(42)
fresh = CompactUNet(in_channels=3, base=8)
with np.load(
    root / "Processed_Data/CoronaCases128/coronacases_001.npz",
    allow_pickle=False
) as data:
    counts = data["target"].sum(axis=(1, 2))
    z = int(np.argmax(counts))
    bx = torch.from_numpy(np.stack(
        [data[k][z] for k in ("ct", "lung", "distance")], axis=0
    )[None].astype(np.float32))
    by = torch.from_numpy(data["target"][z][None, None].astype(np.float32))

loss = torch.nn.functional.binary_cross_entropy_with_logits(fresh(bx), by)
loss.backward()
gradient = fresh.enc1.layers[0].weight.grad
print("\nFRESH MODEL GRADIENT CHECK")
print("Loss:", float(loss.detach()))
print("First-layer gradient finite:", bool(torch.isfinite(gradient).all()))
print("Absolute gradient sum by input channel:",
      gradient.abs().sum(dim=(0, 2, 3)).tolist())

(run / "diagnostic.json").write_text(
    json.dumps(results, indent=2), encoding="utf-8"
)
print("\nDiagnostic saved. Original checkpoints unchanged.")
