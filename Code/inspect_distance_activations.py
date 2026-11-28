import json
from pathlib import Path

import numpy as np
import torch
from compact_unet import CompactUNet

root = Path(__file__).resolve().parents[1]
run = root / "Experiments/lung_distance_trial_20261120_225226_180176"
torch.set_num_threads(4)

checkpoint = torch.load(
    run / "best_model.pt", map_location="cpu", weights_only=True
)
model = CompactUNet(in_channels=3, base=8)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# Training case only; no reserved cases.
with np.load(
    root / "Processed_Data/CoronaCases128/coronacases_001.npz",
    allow_pickle=False
) as data:
    z = int(np.argmax(data["target"].sum(axis=(1, 2))))
    x = torch.from_numpy(np.stack(
        [data[k][z] for k in ("ct", "lung", "distance")],
        axis=0
    )[None].astype(np.float32))

report = {}
handles = []

def capture(name):
    def hook(module, inputs, output):
        a = output.detach()
        report[name] = {
            "min": float(a.min()),
            "max": float(a.max()),
            "std": float(a.std()),
            "zero_fraction": float((a == 0).float().mean()),
            "finite": bool(torch.isfinite(a).all())
        }
    return hook

for name in ("enc1", "enc2", "bridge", "dec2", "dec1", "output"):
    handles.append(
        getattr(model, name).register_forward_hook(capture(name))
    )

with torch.inference_mode():
    model(x)

for handle in handles:
    handle.remove()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Output bias:", model.output.bias.detach().tolist())
print(json.dumps(report, indent=2))

(run / "activation_diagnostic.json").write_text(
    json.dumps(report, indent=2), encoding="utf-8"
)
print("Activation diagnostic saved.")
