import json
import platform
import statistics
import time
from pathlib import Path

import torch
from compact_unet import CompactUNet

root = Path(__file__).resolve().parents[1]
torch.manual_seed(42)
torch.set_num_threads(4)
torch.set_num_interop_threads(1)

results = []
for channels in (1, 2):
    model = CompactUNet(in_channels=channels, base=8)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.randn(4, channels, 128, 128)
    target = (torch.rand(4, 1, 128, 128) > 0.9).float()
    times = []

    for step in range(12):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, target
        )
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss.")
        loss.backward()
        optimizer.step()
        elapsed = time.perf_counter() - start

        # Exclude the first two steps as warm-up.
        if step >= 2:
            times.append(elapsed)

    result = {
        "input_channels": channels,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": 4,
        "image_size": [128, 128],
        "threads": torch.get_num_threads(),
        "timed_steps": len(times),
        "median_seconds_per_training_step": statistics.median(times),
        "mean_seconds_per_training_step": statistics.mean(times),
        "synthetic_images_per_second": 4 / statistics.mean(times),
    }
    results.append(result)
    print(json.dumps(result, indent=2), flush=True)

report = {
    "purpose": "Synthetic CPU timing; not accuracy evaluation.",
    "torch_version": torch.__version__,
    "python_version": platform.python_version(),
    "architecture": "CompactUNet, base=8",
    "results": results,
    "limitations": (
        "Excludes disk loading, preprocessing, validation and checkpoint "
        "saving. Short benchmark may overestimate sustained laptop speed."
    ),
}
out = root / "Experiments" / "cpu_benchmark"
out.mkdir(parents=True, exist_ok=True)
path = out / "benchmark.json"
path.write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\nSaved benchmark:", path)
