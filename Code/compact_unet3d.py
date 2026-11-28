import torch
import torch.nn as nn
import torch.nn.functional as F
import time
import json
from pathlib import Path
from datetime import datetime


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels, out_channels,
                kernel_size=3, padding=1
            ),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(0.01, inplace=True),

            nn.Conv3d(
                out_channels, out_channels,
                kernel_size=3, padding=1
            ),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(0.01, inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class CompactUNet3D(nn.Module):
    def __init__(self, in_channels=1, base=8):
        super().__init__()

        self.enc1 = ConvBlock3D(in_channels, base)
        self.enc2 = ConvBlock3D(base, base * 2)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = ConvBlock3D(
            base * 2, base * 4
        )

        self.up2 = nn.ConvTranspose3d(
            base * 4, base * 2, 2, stride=2
        )

        self.dec2 = ConvBlock3D(
            base * 4, base * 2
        )

        self.up1 = nn.ConvTranspose3d(
            base * 2, base, 2, stride=2
        )

        self.dec1 = ConvBlock3D(base * 2, base)

        self.output = nn.Conv3d(base, 1, 1)

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))

        b = self.bottleneck(self.pool(e2))

        d2 = self.up2(b)
        d2 = self.dec2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = self.up1(d2)
        d1 = self.dec1(
            torch.cat([d1, e1], dim=1)
        )

        return self.output(d1)


def benchmark():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    root = Path(__file__).resolve().parents[1]

    out = root / "Results" / (
        "unet3d_benchmark_" +
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    out.mkdir(parents=True, exist_ok=False)

    model = CompactUNet3D(
        in_channels=1,
        base=8
    ).cpu()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    x = torch.rand(1, 1, 32, 64, 64)
    y = (torch.rand_like(x) > 0.95).float()

    params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Model: Compact 3D U-Net", flush=True)
    print("Device: CPU", flush=True)
    print("Threads:", torch.get_num_threads())
    print("Trainable parameters:", params)
    print("Input shape:", tuple(x.shape))

    timings = []

    for step in range(6):

        start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        assert logits.shape == y.shape

        loss = F.binary_cross_entropy_with_logits(
            logits, y
        )

        loss.backward()
        optimizer.step()

        elapsed = time.perf_counter() - start

        assert torch.isfinite(loss).item()

        if step > 0:
            timings.append(elapsed)

        print(
            f"Step {step+1}/6 | "
            f"Loss: {loss.item():.6f} | "
            f"Time: {elapsed:.3f} s",
            flush=True
        )

    model.eval()

    with torch.no_grad():
        prediction = torch.sigmoid(model(x))

    summary = {
        "architecture": "Compact 3D U-Net",
        "device": "CPU",
        "threads": torch.get_num_threads(),
        "trainable_parameters": params,
        "input_shape": list(x.shape),
        "output_shape": list(prediction.shape),
        "mean_training_step_seconds":
            sum(timings) / len(timings),
        "training_step_seconds": timings,
        "data": "Synthetic tensors",
        "purpose": "Architecture and CPU feasibility test",
        "clinical_performance_evaluated": False
    }

    (out / "benchmark.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("Saved:", out)
    print("3D U-NET BENCHMARK COMPLETE")


if __name__ == "__main__":
    benchmark()
