import json
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F


def partition(x, w):
    b, d, h, width, c = x.shape

    return (
        x.reshape(
            b, d//w, w, h//w, w,
            width//w, w, c
        )
        .permute(0, 1, 3, 5, 2, 4, 6, 7)
        .reshape(-1, w**3, c)
    )


def reverse_windows(x, w, shape):
    b, d, h, width, c = shape

    return (
        x.reshape(
            b, d//w, h//w, width//w,
            w, w, w, c
        )
        .permute(0, 1, 4, 2, 5, 3, 6, 7)
        .reshape(b, d, h, width, c)
    )


class WindowAttention3D(nn.Module):

    def __init__(self, dim, heads, window=4):
        super().__init__()

        assert dim % heads == 0

        self.dim = dim
        self.heads = heads
        self.window = window
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, 3*dim)
        self.proj = nn.Linear(dim, dim)

        self.relative_bias = nn.Parameter(
            torch.zeros(
                (2*window-1)**3, heads
            )
        )

        coords = torch.stack(
            torch.meshgrid(
                *[torch.arange(window)]*3,
                indexing="ij"
            )
        ).flatten(1)

        relative = (
            coords[:, :, None]
            - coords[:, None, :]
        )

        relative += window-1

        index = (
            relative[0]*(2*window-1)**2
            + relative[1]*(2*window-1)
            + relative[2]
        )

        self.register_buffer(
            "relative_index", index
        )

        nn.init.trunc_normal_(
            self.relative_bias, std=0.02
        )

    def forward(self, x, mask=None):

        b, n, c = x.shape

        qkv = (
            self.qkv(x)
            .reshape(
                b, n, 3,
                self.heads, self.head_dim
            )
            .permute(2, 0, 3, 1, 4)
        )

        q, k, v = qkv.unbind(0)

        attention = (
            q * self.scale
        ) @ k.transpose(-2, -1)

        bias = self.relative_bias[
            self.relative_index
        ].permute(2, 0, 1)

        attention = attention + bias[None]

        if mask is not None:

            nw = mask.shape[0]

            attention = attention.reshape(
                b//nw, nw,
                self.heads, n, n
            )

            attention = (
                attention
                + mask[None, :, None]
            )

            attention = attention.reshape(
                b, self.heads, n, n
            )

        attention = attention.softmax(dim=-1)

        output = (
            (attention @ v)
            .transpose(1, 2)
            .reshape(b, n, c)
        )

        return self.proj(output)


class SwinBlock3D(nn.Module):

    def __init__(
        self, dim, heads,
        window=4, shift=0
    ):
        super().__init__()

        self.window = window
        self.shift = shift

        self.norm1 = nn.LayerNorm(dim)

        self.attention = WindowAttention3D(
            dim, heads, window
        )

        self.norm2 = nn.LayerNorm(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim*2),
            nn.GELU(),
            nn.Linear(dim*2, dim)
        )

    def make_mask(self, d, h, width, device):

        w = self.window
        s = self.shift

        mask = torch.zeros(
            (1, d, h, width, 1),
            device=device
        )

        regions = (
            slice(0, -w),
            slice(-w, -s),
            slice(-s, None)
        )

        count = 0

        for z in regions:
            for y in regions:
                for x in regions:
                    mask[:, z, y, x, :] = count
                    count += 1

        windows = partition(mask, w).squeeze(-1)

        difference = (
            windows[:, :, None]
            - windows[:, None, :]
        )

        return torch.zeros_like(
            difference
        ).masked_fill(
            difference != 0, -100.0
        )

    def forward(self, x):

        shortcut = x
        x = self.norm1(x)

        b, d, h, width, c = x.shape
        w = self.window

        assert all(
            n % w == 0
            for n in (d, h, width)
        )

        mask = None

        if self.shift:

            x = torch.roll(
                x,
                shifts=(-self.shift,)*3,
                dims=(1, 2, 3)
            )

            mask = self.make_mask(
                d, h, width, x.device
            )

        windows = partition(x, w)

        windows = self.attention(
            windows, mask
        )

        x = reverse_windows(
            windows, w,
            (b, d, h, width, c)
        )

        if self.shift:
            x = torch.roll(
                x,
                shifts=(self.shift,)*3,
                dims=(1, 2, 3)
            )

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x


class SwinStage3D(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()

        self.blocks = nn.Sequential(
            SwinBlock3D(
                dim, heads,
                window=4, shift=0
            ),
            SwinBlock3D(
                dim, heads,
                window=4, shift=2
            )
        )

    def forward(self, x):

        x = x.permute(0, 2, 3, 4, 1)
        x = self.blocks(x)

        return x.permute(
            0, 4, 1, 2, 3
        ).contiguous()


class CompactSwin3D(nn.Module):

    def __init__(self, in_channels=1, dim=16):
        super().__init__()

        self.embed = nn.Conv3d(
            in_channels, dim,
            kernel_size=4, stride=4
        )

        self.stage1 = SwinStage3D(
            dim, heads=2
        )

        self.down = nn.Conv3d(
            dim, dim*2,
            kernel_size=2, stride=2
        )

        self.stage2 = SwinStage3D(
            dim*2, heads=4
        )

        self.up = nn.ConvTranspose3d(
            dim*2, dim,
            kernel_size=2, stride=2
        )

        self.fusion = nn.Sequential(
            nn.Conv3d(
                dim*2, dim,
                kernel_size=3, padding=1
            ),
            nn.InstanceNorm3d(dim),
            nn.LeakyReLU(0.01)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(
                dim, 8,
                kernel_size=2, stride=2
            ),
            nn.LeakyReLU(0.01),

            nn.ConvTranspose3d(
                8, 8,
                kernel_size=2, stride=2
            ),
            nn.LeakyReLU(0.01),

            nn.Conv3d(
                8, 1, kernel_size=1
            )
        )

    def encode(self, x):

        e1 = self.stage1(
            self.embed(x)
        )

        e2 = self.stage2(
            self.down(e1)
        )

        return e1, e2

    def forward(self, x):

        e1, e2 = self.encode(x)

        decoded = self.up(e2)

        decoded = self.fusion(
            torch.cat(
                [decoded, e1], dim=1
            )
        )

        return self.decoder(decoded)


def benchmark():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    model = CompactSwin3D(
        in_channels=1, dim=16
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    x = torch.rand(1, 1, 32, 64, 64)
    y = (torch.rand_like(x) > 0.95).float()

    # Verify window partition/reversal.
    test = torch.rand(1, 8, 16, 16, 16)

    restored = reverse_windows(
        partition(test, 4),
        4, test.shape
    )

    assert torch.equal(test, restored)

    parameters = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("Compact 3D Swin Transformer")
    print("Parameters:", parameters)
    print("Device: CPU")
    print("Threads:", torch.get_num_threads())
    print("Window reconstruction: PASS")

    times = []

    for step in range(6):

        start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)

        logits = model(x)

        assert logits.shape == y.shape

        loss = F.binary_cross_entropy_with_logits(
            logits, y
        )

        assert torch.isfinite(loss).item()

        loss.backward()
        optimizer.step()

        elapsed = time.perf_counter()-start

        if step > 0:
            times.append(elapsed)

        print(
            f"Step {step+1}/6 | "
            f"Loss={loss.item():.6f} | "
            f"Time={elapsed:.3f}s",
            flush=True
        )

    summary = {
        "architecture": "Compact Swin-inspired 3D",
        "parameters": parameters,
        "input_shape": list(x.shape),
        "output_shape": list(logits.shape),
        "embedding_dimension": 16,
        "window_size": [4, 4, 4],
        "shift_size": [2, 2, 2],
        "mean_training_step_seconds":
            sum(times)/len(times),
        "device": "CPU",
        "data": "Synthetic tensors",
        "window_reconstruction_test": "PASS",
        "scope": "Architecture feasibility only"
    }

    root = Path(__file__).resolve().parents[1]

    out = root / "Results" / (
        "swin3d_benchmark_" +
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )
    )

    out.mkdir(parents=True, exist_ok=False)

    (out / "benchmark.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))
    print("3D SWIN BENCHMARK COMPLETE")
    print("Saved:", out)


if __name__ == "__main__":
    benchmark()

