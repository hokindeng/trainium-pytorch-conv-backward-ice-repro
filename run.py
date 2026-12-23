"""Eager mode: neuronx-cc fails while compiling the backward pass of some depthwise convolution shapes.

    python run.py [BATCH=1] [CHANNELS=6] [MAP=38] [KERNEL=3] [STRIDE=2]

    (no arguments)   3x3, stride 2, 6 channels, 38x38, batch 1   -> NCC_IBCG901 "Too many strides!"
    8 17 36 5 1      5x5, stride 1, 17 channels, 36x36, batch 8  -> [F139] neuronx-cc terminated abnormally
    1 6 37 3 2       one pixel smaller                           -> works

The forward pass runs; the error is raised by loss.backward().
"""
import re
import sys

import torch
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

a = [int(v) for v in sys.argv[1:]]
batch, ch, size, k, stride = (a + [1, 6, 38, 3, 2][len(a):])[:5]

print(versions())
print(f"Conv2d({ch}, {ch}, {k}, stride={stride}, padding={k // 2}, groups={ch}), input {batch}x{ch}x{size}x{size}")
torch.manual_seed(0)
conv = torch.nn.Conv2d(ch, ch, k, stride=stride, padding=k // 2, groups=ch).to("neuron")
x = torch.randn(batch, ch, size, size).to("neuron")
loss = conv(x).pow(2).mean()
print(f"  forward ok, loss {float(loss.detach().cpu()):.5f}")
try:
    loss.backward()
    grad = float(conv.weight.grad.cpu().norm())
    print(f"  backward ok, weight.grad norm {grad:.5f}")
    print("RESULT: works")
except Exception as e:  # noqa: BLE001
    msg = " ".join(str(e).split())
    hit = re.search(r"(\[?NCC_[A-Z]+\d+\][^\"]*?|\[F\d+\] [^\"]*?)(?= - Please|\"|$)", msg)
    op = re.search(r"operation=([\w:]+)", msg)
    print(f"  backward: {type(e).__name__}: {op.group(1) + ': ' if op else ''}{hit.group(0) if hit else msg[:300]}")
    print("RESULT: BUG REPRODUCED (compiler error in the backward pass)")
