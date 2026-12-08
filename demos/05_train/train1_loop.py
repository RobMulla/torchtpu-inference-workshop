# Train a small CNN on MNIST on one chip.
# Modes: eager, compiled (torch.compile).
# bfloat16, one batch shape, and the loss stays
# on the chip until it is printed.
import sys
import time

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from data import load

mode = (sys.argv + ["eager"])[1]
device = "tpu"
bf16 = torch.bfloat16
BATCH, STEPS, EVERY = 256, 200, 25

(x, y), (xt, yt) = load()

torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(1, 32, 3), nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3), nn.ReLU(),
    nn.MaxPool2d(2), nn.Flatten(),
    nn.Linear(1600, 128), nn.ReLU(),
    nn.Linear(128, 10),
).to(device, dtype=bf16)
opt = torch.optim.SGD(model.parameters(),
                      lr=0.05, momentum=0.9)
if mode == "compiled":
    model = torch.compile(model, backend="tpu")


def batch(x, y, i):  # the i-th, always BATCH long
    i %= len(x) // BATCH  # past the end: again
    s = slice(i * BATCH, (i + 1) * BATCH)
    return (x[s].to(device, dtype=bf16),
            y[s].to(device))


total = torch.zeros((), device=device)
t0 = time.perf_counter()
for i in range(1, STEPS + 1):
    xb, yb = batch(x, y, i - 1)
    loss = cross_entropy(model(xb), yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    total += loss.detach()  # no .item() here
    if i == 1 or i % EVERY == 0:
        n = 1 if i == 1 else EVERY - (i == EVERY)
        mean = total.item() / n  # one read
        dt = time.perf_counter() - t0
        print(f"{mode} step {i:3d}: loss {mean:.3f}"
              f"  {dt * 1000 / n:8.1f} ms/step")
        total.zero_()
        t0 = time.perf_counter()

correct = torch.zeros((), device=device)
with torch.no_grad():
    for i in range(4):  # held-out images
        xb, yb = batch(xt, yt, i)
        correct += (model(xb).argmax(1) == yb).sum()
print(f"accuracy on {4 * BATCH} held-out images:"
      f" {correct.item() / (4 * BATCH):.1%}")
