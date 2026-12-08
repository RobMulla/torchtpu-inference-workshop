# Do not make the chip wait for the host.
# Modes: every_step (loss.item() at each step),
# every_n (the loss is added up on the chip and
# read once every 50 steps).
import sys
import time

import torch
from torch import nn
from torch.nn.functional import cross_entropy

from data import load

mode = (sys.argv + ["every_step"])[1]
device = "tpu"
bf16 = torch.bfloat16
BATCH, STEPS, EVERY = 256, 200, 50

(x, y), _ = load()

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
model = torch.compile(model, backend="tpu")

total = torch.zeros((), device=device)
t0 = time.perf_counter()
for i in range(1, STEPS + 1):
    j = (i - 1) % (len(x) // BATCH)  # whole ones
    s = slice(j * BATCH, (j + 1) * BATCH)
    xb = x[s].to(device, dtype=bf16)
    yb = y[s].to(device)
    loss = cross_entropy(model(xb), yb)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if mode == "every_step":
        total += loss.item()  # the host waits
    else:
        total += loss.detach()  # stays on chip
    if i % EVERY == 0:
        mean = total.item() / EVERY
        dt = time.perf_counter() - t0
        print(f"{mode} steps {i - EVERY + 1:3d}"
              f"-{i:3d}: loss {mean:.3f}"
              f"  {EVERY / dt:7.1f} steps/s")
        total.zero_()
        t0 = time.perf_counter()
