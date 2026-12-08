# Fixed shapes: a dataset that does not divide
# into whole batches, for two epochs.
# Modes: ragged (the last batch is short),
# drop_last (the short batch is left out).
import sys
import time

import torch
from torch import nn
from torch.nn.functional import cross_entropy
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from data import load

mode = (sys.argv + ["ragged"])[1]
device = "tpu"
bf16 = torch.bfloat16
BATCH = 256
N = 6 * BATCH + 100  # six batches and a bit

(x, y), _ = load()
loader = DataLoader(
    TensorDataset(x[:N], y[:N]), batch_size=BATCH,
    drop_last=(mode == "drop_last"))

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

for epoch in (1, 2):
    for i, (xb, yb) in enumerate(loader, 1):
        t0 = time.perf_counter()
        xb = xb.to(device, dtype=bf16)
        yb = yb.to(device)
        loss = cross_entropy(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        torch.accelerator.synchronize()  # wait
        ms = (time.perf_counter() - t0) * 1000
        print(f"epoch {epoch} step {i}:"
              f" batch of {len(yb):3d}"
              f"  {ms:8.1f} ms")
