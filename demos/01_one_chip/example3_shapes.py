# One compiled model, five input lengths.
# Modes: static (every length as it comes),
# pad (round each input up to the next 256).
import sys
import time

import torch
from torch import nn
from torch.nn.functional import pad

mode = (sys.argv + ["static"])[1]
device = "tpu"

model = nn.Sequential(*[
    nn.Sequential(nn.LayerNorm(1024),
                  nn.Linear(1024, 4096), nn.GELU(),
                  nn.Linear(4096, 1024))
    for _ in range(12)
]).to(device)
model = torch.compile(model, backend="tpu")

lengths = [512, 500, 600, 500, 700]

with torch.no_grad():
    for seq in lengths:
        x = torch.randn(16, seq, 1024)  # host side
        if mode == "pad":  # up to the next 256
            x = pad(x, (0, 0, 0, -seq % 256))
        x = x.to(device)
        for i in range(1, 4):
            t0 = time.perf_counter()
            y = model(x)
            torch.accelerator.synchronize()  # wait
            ms = (time.perf_counter() - t0) * 1000
            print(f"seq {seq} as {x.shape[1]:4d}"
                  f"  step {i}: {ms:8.1f} ms")
