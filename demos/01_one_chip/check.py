# Is the TPU there? Ask PyTorch.
import torch

acc = torch.accelerator
print("available:", acc.is_available())
print("device:   ", acc.current_accelerator())
print("count:    ", acc.device_count())

# two 2x2 matrices of ones, multiplied on the chip
x = torch.ones(2, 2, device="tpu")
print("sum:      ", (x @ x).sum().item())  # 8.0
