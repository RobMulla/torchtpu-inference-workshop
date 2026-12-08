# MNIST as tensors, with no extra packages: the
# four idx files, downloaded once, read with numpy.
# Without a network: synthetic images instead.
import gzip
import os
import urllib.request

import numpy as np
import torch

URL = ("https://storage.googleapis.com/"
       "cvdf-datasets/mnist/")
CACHE = os.path.expanduser("~/.cache/mnist")
NAMES = ["train-images-idx3", "train-labels-idx1",
         "t10k-images-idx3", "t10k-labels-idx1"]


def idx(name):
    path = f"{CACHE}/{name}-ubyte.gz"
    if not os.path.exists(path):
        url = URL + name + "-ubyte.gz"
        with urllib.request.urlopen(
                url, timeout=10) as r:
            raw = r.read()
        gzip.decompress(raw)  # a whole file?
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw)
    with gzip.open(path) as f:
        raw = f.read()
    skip = 16 if "images" in name else 8
    a = np.frombuffer(raw, np.uint8, offset=skip)
    return torch.from_numpy(a.copy())


def synthetic(n, seed):
    # ten fixed random images, one per class, and
    # noise on top: a rule a model can learn.
    # Scaled to mean 0, std 1, as MNIST is below.
    g = torch.Generator().manual_seed(0)
    means = torch.randn(10, 1, 28, 28, generator=g)
    g.manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    noise = torch.randn(n, 1, 28, 28, generator=g)
    return (means[y] + noise) / 2 ** 0.5, y


def load():
    """Train and test (images, labels), on the
    host: float32 [n, 1, 28, 28] and int64 [n]."""
    try:
        a = [idx(name) for name in NAMES]
    except (OSError, EOFError, ValueError) as e:
        print(f"no MNIST ({type(e).__name__}):"
              " using synthetic images")
        return (synthetic(60000, 1),
                synthetic(10000, 2))

    def images(t):
        t = t.view(-1, 1, 28, 28).float() / 255
        return (t - 0.1307) / 0.3081

    return ((images(a[0]), a[1].long()),
            (images(a[2]), a[3].long()))
