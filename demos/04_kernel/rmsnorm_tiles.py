# The Pallas RMSNorm again, with the tile (rows per grid step) swept.
# Each tile is one kernel: compiled on its first call, then timed.
import sys
import time

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import torch

eps = 1e-6
tiles = [int(t) for t in sys.argv[1:]] or [8, 64, 256, 512, 1024]


def rmsnorm_kernel(x_ref, w_ref, o_ref):  # one tile of rows
    x = x_ref[...]
    ms = jnp.mean(x * x, axis=-1, keepdims=True)
    o_ref[...] = x * jax.lax.rsqrt(ms + eps) * w_ref[...]


def make(tile):
    def rmsnorm_jax(x: jax.Array, w: jax.Array) -> jax.Array:
        rows = x.reshape(-1, x.shape[-1])
        n, d = rows.shape
        out = pl.pallas_call(
            rmsnorm_kernel,
            grid=(n // tile,),
            in_specs=[pl.BlockSpec((tile, d), lambda i: (i, 0)),
                      pl.BlockSpec((1, d), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((tile, d), lambda i: (i, 0)),
            out_shape=jax.ShapeDtypeStruct(rows.shape, rows.dtype),
        )(rows, w.reshape(1, d))
        return out.reshape(x.shape)

    name = f"pallas::rmsnorm_{tile}"
    return torch.tpu.pallas.jax_op(name, rmsnorm_jax)


x = torch.randn(16, 512, 1024, device="tpu")  # 8192 rows of 1024
w = torch.ones(1024, device="tpu")
rows = x.shape[0] * x.shape[1]

with torch.no_grad():
    for tile in tiles:
        f = make(tile)
        try:
            f(x, w)  # the first call compiles the kernel
            torch.accelerator.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                y = f(x, w)
            torch.accelerator.synchronize()
            ms = (time.perf_counter() - t0) * 10  # per call
            print(f"tile {tile:5d} rows  grid {rows // tile:5d} steps"
                  f"  {ms:.3f} ms")
        except Exception as e:  # the block does not fit on chip
            why = "out of memory" if "out of memory" in str(e) \
                else str(e).strip().splitlines()[0][:40]
            print(f"tile {tile:5d} rows  grid {rows // tile:5d} steps"
                  f"  failed: {why}")
