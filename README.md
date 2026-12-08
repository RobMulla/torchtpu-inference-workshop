# Inference with TorchTPU

The material from the **Inference with TorchTPU** sessions: the files behind each live
demo, three notebooks that do the same on one chip, and the slides.

| Session | Slides |
|---|---|
| Cambridge workshop, Dec 8, 2026 (a follow-along: [`WORKSHOP.md`](WORKSHOP.md)) | [`slides/inference-with-torchtpu-cambridge-2026-12-08.pdf`](slides/inference-with-torchtpu-cambridge-2026-12-08.pdf) |
| TPU Builders tech talk, Dec 4, 2026 (30 minutes) | [`slides/inference-with-torchtpu-tpu-builders-2026-12-04.pdf`](slides/inference-with-torchtpu-tpu-builders-2026-12-04.pdf) |
| TorchTPU DevLabs workshop, Nov 9, 2026 (30 minutes) | [`slides/inference-with-torchtpu-devlabs-2026-11-09.pdf`](slides/inference-with-torchtpu-devlabs-2026-11-09.pdf) |

**Have a TPU VM with one chip?** Clone this repository on it, run `bash setup.sh`, then
`bash tools/session.sh`, and follow [`WORKSHOP.md`](WORKSHOP.md): every demo below in five
steps, on one v6e-1.

TorchTPU makes a Cloud TPU a PyTorch device. The sessions are three parts, with live demos
on real chips:

1. **TorchTPU: the TPU is a PyTorch device.** Set the device, debug in eager mode, ship
   with `torch.compile`. Demo 1: one script on one chip, in eager mode, then with
   `TORCH_TPU_DEFER_AND_FUSE=1`, then under `torch.compile`.
2. **Inference 101: what decides serving speed.** The chip, shapes fixed at compile time,
   attention and the KV cache, prefill and decode, HBM capacity and bandwidth. In the
   Dec 4 talk, one live run: one compiled model called with five input lengths, as they
   come and then padded to a few sizes.
3. **vLLM and SGLang on TorchTPU.** The engines install and run the way you know; the TPU
   work is underneath, in kernels they ship. Demo 2: SGLang, one long prompt asked about
   twice (the prefix cache). Demo 3: vLLM, one request, then sixty-four at once (continuous
   batching), and in the Dec 4 talk the same burst with long contexts next to the engine's
   own counters, until the KV cache fills. The Dec 4 talk ends on kernels: RMSNorm in
   plain ops, then as one Pallas kernel.

## What is here

| Folder | What | Needs |
|---|---|---|
| [`WORKSHOP.md`](WORKSHOP.md), [`setup.sh`](setup.sh), [`tools/`](tools/) | The follow-along: one set-up script (TorchTPU, vLLM, the model, a chip monitor), a two-pane session (`tools/session.sh`), and `tools/engine.sh` to start and stop a serving engine | a TPU VM, one chip |
| [`agent_suite/`](agent_suite/) | The second part of the Cambridge workshop: the TPU agent suite, hands-on. `install.sh` installs its release into Claude Code or Antigravity on the TPU VM; the page has three hands-on steps on a small model | a TPU VM, one chip; a coding agent |
| [`demos/01_one_chip/`](demos/01_one_chip/) | Demo 1: one MLP, on the CPU, on the TPU in eager mode (and the same file again with `TORCH_TPU_DEFER_AND_FUSE=1`), and under `torch.compile`; `profiler.py eager\|defer\|compiled` is the same model under the standard PyTorch profiler (`torch.profiler` with the TPU activity), viewed in XProf, the TPU profiler in TensorBoard. `example3_shapes.py static\|pad` calls one compiled model with five input lengths: a compile for each new length, or for each padded size. `hlo.sh` runs the compiled example with the compiler's dump on and counts what it built | a TPU VM, one chip |
| [`demos/02_sglang/`](demos/02_sglang/) | Demo 2: SGLang serving Qwen3-32B across four chips; one long prompt asked about twice, showing the prefix cache. `ask.py 8000` asks a vLLM server instead (the follow-along does, on one chip) | a TPU VM, four chips |
| [`demos/03_vllm/`](demos/03_vllm/) | Demo 3: vLLM serving the same model the same way; one request, then sixty-four at once. `burst.py N CTX` pads every request with about `CTX` tokens of its own context; `kv_watch.py` prints the engine's counters while it runs (KV cache in use, requests running and waiting, evictions, tokens per second); `profile.sh` profiles the running server over one burst | a TPU VM, four chips or one |
| [`demos/04_kernel/`](demos/04_kernel/) | The kernel demo (Dec 4 talk): RMSNorm in plain PyTorch ops, then as a Pallas kernel called from PyTorch, both profiled; `rmsnorm_tiles.py` runs the same kernel at several tile sizes; `rmsnorm_compiled.py` is the plain ops under `torch.compile` | a TPU VM, one chip |
| [`demos/05_train/`](demos/05_train/) | Training on one chip (the Cambridge workshop's training part): a small CNN on MNIST. `train1_loop.py eager\|compiled` is the training loop in bfloat16 with fixed batch shapes and the loss kept on the chip; `train2_shapes.py ragged\|drop_last` shows the compile a short last batch costs; `train3_sync.py every_step\|every_n` reads the loss at each step or every 50. `data.py` downloads MNIST with no extra packages | a TPU VM, one chip |
| [`demos/setup/`](demos/setup/) | Install scripts for the three environments (TorchTPU; SGLang; vLLM), from the projects' own READMEs | |
| [`notebooks/`](notebooks/) | The three demos on **one chip and a small model** (`Qwen/Qwen3-0.6B`), numbered like the demos, for Colab's TPU runtime or a single-chip VM; badges below | Colab |
| [`slides/`](slides/) | Each session's deck as a PDF (one page per slide, as shown) | |

## Notebooks

Each opens in Colab from this repository (*Runtime → Change runtime type → TPU*); see
[`notebooks/README.md`](notebooks/README.md) for how they run. If TPU runtimes are scarce,
the first one does all three demos in one runtime.

- All three demos, one runtime: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RobMulla/torchtpu-inference-workshop/blob/main/notebooks/00_all_three_demos.ipynb) [`notebooks/00_all_three_demos.ipynb`](notebooks/00_all_three_demos.ipynb)
- Demo 1, TorchTPU on one chip: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RobMulla/torchtpu-inference-workshop/blob/main/notebooks/01_torchtpu_one_chip.ipynb) [`notebooks/01_torchtpu_one_chip.ipynb`](notebooks/01_torchtpu_one_chip.ipynb)
- Demo 2, SGLang on TorchTPU: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RobMulla/torchtpu-inference-workshop/blob/main/notebooks/02_sglang_torchtpu.ipynb) [`notebooks/02_sglang_torchtpu.ipynb`](notebooks/02_sglang_torchtpu.ipynb)
- Demo 3, vLLM on TorchTPU: [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RobMulla/torchtpu-inference-workshop/blob/main/notebooks/03_vllm_torchtpu.ipynb) [`notebooks/03_vllm_torchtpu.ipynb`](notebooks/03_vllm_torchtpu.ipynb)

## Running the demos on a TPU VM

Create a Cloud TPU VM (see the [Cloud TPU documentation](https://cloud.google.com/tpu/docs))
and clone this repository on it. The short way, on one chip, is `bash setup.sh` and
[`WORKSHOP.md`](WORKSHOP.md). By hand, one demo at a time (on stage: a v6e-1 for demos 1
and 4, a v6e-4 for demos 2 and 3):

```bash
source tools/env.sh                                        # the TPU environment (see the file)

# Demo 1: one chip
bash demos/setup/install_torchtpu.sh && source ~/venv-torchtpu/bin/activate
cd demos/01_one_chip && python example1_eager.py
TORCH_TPU_DEFER_AND_FUSE=1 python example1_eager.py        # the same script, DeferAndFuse on
python example2_compile.py
for m in eager defer compiled; do python profiler.py $m; done   # traces/ for TensorBoard
tensorboard --logdir traces --port 6006                   # Profile tab (XProf), Trace Viewer
python example3_shapes.py static                           # five input lengths: a compile per new length
python example3_shapes.py pad                              # the same, padded up to the next 256
bash hlo.sh                                                # what the compiler built for example2

# Demo 2: SGLang on four chips (its own venv)
bash demos/setup/install_sglang.sh && source ~/venv-sglang/bin/activate
cd demos/02_sglang && bash serve.sh &                      # first start downloads the model (the largest that fits the chips)
cp "$VIRTUAL_ENV"/lib/python3.*/site-packages/torch/nn/modules/transformer.py .  # ask.py's long prompt
python ask.py                                              # once the server answers on :30000

# Demo 3: vLLM on four chips (its own venv; stop SGLang first, one engine per machine)
bash demos/setup/install_vllm.sh && source ~/venv-vllm/bin/activate
cd demos/03_vllm && bash serve.sh &
python burst.py 1 && python burst.py 64                    # once the server answers on :8000
python kv_watch.py                                         # in a second terminal: the engine's counters
python burst.py 64 3000                                    # 64 requests, ~3000 tokens of context each
bash profile.sh                                            # profile the server over a small burst

# The kernel demo, in the TorchTPU venv on one chip
cd demos/04_kernel && python rmsnorm_eager.py && python rmsnorm_pallas.py
python rmsnorm_tiles.py                                    # the same kernel, the tile size swept
```

Every number the scripts print is that run's own. `Qwen/Qwen3-32B` is about 64 GB in
bfloat16, which is why it takes four chips; on a machine with one chip `serve.sh` serves
`Qwen/Qwen3-8B` (run with vLLM in the follow-along; SGLang's file makes the same choice),
and `MODEL=...` in front of it picks another. The notebooks use `Qwen/Qwen3-0.6B`. One
engine at a time: each takes every chip.

## Sources

- TorchTPU: [github.com/google-pytorch/torch_tpu](https://github.com/google-pytorch/torch_tpu)
  (README, `docs/performance_profiling_with_xprof.md`, `docs/custom_kernels.md`).
- vLLM on TPU: [github.com/vllm-project/vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu).
- SGLang on TPU: [github.com/sgl-project/sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu).

## License

Apache 2.0, see [LICENSE](LICENSE).
