# AGENTS.md

Guidance for coding agents (and people) working in this repository: the materials of the
sessions *Inference with TorchTPU* (TorchTPU DevLabs, Nov 9, 2026; the TPU Builders tech
talk, Dec 4, 2026; the Cambridge workshop, Dec 8, 2026, a follow-along). Read `README.md`
first;
this file adds what is not obvious from the files themselves.

## What is here, and what it needs

- `demos/01_one_chip/`: demo 1, one MLP. `check.py` asks `torch.accelerator` whether the TPU
  is there (the intro's first hands-on). `example0_cpu.py` (CPU), `example1_eager.py` (the
  TPU, eager; run it again with `TORCH_TPU_DEFER_AND_FUSE=1` for the optimized eager mode),
  `example2_compile.py` (`torch.compile(backend="tpu")`). `profiler.py eager|defer|compiled` is
  the same model under the standard `torch.profiler` (with `ProfilerActivity.TPU`), writing
  `traces/<mode>/` for TensorBoard's trace viewer. `example3_shapes.py static|pad` calls one
  compiled model with five input lengths (the inputs are made and padded on the host, so
  the only compiled program is the model's). `hlo.sh` runs `example2_compile.py` with XLA's
  HLO dump on, the compile caches off for that run, and counts the ops and fusions of the
  largest module. One chip.
- `WORKSHOP.md`, `setup.sh`, `tools/`: the follow-along on one chip. `setup.sh` makes
  `~/venv-torchtpu` and `~/venv-vllm` from `demos/setup/install_*.sh` (pinned to the
  releases it was last run with; `LATEST=1` unpins), adds the clients and tpu-top to the
  first, downloads the model, and adds `source tools/env.sh` to `~/.bashrc`.
  `tools/env.sh` is the environment of a Compute Engine TPU VM (libtpu's metadata query
  off, the host bounds, the metrics ports, tcmalloc, `$TRACES`). `tools/session.sh` is a
  tmux session of its own (`tmux -L tpu`): the shell of `tools/shell.rc` and tpu-top.
  `tools/engine.sh start|stop|status|log|watch` runs a `serve.sh` in its engine's venv in
  the background, with its log in `logs/`. The steps of `WORKSHOP.md` are numbered as on
  the session's slides; change them together.
- `agent_suite/`: the workshop's second part, the TPU agent suite
  (github.com/google-pytorch/tpu-agent-suite) hands-on. `install.sh claude-code|antigravity`
  downloads release v0.7.0 for that coding agent, makes two venvs of its own
  (`~/venv-agent-suite` for the agent's tools, `~/venv-agent-suite-tpu` for the chip, with
  the release's pins plus `fastapi` and `uvicorn`), and runs the suite's installer into
  `~/tpu-agent-project`. `env.sh` is sourced before the coding agent starts: the TPU
  environment of `tools/env.sh`, the suite's venv, and `PYTHONPATH=.` (a workaround for the
  release's local backend). `README.md` is the attendee page: three hands-on steps, numbered
  as on the session's slides, with the prompts word for word; change them together. The
  commands are the release's, which differ from the suite's documentation on GitHub (that
  describes its development branch). Keep `install.sh` and `env.sh` at most 68 columns wide.
- `demos/02_sglang/`: demo 2. `serve.sh` starts SGLang with `--device tpu` on every chip
  of the machine (`--tp-size` from `/dev/vfio`): `Qwen/Qwen3-32B` on four chips,
  `Qwen/Qwen3-8B` on one, `MODEL=` overrides; `ask.py [port]` asks about one long prompt
  twice (the prefix cache). It takes the served model's name and context limit from the
  server, cuts the document to fit a short limit, and reads the cached-token count from
  vLLM's `/metrics` when the usage does not carry it (a server started without
  `--enable-prompt-tokens-details`). `ask.py` reads `transformer.py` from its own directory: PyTorch's
  `torch/nn/modules/transformer.py`, copied there (the README has the line).
- `demos/03_vllm/`: demo 3. `serve.sh` starts `vllm serve` the same way (the same choice
  of model by chip count; on one chip a longer `--max-model-len`, so `ask.py`'s document
  fits); `burst.py N [CTX]` sends N streamed requests at once (each padded with
  about CTX tokens of its own context when given) and `grid.py` draws them. `kv_watch.py
  [port]` prints the server's `/metrics` gauges twice a second (either engine). `serve.sh`
  arms the server's profiler; `profile.sh [N]` starts it, sends a burst and stops it; the
  traces land in `traces/` under the directory `serve.sh` was started from (or `$TRACES`).
- `demos/04_kernel/`: RMSNorm in ops and as a Pallas kernel (the Dec 4 talk's last live);
  `rmsnorm_tiles.py [sizes]` sweeps the kernel's tile, `rmsnorm_compiled.py` is the ops
  under `torch.compile`.
- `demos/05_train/`: training on one chip, for the Cambridge workshop's training part (Dec 8,
  after Chris Achard's lab 1): a small CNN on MNIST in the stock TorchTPU venv. `data.py`
  reads the four idx files with urllib and numpy (cached in `~/.cache/mnist`; synthetic
  images when there is no network). `train1_loop.py eager|compiled`, `train2_shapes.py
  ragged|drop_last`, `train3_sync.py every_step|every_n`; each run takes about 15 seconds.
- `demos/setup/install_*.sh`: one environment each, from the projects' own READMEs.
- `notebooks/`: the three demos on one chip and `Qwen/Qwen3-0.6B`, for Colab's TPU runtime.
- `slides/`: each session's deck as a PDF, one page per slide in its final state. Generated
  from the decks' source (not in this repository); replaced whole when a deck changes.

Nothing here runs without a TPU: a Cloud TPU VM (one chip for demos 1 and 4; four for
demos 2 and 3 as shown, one with the smaller model) or Colab's TPU runtime for the
notebooks. There is no mock or CPU fallback to
add; `example0_cpu.py` exists only to show the one-line difference.

## Environments

- Python 3.12, made with `uv` (`demos/setup/install_*.sh`). The engines' wheels are built
  for 3.12 and the TPU VM image's `python3` is older; on Colab the kernel is 3.13, so the
  serving notebooks make the server its own 3.12 venv next to the notebook and the kernel is
  only the client. Do not install `vllm-torchtpu` or the SGLang wheels into a 3.13
  interpreter: pip resolves to an empty placeholder and `import vllm` fails.
- `--extra-index-url https://download.pytorch.org/whl/cpu` is required (the CPU build of
  torch; TorchTPU brings the TPU support). With `uv`, also `--index-strategy
  unsafe-best-match`, or `uv` stops at the first index that has a package and resolves old
  versions.
- One venv per engine: vLLM and SGLang pin different torch versions. One engine per machine
  at a time: each holds all the chips. Stop one before starting the other.
- `vllm-torchtpu` is on PyPI; `sglang-torchtpu` is not: its install is the two wheels of a
  GitHub release (`TAG` in `install_sglang.sh`). Check the two projects' READMEs before
  changing an install line.
- `Qwen/Qwen3-32B` is about 64 GB in bfloat16: four chips, a long first download, minutes of
  compilation at start-up (`/health` answers when the server is ready). For experiments use
  the notebooks' 0.6B model on one chip.
- On TPU, SGLang's `--enable-torch-compile` is an opt-in; vLLM needs no TPU flag.
- Generated files are ignored by git (`.gitignore`): `venv-*/`, `traces/`, `*.log`,
  `__pycache__/`, the copied `transformer.py`. Keep it that way.

## Conventions

- The demo files are opened in vim on a narrow terminal pane during the session, next to a
  monitor. Keep `demos/01_one_chip/example*.py` at most 52 columns wide, `demos/04_kernel/*.py`
  at most 72, `ask.py`, `burst.py`, `kv_watch.py`, `profile.sh` and the two `serve.sh` under 64
  (`profiler.py`, `example3_shapes.py`, `hlo.sh` and `demos/05_train/*.py` are shown too: 52); `grid.py` is not shown and may use 88. Check with
  `awk '{ if (length > m) m = length } END { print m }' <file>`.
- Every number the scripts print is that run's own. Do not write timings, throughput or
  memory figures into the README, the notebooks' markdown or comments.
- Refer to machines by type (`v6e-1`, `v6e-4`), never by a host name, project or zone.
- The two engines get the same treatment: parallel demos, parallel notebooks, the same
  requests. Do not add text that ranks one against the other, and keep each engine's wording
  to what its own documentation says.
- Scope: serving on Cloud TPUs with PyTorch. Other hardware is out of scope here.
- The three parts of the session are named in `README.md`; the notebooks' first cells and
  `notebooks/README.md` repeat them. Change them together.

## Notebooks

- Hand-maintained JSON, one-space indent, cell ids `NN-ii`; committed clean (no outputs,
  `execution_count: null`). Edit as text or with `json` (`indent=1`, `ensure_ascii=False`),
  then validate:
  `uv run --with nbformat python -c "import nbformat, sys; [nbformat.validate(nbformat.read(p, 4)) for p in sys.argv[1:]]" notebooks/*.ipynb`
- Keep the metadata that selects Colab's TPU runtime (`"accelerator": "TPU"` and
  `"colab": {"gpuType": "V5E1"}`) and the Open in Colab badge at the top of the first cell;
  its URL is `https://colab.research.google.com/github/RobMulla/torchtpu-inference-workshop/blob/main/notebooks/<file>`.
- `02` and `03` end with a stop cell; run it before starting the other engine (one chip).
  `03` sets `TPU_ACCELERATOR_TYPE` from `tpu-info` when the environment lacks it.

## Checks before a commit

- `bash -n demos/*/serve.sh demos/setup/*.sh`
- the width check above on the files the session shows
- the nbformat validation above
- the README's relative links resolve and the badges' file names match `notebooks/`
