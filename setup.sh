#!/usr/bin/env bash
# Everything the follow-along needs, on a Cloud TPU VM (written for a v6e-1, one chip;
# on four chips the engines serve the larger model). Run it once, from the clone:
#   bash setup.sh              a few minutes, most of it downloads; safe to run again
#   bash setup.sh --no-model   skip the model download (the server then fetches it)
#   bash setup.sh --sglang     also install SGLang (its own venv; vLLM is the default)
# What it does: two system packages when it can (tmux, tcmalloc); the TorchTPU venv
# (~/venv-torchtpu: demos 1 and 4, the clients, tpu-top, TensorBoard with XProf); the
# vLLM venv (~/venv-vllm); the TPU environment in every new shell (one line in
# ~/.bashrc that sources tools/env.sh); the model's weights; one step on the chip.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
model=1 sglang=0
for a in "$@"; do
  case $a in --no-model) model=0 ;; --sglang) sglang=1 ;; *) sed -n '2,11p' "$0"; exit 2 ;; esac
done
step() { printf '\n== %s\n' "$*"; }
t0=$(date +%s)
if [ -z "${FORCE:-}" ] && ! ls /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo "No TPU chip on this machine (nothing under /dev/vfio)."
  echo "This script runs on the TPU VM, not on your laptop: log in to the VM (ssh),"
  echo "clone the repository there, and run it there."
  echo "(If this is a TPU VM and the check is wrong: FORCE=1 bash setup.sh)"
  exit 1
fi
# The releases this follow-along was last run with (Dec 7, 2026), so a session does not
# meet a release made the night before. For the latest instead: LATEST=1 bash setup.sh
if [ -z "${LATEST:-}" ]; then
  export TORCH_TPU_VERSION=${TORCH_TPU_VERSION:-0.3.0}
  export VLLM_TORCHTPU_VERSION=${VLLM_TORCHTPU_VERSION:-0.34.0}
fi

step "system packages (tmux, tcmalloc)"
if sudo -n true 2>/dev/null; then
  sudo apt-get install -y -qq tmux libtcmalloc-minimal4 >/dev/null 2>&1 \
    || echo "apt-get failed; continuing without (see tools/env.sh)"
else
  echo "no passwordless sudo; skipping"
fi

step "TorchTPU (~/venv-torchtpu)"
bash "$here/demos/setup/install_torchtpu.sh"
export PATH="$HOME/.local/bin:$PATH"
py="$HOME/venv-torchtpu/bin/python"
# The clients of demos 2 and 3, and tpu-top for the monitor pane: a community project,
# github.com/hosseinsarshar/tpu-top, at its ui-facelift branch (the layout shown in the
# sessions; not in a release yet), or the PyPI release if GitHub cannot be reached.
# --no-deps: its jax[tpu] dependency would bring a second libtpu next to TorchTPU's.
uv pip install -q --python "$py" openai rich "textual==8.2.8" psutil
top=c6ad72d5930bc013d4c217919f62c0c318984b55
uv pip install -q --python "$py" --no-deps \
  "tpu-top @ git+https://github.com/hosseinsarshar/tpu-top.git@$top" \
  || uv pip install -q --python "$py" --no-deps "tpu-top==0.1.9"

step "vLLM (~/venv-vllm)"
bash "$here/demos/setup/install_vllm.sh"
if [ "$sglang" = 1 ]; then
  step "SGLang (~/venv-sglang)"
  bash "$here/demos/setup/install_sglang.sh"
fi

step "the TPU environment in every new shell"
line="source $here/tools/env.sh  # TPU workshop"
grep -qsF "$line" "$HOME/.bashrc" || echo "$line" >> "$HOME/.bashrc"
source "$here/tools/env.sh"
echo "TPU_ACCELERATOR_TYPE=${TPU_ACCELERATOR_TYPE:-(from the VM metadata)}"

# ask.py's long prompt: PyTorch's nn.Transformer source
cp "$HOME"/venv-torchtpu/lib/python3.*/site-packages/torch/nn/modules/transformer.py \
  "$here/demos/02_sglang/"

if [ "$model" = 1 ]; then
  # the same choice as the two serve.sh files: Qwen3-32B takes four chips
  chips=$(ls /dev/vfio 2>/dev/null | grep -c '^[0-9][0-9]*$')
  if [ "$chips" -ge 4 ]; then name=Qwen/Qwen3-32B; else name=Qwen/Qwen3-8B; fi
  name=${MODEL:-$name}
  step "the model's weights: $name"
  "$HOME/venv-vllm/bin/python" - "$name" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "*.txt"])
PY
fi

step "one step on the chip"
if "$py" - > /tmp/tpu_check.log 2>&1 <<'PY'
import torch
x = torch.randn(1024, 1024, device="tpu")
y = (x @ x).sum().item()
print("torch", torch.__version__, "on", x.device, "ok")
PY
then
  tail -n 1 /tmp/tpu_check.log
else
  tail -n 5 /tmp/tpu_check.log
  echo "the step did not run: if another process holds the chip, see tools/engine.sh status"
fi

step "ready in $(( $(date +%s) - t0 )) s"
echo "next: bash tools/session.sh   (the shell and the chip monitor, side by side)"
