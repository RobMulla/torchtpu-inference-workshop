#!/usr/bin/env bash
# The TPU agent suite (release v0.7.0) for one coding agent, on the
# TPU VM itself. Run the repository's setup.sh first (it brings uv),
# and install the coding agent first (README.md, step 1).
#   bash agent_suite/install.sh claude-code
#   bash agent_suite/install.sh antigravity
# What it makes, all under your home directory:
#   ~/tpu-agent-suite-<agent>-v0.7.0/  the release, unpacked
#   ~/venv-agent-suite/      Python 3.12 for the agent's own tools
#   ~/venv-agent-suite-tpu/  Python 3.12 for what runs on the chip
#   ~/tpu-agent-project/     the directory the coding agent opens
#   ~/.tpu-agent-suite/      the suite's scripts, pages and runs
# Safe to run again. README.md, "Clean up", removes all of it.
set -euo pipefail
agent=${1:-}
case $agent in
  claude-code) cli=claude ;;
  antigravity) cli=agy ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
ver=0.7.0
repo=https://github.com/google-pytorch/tpu-agent-suite
tar=releases_v${ver}_tpu-agent-suite-$agent-v$ver.tar
dist=$HOME/tpu-agent-suite-$agent-v$ver
proj=$HOME/tpu-agent-project
host=$HOME/venv-agent-suite
tpu=$HOME/venv-agent-suite-tpu
export PATH="$HOME/.local/bin:$PATH"
step() { printf '\n== %s\n' "$*"; }
if ! ls /dev/vfio/[0-9]* >/dev/null 2>&1; then
  echo "No TPU chip on this machine (nothing under /dev/vfio)."
  echo "This runs on the TPU VM, not on your laptop: log in to"
  echo "the VM (ssh) and run it in the clone you made there."
  exit 1
fi

step "the coding agent ($cli)"
if command -v "$cli" >/dev/null; then
  "$cli" --version
elif [ "$agent" = claude-code ]; then
  # the suite's installer asks Claude Code for its version
  echo "claude is not on PATH: install it first (README.md, step 1)"
  exit 1
else
  echo "agy is not on PATH: fine if you use the Antigravity IDE"
fi

step "the release (v$ver)"
cd "$HOME"
# the file is gzip-compressed, whatever its name says
curl -fsSLO "$repo/releases/download/v$ver/$tar"
tar -xzf "$tar"
rm "$tar"

step "Python for the agent's own tools ($host)"
uv venv -q --allow-existing --python 3.12 "$host"
uv pip install -q --python "$host/bin/python" \
  -r "$dist/requirements-client.txt"

step "Python for what runs on the chip ($tpu)"
# its own venv: the suite pins the versions it was tested with.
# fastapi and uvicorn: the server the suite writes imports them,
# and its requirements file does not list them
uv venv -q --allow-existing --python 3.12 "$tpu"
uv pip install -q --python "$tpu/bin/python" \
  --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  torch_tpu -r "$dist/requirements-tpu.txt" fastapi uvicorn

step "the project ($proj)"
# a git repository: the coding agent looks for the installed
# agents from the repository root down
mkdir -p "$proj"
[ -d "$proj/.git" ] || git init -q "$proj"
source "$host/bin/activate"
python3 "$dist/framework/installer.py" install \
  --destination "$proj" --non-interactive

# for the session: ask the agent to say what it does as it goes,
# in the file it reads at start-up (once; narrate.md has the text)
here=$(cd "$(dirname "$0")" && pwd)
notes=$proj/AGENTS.md
[ "$agent" = claude-code ] && notes=$proj/CLAUDE.md
grep -qs "workshop: narrate" "$notes" \
  || { echo; cat "$here/narrate.md"; } >> "$notes"

step "next"
echo "  source $here/env.sh"
echo "  cd $proj"
echo "  $cli"
