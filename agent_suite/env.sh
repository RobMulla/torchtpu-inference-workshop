# The environment the coding agent must start in. Source it, from
# anywhere, then start the agent in ~/tpu-agent-project:
#   source ~/torchtpu-inference-workshop/agent_suite/env.sh
#   cd ~/tpu-agent-project && agy        # or: claude
# Three things, each needed by what the agent runs:
#   1. the TPU environment of tools/env.sh (without it a process
#      that uses the chip sits silent for minutes on these VMs)
#   2. the suite's own Python (its hooks call python3)
#   3. PYTHONPATH=. : a workaround for release v0.7.0's local
#      backend, which runs the server it writes from another
#      directory than the one its helper file is in
_as=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$_as/../tools/env.sh"
if [ -f "$HOME/venv-agent-suite/bin/activate" ]; then
  source "$HOME/venv-agent-suite/bin/activate"
  export PYTHONPATH=.
  echo "ready: ${TPU_ACCELERATOR_TYPE:-TPU}, $(python3 -V)"
else
  echo "no ~/venv-agent-suite yet: bash $_as/install.sh <agent>"
fi
unset _as
