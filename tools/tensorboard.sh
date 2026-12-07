#!/usr/bin/env bash
# TensorBoard with the XProf plugin on the traces the profiler scripts wrote ($TRACES:
# traces/ at the top of the clone), on the VM's localhost:6006.
#   bash tools/tensorboard.sh         start it in the background (log: logs/tensorboard.log)
#   bash tools/tensorboard.sh stop
# Reach it from your laptop through ssh, then open http://localhost:6006/#profile and
# pick a run and "trace_viewer":
#   ssh -L 6006:localhost:6006 <your VM>
#   gcloud compute ssh <your VM> -- -L 6006:localhost:6006
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/tools/env.sh"
mkdir -p "$repo/logs" "$TRACES"
if [ "${1:-}" = stop ]; then pkill -x tensorboard && echo stopped; exit 0; fi
pgrep -x tensorboard >/dev/null && { echo "already running on localhost:6006"; exit 0; }
nohup "$HOME/venv-torchtpu/bin/tensorboard" --logdir "$TRACES" --host 127.0.0.1 --port 6006 \
  > "$repo/logs/tensorboard.log" 2>&1 < /dev/null &
echo "tensorboard on the VM's localhost:6006 (logdir $TRACES)"
