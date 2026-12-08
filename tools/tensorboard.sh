#!/usr/bin/env bash
# The profiles, in a browser: TensorBoard with the XProf plugin on the traces the
# profiler scripts wrote ($TRACES: traces/ at the top of the clone).
#   tensorboard.sh          start it on the VM (if it is not running) and print a link
#                           to the trace viewer of every profile it finds
#   tensorboard.sh stop
# It listens on the VM's localhost:6006 only. Reach it from your laptop by forwarding
# the port in a second terminal on the laptop, and leaving that open:
#   ssh -L 6006:localhost:6006 <your VM>
#   gcloud compute ssh <your VM> -- -L 6006:localhost:6006
# then open one of the printed links in the laptop's browser. In the viewer: click the
# timeline once, then w and s zoom, a and d move.
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/tools/env.sh"
mkdir -p "$repo/logs" "$TRACES"
if [ "${1:-}" = stop ]; then pkill -x tensorboard && echo stopped; exit 0; fi
if ! pgrep -x tensorboard >/dev/null; then
  nohup "$HOME/venv-torchtpu/bin/tensorboard" --logdir "$TRACES" --host 127.0.0.1 \
    --port 6006 > "$repo/logs/tensorboard.log" 2>&1 < /dev/null &
  echo "TensorBoard started on the VM's localhost:6006 (traces: $TRACES)"
fi

# One link per profile, straight to its trace viewer.
"$HOME/venv-torchtpu/bin/python" - <<'PY'
import gzip, json, time, urllib.parse, urllib.request

base = "http://127.0.0.1:6006/data/plugin/profile/"
q = urllib.parse.urlencode

def api(path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        d = r.read()
    return json.loads(gzip.decompress(d) if d[:2] == b"\x1f\x8b" else d)

runs = []
for _ in range(20):  # TensorBoard needs a few seconds to find the traces
    try:
        runs = api("runs")
        if runs:
            break
    except Exception:
        pass
    time.sleep(2)

if not runs:
    print("no profiles yet: run `python profiler.py eager` in demos/01_one_chip,")
    print("then this again. All of TensorBoard: http://localhost:6006/#profile")
for run in sorted(runs):
    try:
        hosts = api("hosts?" + q({"run": run, "tag": "trace_viewer@"}))
    except Exception:
        hosts = []
    host = hosts[0]["hostname"] if hosts else ""
    data = "/data/plugin/profile/data?" + q(
        {"run": run, "tag": "trace_viewer@", "host": host})
    print(f"\n{run}\n  http://localhost:6006/data/plugin/profile/"
          "trace_viewer_index.html?"
          + q({"is_streaming": "true", "is_oss": "true", "trace_data_url": data}))
if runs:
    print("\nOn your laptop, with the port forwarded (the top of this file says how).")
PY
