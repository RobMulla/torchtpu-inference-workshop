#!/usr/bin/env bash
# Start and stop a serving engine in the background, with its log in logs/.
#   engine.sh start vllm      runs demos/03_vllm/serve.sh in ~/venv-vllm, waits until
#                             the server answers (the first start compiles: minutes)
#   engine.sh start sglang    the same for demos/02_sglang/serve.sh in ~/venv-sglang
#   engine.sh status          what holds the chips, and whether a server answers
#   engine.sh log             follow the server's log (Ctrl-c leaves the server running)
#   engine.sh watch           the engine's counters (demos/03_vllm/kv_watch.py) in a
#                             small pane under the shell; engine.sh unwatch closes it
#   engine.sh stop            stop the engine and wait until the chips are free
# One engine at a time: a TPU chip runs one process, and an engine takes every chip.
set -uo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
source "$repo/tools/env.sh"
mkdir -p "$repo/logs"
procs='[v]llm serve|[V]LLM::|[s]glang.launch_server|[s]glang::'

port_of() { case $1 in vllm) echo 8000 ;; sglang) echo 30000 ;; esac; }
dir_of() { case $1 in vllm) echo 03_vllm ;; sglang) echo 02_sglang ;; esac; }
running() { for e in vllm sglang; do [ -e "$repo/logs/$e.pid" ] && echo "$e"; done; }

stop() {
  local f
  for f in "$repo"/logs/*.pid; do
    [ -e "$f" ] && kill -INT -- "-$(cat "$f")" 2>/dev/null
    rm -f "$f"
  done
  pkill -INT -f "$procs" 2>/dev/null
  for _ in $(seq 1 30); do pgrep -f "$procs" >/dev/null || break; sleep 2; done
  pkill -KILL -f "$procs" 2>/dev/null
  sleep 1
  echo "no engine running; the chips are free"
}

case "${1:-}" in
  start)
    engine=${2:?engine.sh start vllm|sglang}
    port=$(port_of "$engine"); [ -n "$port" ] || { echo "unknown engine: $engine"; exit 2; }
    venv="$HOME/venv-$engine"
    [ -x "$venv/bin/python" ] || { echo "no $venv: run demos/setup/install_$engine.sh"; exit 1; }
    if pgrep -f "$procs" >/dev/null; then
      echo "an engine is already running (engine.sh status); stop it first: engine.sh stop"
      exit 1
    fi
    log="$repo/logs/$engine.log"
    (
      cd "$repo/demos/$(dir_of "$engine")" || exit 1
      source "$venv/bin/activate"
      export PYTHONUNBUFFERED=1
      # setsid: the server and its workers share one process group, which stop signals
      exec setsid bash serve.sh
    ) > "$log" 2>&1 < /dev/null &
    echo $! > "$repo/logs/$engine.pid"
    echo "$engine starting (log: logs/$engine.log); waiting for it to answer on :$port"
    t0=$(date +%s)
    until curl -sf -m 2 "localhost:$port/health" >/dev/null 2>&1; do
      if ! kill -0 "$(cat "$repo/logs/$engine.pid")" 2>/dev/null; then
        echo "the server stopped; the end of its log:"; tail -n 15 "$log"; rm -f "$repo/logs/$engine.pid"; exit 1
      fi
      sleep 10
      printf '  %4ds  %s\n' $(( $(date +%s) - t0 )) "$(tail -n 1 "$log" | cut -c1-90)"
    done
    echo "$engine is ready after $(( $(date +%s) - t0 )) s: $(curl -s "localhost:$port/v1/models" \
      | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)"
    ;;
  stop) stop ;;
  status)
    "$HOME/venv-torchtpu/bin/tpu-info" 2>/dev/null | sed -n '/^| Chip/,/^ *$/p'
    for e in vllm sglang; do
      port=$(port_of $e)
      curl -sf -m 2 "localhost:$port/v1/models" 2>/dev/null \
        | python3 -c "import json,sys; print('$e on :$port serves', json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null
    done
    pgrep -f "$procs" >/dev/null || echo "no engine running"
    ;;
  log)
    e=$(running | head -1); [ -n "$e" ] || { echo "no engine started from here"; exit 1; }
    exec tail -n 30 -f "$repo/logs/$e.log"
    ;;
  watch)
    port=8000; pgrep -f '[s]glang.launch_server' >/dev/null && port=30000
    cmd="python3 $repo/demos/03_vllm/kv_watch.py $port"
    if [ -n "${TMUX:-}" ]; then
      tmux split-window -v -l 9 "$cmd; read -r" && tmux last-pane
    else
      echo "not in the tmux session (tools/session.sh): running here, Ctrl-c to stop"; exec $cmd
    fi
    ;;
  unwatch)
    [ -n "${TMUX:-}" ] && tmux list-panes -F '#{pane_index} #{pane_start_command}' \
      | grep kv_watch | cut -d' ' -f1 | sort -rn | while read -r i; do tmux kill-pane -t "$i"; done
    ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
