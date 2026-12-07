#!/usr/bin/env bash
# The follow-along session: a shell on the left, tpu-top on the right (the chip: which
# process holds it, HBM in use, how busy it is), as on the presenter's screen.
#   bash tools/session.sh          start it, or come back to it after a dropped connection
#   bash tools/session.sh stop     end it
# Make the terminal at least 140 columns wide first. It is a tmux session of its own
# (`tmux -L tpu`); Ctrl-b d leaves it running, Ctrl-b o moves between panes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
T=(tmux -L tpu -f "$here/tmux.conf")
left=68   # the demo files are written to fit this width

if [ "${1:-}" = stop ]; then
  for p in $("${T[@]}" list-panes -s -t tpu -F '#{pane_pid}' 2>/dev/null); do
    kill -TERM -- "-$p" 2>/dev/null || true
  done
  "${T[@]}" kill-server 2>/dev/null || true
  exit 0
fi

if ! "${T[@]}" has-session -t tpu 2>/dev/null; then
  cols=$(tput cols 2>/dev/null || echo 140); rows=$(tput lines 2>/dev/null || echo 36)
  right=$(( cols - left - 1 ))
  "${T[@]}" new-session -d -s tpu -x "$cols" -y "$rows" "bash --rcfile $here/shell.rc"
  if [ "$right" -ge 60 ]; then mon=tpu-top; else mon="tpu-info --streaming --rate 1"; fi
  [ "$right" -ge 30 ] && "${T[@]}" split-window -h -t tpu -l "$right" \
    "source $here/env.sh; source ~/venv-torchtpu/bin/activate; while true; do $mon; sleep 1; done"
  "${T[@]}" select-pane -t tpu:0.0
fi
"${T[@]}" set-hook -g client-attached "resize-pane -t tpu:0.0 -x $left"
"${T[@]}" set-hook -g client-resized "resize-pane -t tpu:0.0 -x $left"
"${T[@]}" resize-pane -t tpu:0.0 -x "$left" 2>/dev/null || true
exec "${T[@]}" attach -t tpu
