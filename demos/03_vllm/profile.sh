#!/usr/bin/env bash
# Profile the running server over one burst: start
# the profiler, send the requests, stop it. The
# trace lands in traces/plugins/profile/<time>/ next
# to serve.sh (every worker writes its own
# .xplane.pb), for TensorBoard's trace viewer.
n=${1:-4}  # a small burst keeps the trace small
curl -s -X POST localhost:8000/start_profile
python burst.py "$n"
curl -s -X POST localhost:8000/stop_profile
sleep 2
cd "${TRACES:-$PWD/traces}/plugins/profile" \
  && ls -t | head -1 | xargs ls
