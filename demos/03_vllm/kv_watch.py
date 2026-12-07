# The engine's own counters while requests run: the KV
# cache in use, requests running and waiting, tokens per
# second. Reads the server's /metrics page twice a second.
# Run it in a second pane next to burst.py (or ask.py).
#   python kv_watch.py         # vLLM on :8000
#   python kv_watch.py 30000   # SGLang on :30000
import sys
import time
import urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
url = f"http://localhost:{port}/metrics"

# the same gauges, under each engine's names
names = {
    "cache": ("vllm:kv_cache_usage_perc",
              "sglang:token_usage"),
    "running": ("vllm:num_requests_running",
                "sglang:num_running_reqs"),
    "waiting": ("vllm:num_requests_waiting",
                "sglang:num_queue_reqs"),
    "tokens": ("vllm:generation_tokens_total",
               "sglang:generation_tokens_total"),
    # evictions: a running request gave its blocks
    # back and will be recomputed when there is room
    "preempt": ("vllm:num_preemptions_total",
                "sglang:num_preemptions_total"),
}


def read():
    got = {}
    with urllib.request.urlopen(url, timeout=2) as r:
        for line in r.read().decode().splitlines():
            if line.startswith("#"):
                continue
            name, _, value = line.rpartition(" ")
            name = name.split("{")[0]
            for key, options in names.items():
                if name in options:
                    got[key] = got.get(key, 0) + float(value)
    return got


last_tokens, last_t = None, None
evict0 = None  # the counter is since server start
while True:
    try:
        m = read()
    except Exception:
        print("waiting for the server...")
        time.sleep(1)
        continue
    now = time.time()
    tokens = m.get("tokens", 0)
    rate = 0.0
    if last_tokens is not None:
        rate = (tokens - last_tokens) / (now - last_t)
    last_tokens, last_t = tokens, now
    evict = int(m.get("preempt", 0))
    if evict0 is None:
        evict0 = evict  # count from when the watch began
    cache = m.get("cache", 0) * 100
    n = int(cache / 10)  # one line, 66 columns
    bar = "#" * n + "." * (10 - n)
    print(f"KV cache [{bar}] {cache:5.1f}%"
          f" run {int(m.get('running', 0)):3d}"
          f" wait {int(m.get('waiting', 0)):3d}"
          f" evict {evict - evict0:2d}"
          f" {rate:5.0f} tok/s", flush=True)
    time.sleep(0.5)
