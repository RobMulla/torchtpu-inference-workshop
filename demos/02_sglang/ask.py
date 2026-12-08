import sys
import time
from urllib.request import urlopen
from openai import OpenAI

# the server's port: SGLang's 30000, or vLLM's
# (`python ask.py 8000`); the model it serves
port = (sys.argv + ["30000"])[1]
llm = OpenAI(base_url=f"http://localhost:{port}/v1",
             api_key="none")
card = llm.models.list().data[0]
model = card.id

# PyTorch's nn.Transformer source, after the time,
# so the server has never seen this prompt before
# (cut short if the server's context is short)
room = getattr(card, "max_model_len", None) or 16384
doc = f"{time.time()}\n"
doc += open("transformer.py").read()[:(room - 400) * 7 // 2]


def cache_hits():  # vLLM's own count of cached tokens
    try:
        page = urlopen(f"http://localhost:{port}/metrics")
    except OSError:
        return 0
    for line in page.read().decode().splitlines():
        if line.startswith("vllm:prefix_cache_hits_total"):
            return int(float(line.split()[-1]))
    return 0


for q in ["What does norm_first do?",
          "What is the default activation?"]:
    print("\n>", q)
    before = cache_hits()
    t0, first = time.monotonic(), None
    stream = llm.chat.completions.create(
        model=model, max_tokens=64,
        messages=[{"role": "user", "content":
                   f"{doc}\n\nIn one sentence: {q}"}],
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"chat_template_kwargs":
                    {"enable_thinking": False}})
    for chunk in stream:
        for c in chunk.choices:
            if first is None and c.delta.content:
                first = (time.monotonic() - t0) * 1000
            print(c.delta.content or "", end="")
    u = chunk.usage  # the last chunk has the usage
    d = u.prompt_tokens_details  # if the server reports it
    cached = ((d and d.cached_tokens)
              or cache_hits() - before)
    print(f"\nfirst token: {first:.0f} ms, cached"
          f" {cached:,} of {u.prompt_tokens:,} tokens")
