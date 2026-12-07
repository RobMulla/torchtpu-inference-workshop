# How the SGLang server is started: one model split
# across every chip of this machine.
# The environment is the repository's own
# (benchmark/tpu/common_env.sh); SGLANG_PLATFORM
# picks the TPU plugin.
export SGLANG_PLATFORM=tpu
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false

# Qwen3-32B is about 64 GB: four chips. On one
# chip, a model that fits in its 32 GB of HBM.
chips=$(ls /dev/vfio | grep -c '^[0-9]')
model=Qwen/Qwen3-32B
[ "$chips" = 1 ] && model=Qwen/Qwen3-8B

exec python -m sglang.launch_server \
  --model-path "${MODEL:-$model}" \
  --device tpu \
  --tp-size "$chips" \
  --host 127.0.0.1 --port 30000 \
  --context-length 16384 --max-running-requests 8 \
  --page-size 128 --mem-fraction-static 0.85 \
  --enable-torch-compile \
  --enable-cache-report
