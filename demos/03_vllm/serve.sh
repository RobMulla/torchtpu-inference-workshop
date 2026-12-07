# How the vLLM server is started: one model split
# across every chip of this machine.
# No TPU flag: vLLM finds the TorchTPU plugin.
# spawn for the workers, and two TorchTPU
# workarounds from the plugin's README.
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_TPU_INTERNAL_MATERIALIZE_COLLECTIVE_TENSORS=false
export TORCHINDUCTOR_AUTOGRAD_CACHE=0

# Qwen3-32B is about 64 GB: four chips. On one
# chip, a model that fits in its 32 GB of HBM.
chips=$(ls /dev/vfio | grep -c '^[0-9]')
model=Qwen/Qwen3-32B len=4096
[ "$chips" = 1 ] && model=Qwen/Qwen3-8B len=16384
# where the profiler writes (profile.sh reads it)
traces=${TRACES:-$PWD/traces}

exec vllm serve "${MODEL:-$model}" \
  --tensor-parallel-size "$chips" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len $len --max-num-seqs 128 \
  --max-num-batched-tokens 2048 \
  --async-scheduling \
  --enable-prompt-tokens-details \
  --profiler-config.profiler torch \
  --profiler-config.torch_profiler_dir "$traces" \
  --profiler-config.ignore_frontend true
# The last three arm the profiler (profile.sh starts
# and stops it); until then they cost nothing.
