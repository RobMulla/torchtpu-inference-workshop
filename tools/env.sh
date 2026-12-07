# The environment the demos need on a Cloud TPU VM. Source it; do not run it.
#   source tools/env.sh
# setup.sh adds that line to ~/.bashrc, so every new shell has it.

export PATH="$HOME/.local/bin:$PATH"   # uv

# A Compute Engine TPU VM (machine types ct6e-standard-*) does not serve the Cloud TPU
# API's `tpu-env` instance metadata. libtpu asks for it anyway, many times per key, and
# a script then sits silent for minutes before its first op. Tell libtpu not to ask, and
# give it what it would have read: one host, and the chips under /dev/vfio. On a VM made
# through the Cloud TPU API the metadata is there and this does nothing.
tpu_vm_env() {
  curl -sf -m 2 -H "Metadata-Flavor: Google" \
    http://metadata.google.internal/computeMetadata/v1/instance/attributes/tpu-env \
    >/dev/null 2>&1 && return 0
  export TPU_SKIP_MDS_QUERY=1 TPU_HOST_BOUNDS=1,1,1 TPU_WORKER_ID=0
  export TPU_WORKER_HOSTNAMES=localhost
  case $(ls /dev/vfio 2>/dev/null | grep -c '^[0-9][0-9]*$') in
    1) export TPU_ACCELERATOR_TYPE=v6e-1 TPU_CHIPS_PER_HOST_BOUNDS=1,1,1 ;;
    4) export TPU_ACCELERATOR_TYPE=v6e-4 TPU_CHIPS_PER_HOST_BOUNDS=2,2,1 ;;
    8) export TPU_ACCELERATOR_TYPE=v6e-8 TPU_CHIPS_PER_HOST_BOUNDS=2,4,1 ;;
  esac
}
tpu_vm_env

# libtpu's metrics server is what tpu-info and tpu-top read (HBM in use, duty cycle, the
# process on each chip). It starts only when given ports: one per process on a chip.
export TPU_RUNTIME_METRICS_PORTS=${TPU_RUNTIME_METRICS_PORTS:-8431,8432,8433,8434}

# One place for profiler traces, whichever directory a script or server starts in:
# traces/ at the top of the clone (TensorBoard reads it; see tools/tensorboard.sh).
export TRACES=${TRACES:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/traces}

# torch_tpu asks for tcmalloc to be preloaded (it warns at import otherwise); setup.sh
# installs the library when it can.
_tc=/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4
[ -e "$_tc" ] && export LD_PRELOAD=$_tc
unset _tc
