#!/usr/bin/env bash
# The compiled example again, with XLA's HLO dump
# on: one environment variable, and the compiler
# writes out what it built. (The compile caches are
# off for this run, or a cached program would skip
# the compiler and nothing would be written.)
dump=/tmp/hlo
rm -rf "$dump"

flags="--xla_dump_hlo_as_text"
XLA_FLAGS="$flags --xla_dump_to=$dump" \
TORCH_TPU_TIER2_COMPILATION_CACHE=disabled \
TORCHINDUCTOR_CACHE_DIR=$(mktemp -d) \
  python example2_compile.py

# what the compiler wrote: one program per module;
# the largest is the model step
n=$(ls "$dump" | grep -c after_optimizations.txt)
big=$(ls -S "$dump"/*after_optimizations.txt \
      | head -1)
echo
echo "programs compiled: $n"
echo "the model step, one program:"
echo "  ops in it: $(grep -c ' = ' "$big")"
k=$(grep -c 'fusion(' "$big")
echo "  fused into $k kernels"
echo "open it:   vim $big   (/ENTRY)"
