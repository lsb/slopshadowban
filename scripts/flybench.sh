#!/bin/sh
# Run inside the bench image (Dockerfile `--build-target bench`) on a fly.io machine: CPU,
# kernel tests, then decode speed with the AVX2 kernels and without them (KLM_NO_AVX2).
# THREADS: thread counts to try (default "1 2 4"); TOKENS: tokens per run (default 300).
set -e
cd /src
echo "cpu: $(nproc) x $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
echo "flags: $(grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx2|fma|f16c|avx512f|avx512_vnni|avx_vnni)$' | tr '\n' ' ')"
cargo test --release --lib linear 2>&1 | grep -E 'test result|FAILED|panicked'
F=models/KLM-1.6-Chat/model.i8b128.safetensors
for t in ${THREADS:-1 2 4}; do
  target/release/generate --format $F --threads $t --seed 1 --max-tokens ${TOKENS:-300} --quiet 2>&1 | grep threads
done
t=$(echo ${THREADS:-1 2 4} | awk '{print $NF}')
echo "without AVX2 kernels:"
KLM_NO_AVX2=1 target/release/generate --format $F --threads $t --seed 1 --max-tokens ${TOKENS:-300} --quiet 2>&1 | grep threads
