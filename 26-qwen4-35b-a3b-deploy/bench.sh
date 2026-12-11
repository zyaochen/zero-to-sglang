#!/usr/bin/env bash
# SGL-26：对齐 SGLang Cookbook §2.7 的 8K 进 1K 出压测脚本。
# 用法：PORT=30000 OUT=results ./bench.sh
set -euo pipefail
PORT=${PORT:-30000}
OUT=${OUT:-results}
IN=${IN:-8192}
OUTLEN=${OUTLEN:-1024}
mkdir -p "$OUT"

# 预热一轮，触发 CUDA Graph 与 FlashInfer/Marlin 内核 JIT
python -m sglang.benchmark.serving --backend sglang --port "$PORT" \
  --dataset-name random-ids --tokenize-prompt \
  --random-input-len "$IN" --random-output-len 32 --random-range-ratio 1 \
  --num-prompts 1 --max-concurrency 1 --seed 42

for c in ${CONC:-"1 4 8 16 32"}; do
  num=$(( c == 1 ? 10 : c * 4 ))
  python -m sglang.benchmark.serving --backend sglang --port "$PORT" \
    --dataset-name random-ids --tokenize-prompt \
    --random-input-len "$IN" --random-output-len "$OUTLEN" --random-range-ratio 1 \
    --num-prompts "$num" --max-concurrency "$c" --seed 42 \
    --output-file "$OUT/qwen4_c${c}.jsonl"
done
