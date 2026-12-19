#!/usr/bin/env bash
# End-to-end offline demo: evaluate the toy BM25 RAG at two chunk sizes and compare them.
set -euo pipefail
cd "$(dirname "$0")"
DS=data/mini_dataset.jsonl
for size in small large; do
  rag-eval run --dataset "$DS" --callable "toy_rag:${size}_chunks" --python-path examples/toy_rag \
    --name "${size}_chunks" --out "out/${size}_chunks.json" --report-dir out/reports
done
rag-eval compare out/small_chunks.json out/large_chunks.json --report-dir out/reports
rag-eval calibrate --report-dir out/reports
