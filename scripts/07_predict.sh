#!/usr/bin/env bash
# SOUR-base and SOUR-full (one correction round) on the MSG and NPLIB1 test sets, then Acc@k / Tani@k.
# Test queries are split into one shard per local GPU.
set -euo pipefail
source "$(dirname "$0")/common.sh"
for DS in msg canopus; do
  if [[ $DS == msg ]]; then NAME=msg_all; else NAME=canopus_all; fi
  for MODE in base full; do
    OUT=results/sour/$DS/$MODE
    rm -rf $OUT
    each_gpu sour-predict --config configs/sour/$DS/predict.yaml --mode $MODE --output $OUT/predictions.jsonl
    sour-evaluate --predictions $OUT/predictions*.jsonl --test-cache data/compact/$DS/test \
      --labels data/$NAME/labels.tsv --output $OUT/metrics.json
  done
done
