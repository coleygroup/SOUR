#!/usr/bin/env bash
# Phase 1 synthetic spectra for MSG and NPLIB1 (CANOPUS).
#   query:     Eq. 2 retrieval of test-query candidates, simulated at 10-50 eV
#   neighbors: Eq. 1 Tanimoto neighbors of training structures, simulated at 10-50 eV
# Retrieval and GLACIER prediction run one shard per local GPU.
set -euo pipefail
source "$(dirname "$0")/common.sh"

for DS in msg canopus; do
  if [[ $DS == msg ]]; then
    NAME=msg_all; TOLERANCE=0.01; K_QUERY=64; K_NEIGHBOR=70; MAX_NEIGHBOR_ROWS=--max-rows=2461365
  else
    NAME=canopus_all; TOLERANCE=0.1; K_QUERY=2048; K_NEIGHBOR=291; MAX_NEIGHBOR_ROWS=
  fi
  OUT=data/sour/$DS
  GLACIER=checkpoints/glacier_$DS.ckpt

  # Eq. 2: spectral retrieval of library candidates for every test query.
  rm -rf $OUT/retrieval
  each_gpu sour-retrieve-queries --dataset-root data/$NAME --test-cache data/compact/$DS/test \
    --glacier $GLACIER --tolerance $TOLERANCE --top-k $K_QUERY --output $OUT/retrieval

  # Eq. 1: top-K Tanimoto neighbors of every training structure.
  sour-retrieve-neighbors --train-cache data/compact/$DS/train --k $K_NEIGHBOR \
    --output $OUT/neighbors.npz

  # Simulation plans (deduplicated molecule-adduct-instrument-energy tuples).
  sour-simulate plan-queries --retrieval $OUT/retrieval --dataset-name $NAME \
    --top-k $K_QUERY --output $OUT/simulation/query
  sour-simulate plan-neighbors --neighbors $OUT/neighbors.npz --dataset-name $NAME \
    --top-k $K_NEIGHBOR $MAX_NEIGHBOR_ROWS --output $OUT/simulation/neighbors

  for SET in query neighbors; do
    each_gpu sour-simulate predict --simulation $OUT/simulation/$SET --glacier $GLACIER
  done

  sour-simulate convert --simulation $OUT/simulation/query --output $OUT/query \
    --conditioning test_queries --workers $WORKERS
  sour-simulate convert --simulation $OUT/simulation/neighbors --output $OUT/neighbors \
    --conditioning none --workers $WORKERS
done
