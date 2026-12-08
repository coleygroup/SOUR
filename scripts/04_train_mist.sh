#!/usr/bin/env bash
# MIST^SOUR: Phase 1 (synthetic augmentation) -> Phase 2 pseudo-labels -> Phase 2,
# then validation threshold calibration and test evaluation.
# `bash scripts/04_train_mist.sh phase2` starts from checkpoints/mist_{msg,canopus}_sour_phase1.ckpt.
set -euo pipefail
source "$(dirname "$0")/common.sh"
START=${1:-phase1}

for DS in msg canopus; do
  if [[ $DS == msg ]]; then NAME=msg_all; TOLERANCE=0.01; else NAME=canopus_all; TOLERANCE=0.1; fi
  RUNS=runs/mist/$DS
  PHASE1=checkpoints/mist_${DS}_sour_phase1.ckpt

  # Phase 1: initialize from MIST No-aug.; keep the validation-selected EMA (best.pt).
  if [[ $START == phase1 ]]; then
    launch -m mist.train_scaled --config configs/mist/$DS/phase1.yaml
    cp $RUNS/phase1/best.pt $PHASE1
  fi

  # Phase 2 labels: Phase 1 EMA probabilities on the test spectra, F list, RRF, medoid.
  mist-predict-fingerprints --checkpoint $PHASE1 --cache data/compact/$DS/test \
    --allow-test-input --output $RUNS/phase1/test_probabilities
  sour-pseudolabel --retrieval data/sour/$DS/retrieval --probabilities $RUNS/phase1/test_probabilities \
    --test-cache data/compact/$DS/test --dataset-name $NAME --tolerance $TOLERANCE \
    --output data/sour/$DS/pseudolabels

  # Phase 2: fresh optimizer and EMA from the Phase 1 EMA; the final EMA is the model.
  launch -m mist.train_scaled --config configs/mist/$DS/phase2.yaml
  CKPT=checkpoints/mist_${DS}_sour.ckpt
  cp "$(ls $RUNS/phase2/eval_step_*.pt | tail -n 1)" $CKPT

  # Standalone encoder: calibrate the threshold on validation, then evaluate on test.
  mist-evaluate --checkpoint $CKPT --cache data/compact/$DS/val --output $RUNS/phase2/eval_val
  mist-evaluate --checkpoint $CKPT --cache data/compact/$DS/test --allow-test \
    --threshold-file $RUNS/phase2/eval_val/threshold.json --output $RUNS/phase2/eval_test
done
