#!/usr/bin/env bash
# Processed MSG and NPLIB1 (CANOPUS) data, compact caches, MIST No-aug. and GLACIER checkpoints
# (coleygroup/MIST release), and the SOUR synthetic data and checkpoints.
#   data/{msg_all,canopus_all}            processed spectra, labels, splits
#   data/compact/{msg,canopus}/            real train/val/test caches
#   data/sour/{msg,canopus}/{query,neighbors}  Phase 1 synthetic spectra
#   checkpoints/                           MIST, MIST^SOUR, GLACIER and SOUR decoder checkpoints
set -euo pipefail

mkdir -p checkpoints
for DS in msg canopus; do
  mist-download $DS-source && tar -xzf downloads/${DS}_all.tar.gz
  mist-download $DS-compact && tar -xzf downloads/${DS}_compact.tar.gz
  mist-download $DS-noaug --output-dir checkpoints
  mist-download $DS-glacier --output-dir checkpoints

  for SET in query neighbors; do
    sour-download $DS-sour-$SET && tar -xzf downloads/${DS}_sour_$SET.tar.gz
  done
  sour-download $DS-mist-sour-phase1 --output-dir checkpoints
  sour-download $DS-mist-sour --output-dir checkpoints
  for STAGE in midtrained posttrained; do
    sour-download $DS-decoder-$STAGE && tar -xzf downloads/sour_decoder_${STAGE}_$DS.tar.gz
  done
done
sour-download decoder-pretrained && tar -xzf downloads/sour_decoder_pretrained.tar.gz
