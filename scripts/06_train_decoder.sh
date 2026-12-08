#!/usr/bin/env bash
# SOUR decoder: pre-training -> mid-training per dataset -> correction pairs -> post-training of the correction
# blocks. Needs scripts/05 (D_mol, D_mid), scripts/03 (neighbors.npz) and the MIST^SOUR checkpoints. Finished models
# are copied to checkpoints/.
set -euo pipefail
source "$(dirname "$0")/common.sh"

launch -m sour.decoder.train --config configs/sour/pretrain.yaml
mkdir -p checkpoints/sour_decoder_pretrained
cp runs/sour/decoder_pretrained/{config.json,generation_config.json,model.safetensors,tokenizer.json} \
  checkpoints/sour_decoder_pretrained/

for DS in msg canopus; do
  if [[ $DS == msg ]]; then NAME=msg_all; MAX_RANK=64; else NAME=canopus_all; MAX_RANK=176; fi

  launch -m sour.decoder.train --config configs/sour/$DS/midtrain.yaml
  mkdir -p checkpoints/sour_decoder_midtrained_$DS
  cp runs/sour/decoder_midtrained_$DS/{config.json,generation_config.json,model.safetensors,tokenizer.json} \
    checkpoints/sour_decoder_midtrained_$DS/

  # Correction pairs (App. C.2).
  rm -rf data/sour/$DS/correction_pairs
  each_gpu sour-build-pairs --dataset-root data/$NAME --train-cache data/compact/$DS/train \
    --neighbors data/sour/$DS/neighbors.npz --max-rank $MAX_RANK --mist checkpoints/mist_${DS}_sour.ckpt \
    --glacier checkpoints/glacier_$DS.ckpt --tokenizer checkpoints/sour_decoder_midtrained_$DS \
    --output data/sour/$DS/correction_pairs

  launch -m sour.decoder.train_correction --config configs/sour/$DS/posttrain.yaml
  mkdir -p checkpoints/sour_decoder_posttrained_$DS
  cp runs/sour/decoder_posttrained_$DS/{config.json,generation_config.json,model.safetensors,tokenizer.json} \
    checkpoints/sour_decoder_posttrained_$DS/
done
