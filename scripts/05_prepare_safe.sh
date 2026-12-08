#!/usr/bin/env bash
# D_mol: every SAFE-GPT molecule (train, validation and test splits) after removing MSG/NPLIB1 validation and test
# connectivities (data/exclude_inchikey.csv), unparsable molecules and examples longer than 512 tokens.
# D_mid: a uniform sample of 100M molecules from D_mol. CPU only (~1.17B molecules).
set -euo pipefail
source "$(dirname "$0")/common.sh"
huggingface-cli download datamol-io/safe-gpt --repo-type dataset --local-dir data/safe/safe-gpt
python -m sour.decoder.data prepare --source data/safe/safe-gpt --output data/safe/d_mol \
  --exclude data/exclude_inchikey.csv --workers "$WORKERS"
python -m sour.decoder.data subsample --source data/safe/d_mol --output data/safe/d_mid --size 100000000 --seed 0
