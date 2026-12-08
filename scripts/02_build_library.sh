#!/usr/bin/env bash
# Build the PubChem structure library used by query and neighbor retrieval.
# Downloads CID-SMILES.gz (~1.5 GB) from the PubChem FTP, standardizes ~119M
# structures, drops MSG/NPLIB1 validation and test connectivities listed in
# data/exclude_inchikey.csv, and writes mass-sorted shards (~60 GB) to
# data/pubchem/library. CPU only.
set -euo pipefail
source "$(dirname "$0")/common.sh"

mkdir -p data/pubchem
if [[ ! -f data/pubchem/CID-SMILES.gz ]]; then
  curl -L --fail -o data/pubchem/CID-SMILES.gz \
    https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/CID-SMILES.gz
fi

sour-build-library \
  --smiles data/pubchem/CID-SMILES.gz \
  --exclude data/exclude_inchikey.csv \
  --work data/pubchem/chunks \
  --output data/pubchem/library \
  --workers "$WORKERS"
rm -rf data/pubchem/chunks
