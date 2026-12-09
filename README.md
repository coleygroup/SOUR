# SOUR: Scaling Synthetic Data for Small Molecule Structure Elucidation via Train- and Test-Time Guidance

This repository contains the code for [*SOUR: Scaling Synthetic Data for Small Molecule Structure Elucidation via
Train- and Test-Time Guidance*](https://arxiv.org/abs/2612.12176).

SOUR generates molecular structures from tandem mass spectra (MS/MS). Instead of adding random simulated spectra, it
uses a forward simulator, GLACIER, to build synthetic data around the experimental spectra being interpreted.
This synthetic data adapts the spectrum-to-fingerprint encoder (MIST<sup>SOUR</sup>). It also teaches a SAFE-based
decoder to read imperfect fingerprints and to revise its candidates from simulated-versus-observed spectral
feedback. With known molecular formulae, SOUR-full recovers the exact structure at top-1 for 27.35% of NPLIB1 and
17.98% of MassSpecGym test spectra.

<p align="center">
  <img src="assets/fig1_overview.png" width="620">
  <br>
  <em>Random synthetic augmentation covers the test domain poorly. SOUR selects and adapts to the simulated pairs
  closest to the test queries (★), whose labels (☆) are never used.</em>
</p>

## Method

<p align="center">
  <img src="assets/fig2_framework.png" width="900">
  <br>
  <em>The encoder E<sub>θ</sub> maps a spectrum y to a fingerprint z, and the decoder D<sub>ϕ</sub> generates the
  molecule x. Left: encoder adaptation on spectral neighbors (Phase 1) and prediction neighbors (Phase 2).
  Right: decoder pre-training, mid-training and post-training.</em>
</p>

### Encoder: MIST<sup>SOUR</sup>

**Phase 1: spectral neighbors.** For each test spectrum, GLACIER simulates the PubChem structures within the
neutral precursor mass window (±0.01 Da on MSG, ±0.1 Da on NPLIB1) under the query's adduct and instrument. The
structures are ranked by binned spectral cosine (Eq. 2). The top 64 (MSG) or 2,048 (NPLIB1) candidates are
simulated at 10–50 eV. A second set contains simulated Tanimoto neighbors of the training structures (Eq. 1). MIST
No-aug. is fine-tuned on both sets together with the real training spectra.

**Phase 2: prediction neighbors.** The Phase 1 prediction for each query retrieves structures in the same mass
window by soft Tanimoto (Eq. 5). This ranking is fused with the spectral ranking by reciprocal-rank fusion
(κ = 60). The fingerprint medoid of the top 10 fused candidates (η = 0.02, Eq. 12) becomes the query's pseudo-label.
The encoder is then trained on the pseudo-labeled query spectra, rehearsing real spectra alongside (Eq. 6).

Both phases see the test spectra but not their labels. MSG and NPLIB1 validation and test structures
(`data/exclude_inchikey.csv`) are removed from the PubChem library and from the decoder corpora.

### Decoder

| Stage | Data | What is learned |
|---|---|---|
| Pre-training | 1.17B SAFE-GPT molecules | SAFE generation from the formula and the 4,096-bit Morgan fingerprint (16-layer GPT-2) |
| Mid-training | 100M molecules | Robustness to encoder errors: fingerprints are perturbed by an error model Π fitted to MIST<sup>SOUR</sup> (Eq. 8) |
| Post-training | Fingerprint neighbors x′ of training structures | Two added blocks and 308 feedback tokens correct x′ from keep, edit and missing-peak cues of its simulated spectrum (Eq. 10) |

**Inference.** SOUR-base decodes 50 beams and ranks the candidates that match the formula by similarity to the
predicted fingerprint. SOUR-full simulates the top 8 candidates and decodes 8 feedback-conditioned revisions of
each. It ranks the merged pool by beam rank, spectral Jensen–Shannon distance, fingerprint distance and a revision
offset (Eq. 16).

## Results

### Fingerprint prediction

Mean Tanimoto similarity on the full test sets (NPLIB1 n = 819, MassSpecGym n = 17,556).

| Encoder | NPLIB1 | MassSpecGym |
|---|---|---|
| MIST No-aug. | 0.459 | 0.262 |
| MIST<sup>SOUR</sup> | **0.606** | **0.527** |

<p align="center">
  <img src="assets/fig3_scaling.png" width="760">
  <br>
  <em>MassSpecGym scaling study. Query-conditioned synthetic data improves fingerprint prediction (left) and SOUR-base
  top-1 accuracy (right) almost monotonically, while randomly selected synthetic data gives modest gains.</em>
</p>

### *De novo* structure elucidation

Known molecular formula. Acc@k is exact recovery (%), and Tani@k is the 2048-bit ECFP4 Tanimoto similarity.
Entries marked † are quoted from the original publications.

| Model | NPLIB1 Acc@1 | Tani@1 | Acc@10 | Tani@10 | MSG Acc@1 | Tani@1 | Acc@10 | Tani@10 |
|---|---|---|---|---|---|---|---|---|
| Spec2Mol† | 0.00 | 0.12 | 0.00 | 0.16 | 0.00 | 0.12 | 0.00 | 0.16 |
| MIST + Neuraldecipher† | 2.32 | 0.35 | 6.11 | 0.43 | 0.00 | 0.14 | 0.00 | 0.16 |
| MIST + MSNovelist† | 5.40 | 0.34 | 11.04 | 0.44 | 0.00 | 0.06 | 0.00 | 0.15 |
| MADGEN† | 2.10 | 0.22 | 2.39 | 0.27 | 1.31 | 0.20 | 1.54 | 0.26 |
| MS-BART† | 7.45 | 0.44 | 10.99 | 0.51 | 1.26 | 0.23 | 1.28 | 0.28 |
| MSAnchor† | 8.51 | 0.38 | 16.90 | 0.49 | 2.68 | 0.32 | 4.67 | 0.41 |
| DiffMS† | 8.34 | 0.35 | 15.44 | 0.47 | 2.30 | 0.28 | 4.25 | 0.39 |
| *MIST 2M/4M-aug. encoder* | | | | | | | | |
| FRIGID-base | 12.94 | 0.50 | 18.93 | 0.56 | 8.21 | 0.37 | 9.82 | 0.42 |
| MS-GPT | 16.12 | 0.52 | 26.13 | 0.60 | 8.85 | 0.38 | 11.69 | 0.44 |
| SOUR-base | 14.77 | 0.53 | 27.11 | 0.59 | 10.87 | 0.42 | 14.56 | 0.45 |
| SOUR-full | 18.32 | 0.53 | 28.57 | 0.59 | 11.67 | 0.40 | 14.94 | 0.43 |
| *MIST<sup>SOUR</sup> encoder* | | | | | | | | |
| FRIGID-base | 20.17 | 0.56 | 27.65 | 0.63 | 12.14 | 0.45 | 14.79 | 0.50 |
| FRIGID | 20.51 | 0.58 | 34.31 | 0.65 | 12.82 | 0.45 | 17.48 | 0.49 |
| MS-GPT | 23.93 | 0.59 | 36.02 | **0.67** | 14.29 | 0.48 | 20.07 | 0.54 |
| SOUR-base | 23.20 | **0.61** | 37.36 | **0.67** | 17.09 | **0.52** | 24.06 | **0.56** |
| **SOUR-full** | **27.35** | **0.61** | **40.42** | **0.67** | **17.98** | 0.50 | **24.70** | 0.54 |

<p align="center">
  <img src="assets/fig4_inference_cost.png" width="820">
  <br>
  <em>Top-1 accuracy versus inference cost per spectrum. Each SOUR curve starts at SOUR-base; the following points
  add test-time correction.</em>
</p>

## Repository structure

```
assets/                                        README figures
configs/
  mist/{msg,canopus}/phase{1,2}.yaml           MIST^SOUR training (mist-train)
  sour/pretrain.yaml                           decoder pre-training
  sour/{msg,canopus}/{midtrain,posttrain,predict}.yaml
data/exclude_inchikey.csv                      held-out MSG/NPLIB1 connectivities
scripts/01_download.sh ... 07_predict.sh       end-to-end pipeline (launch helpers in common.sh)
src/mist/                                      MIST encoder and GLACIER inference (coleygroup/MIST)
src/sour/
  encoder/    library.py (PubChem library), retrieval.py (Eq. 2), neighbors.py (Eq. 1),
              simulate.py (synthetic caches), pseudolabel.py (Eq. 5, 12)
  decoder/    tokenizer.py, model.py, data.py (D_mol, D_mid), error_model.py (Π), train.py,
              feedback.py, correction.py, pairs.py, train_correction.py
  inference/  generate.py (SOUR-base), refine.py (SOUR-full, Eq. 16), predict.py
  spectra.py, glacier.py, fingerprints.py, chemistry.py, metrics.py, download.py
tests/
```

The encoder implementation in `src/mist` follows [coleygroup/MIST](https://github.com/coleygroup/MIST) and shares
its data formats and its training and evaluation commands.

## Installation

```bash
git clone https://github.com/coleygroup/SOUR.git
cd SOUR
conda env create -f environment.yml
conda activate sour
pip install -e .
```

GLACIER simulation is needed for synthetic data, correction pairs and SOUR-full. It also requires the public
[ms-pred](https://github.com/coleygroup/ms-pred) at revision `708148c`, with its DGL and PyTorch Geometric
dependencies:

```bash
git clone https://github.com/coleygroup/ms-pred.git
git -C ms-pred checkout 708148c2a8eb0c32120644436fefd2fe90cd2214
pip install -e ms-pred
```

## Usage

All commands run from the repository root. `NPROC_PER_NODE` sets the number of local GPUs and `WORKERS` the number
of CPU processes (defaults 1 and 16):

```bash
NPROC_PER_NODE=4 bash scripts/06_train_decoder.sh
```

Each training configuration fixes the global batch, and gradient accumulation is derived from the number of GPUs.
MIST<sup>SOUR</sup> training runs on 1, 2 or 4 GPUs and decoder training on 1, 2, 4 or 8. Query retrieval, GLACIER
prediction, correction-pair construction and SOUR inference run one shard per GPU. These commands also take
`--shard i --num-shards n` directly, for example in a cluster job array. On Blackwell GPUs with NCCL 2.26, multi-GPU
training needs `NCCL_PROTO=LL` ([NVIDIA/nccl#2418](https://github.com/NVIDIA/nccl/issues/2418)).

### 1. Download data and checkpoints

```bash
bash scripts/01_download.sh
```

This fetches two sets of files. From the coleygroup/MIST release: the processed MSG and NPLIB1 data, the compact
caches, and the MIST No-aug. and GLACIER checkpoints. From this release: the SOUR synthetic data and checkpoints
listed under [Data and checkpoints](#data-and-checkpoints). These files are enough to run step 7 directly;
retraining runs steps 2–6 in order.

### 2. Build the PubChem library

```bash
bash scripts/02_build_library.sh
```

This step runs on CPU. It downloads PubChem `CID-SMILES.gz`, standardizes the structures and deduplicates them by
connectivity, and removes held-out structures. It writes mass-sorted shards to `data/pubchem/library`.

### 3. Phase 1 synthetic data

```bash
bash scripts/03_build_synthetic.sh
```

Runs query retrieval (Eq. 2), training-neighbor retrieval (Eq. 1) and GLACIER simulation. It writes the query
retrieval to `data/sour/{msg,canopus}/retrieval` and the MIST synthetic caches to
`data/sour/{msg,canopus}/{query,neighbors}`. Each synthetic row records its source molecule and simulation
conditions: `molecule.npy` indexes the SMILES, InChIKey and formula in `molecules.h5`, and `condition.npy` indexes
the adduct, instrument and collision energy in `conditions.tsv`.

### 4. Train MIST<sup>SOUR</sup>

```bash
bash scripts/04_train_mist.sh
```

Runs Phase 1 training, Phase 2 pseudo-labeling and Phase 2 training. The validation-selected Phase 1 EMA and the
final Phase 2 EMA are copied to `checkpoints/mist_{msg,canopus}_sour_phase1.ckpt` and
`checkpoints/mist_{msg,canopus}_sour.ckpt`. The script then calibrates the threshold on validation and evaluates
on test with `mist-evaluate`. To skip Phase 1 and start from the released Phase 1 encoders (Phase 2 then needs only
the query retrieval of step 3):

```bash
bash scripts/04_train_mist.sh phase2
```

### 5. Decoder corpora

```bash
bash scripts/05_prepare_safe.sh
```

This step runs on CPU. It downloads SAFE-GPT and writes two corpora: `data/safe/d_mol`, with held-out structures
removed, and the 100M-molecule mid-training sample `data/safe/d_mid`.

### 6. Train the SOUR decoder

```bash
bash scripts/06_train_decoder.sh
```

Runs pre-training, then for each dataset mid-training, correction-pair construction and post-training.
Mid-training uses the packaged error models. To refit one from a MIST<sup>SOUR</sup> checkpoint, run the command
below and point `perturbation.error_model` in the mid-training configuration at the output:

```bash
sour-fit-error-model --mist checkpoints/mist_msg_sour.ckpt --train-cache data/compact/msg/train \
  --val-cache data/compact/msg/val --output data/sour/msg/error_model.npz
```

### 7. Predict and evaluate

```bash
bash scripts/07_predict.sh
```

Runs SOUR-base and SOUR-full on both test sets and writes `results/sour/{msg,canopus}/{base,full}/metrics.json`.
For a single run:

```bash
sour-predict --config configs/sour/canopus/predict.yaml --mode full --output results/canopus_full.jsonl
sour-evaluate --predictions results/canopus_full.jsonl --test-cache data/compact/canopus/test \
  --labels data/canopus_all/labels.tsv --output results/canopus_full_metrics.json
```

## Data and checkpoints

The SOUR synthetic data and checkpoints are released on Zenodo
([DOI: 10.5281/zenodo.24985233](https://doi.org/10.5281/zenodo.24985233)). `sour-download --list` shows them;
`sour-download <name>` downloads one and verifies its SHA-256.
Processed spectra, compact caches, and the MIST No-aug. and GLACIER checkpoints come from the
[coleygroup/MIST](https://github.com/coleygroup/MIST) release
([DOI: 10.5281/zenodo.24964821](https://doi.org/10.5281/zenodo.24964821)) via `mist-download`.

| Artifact | Contents |
|---|---|
| `{msg,canopus}-sour-query` | Phase 1 query-conditioned synthetic spectra (2,538,635 / 7,654,065) |
| `{msg,canopus}-sour-neighbors` | Phase 1 training-neighbor synthetic spectra (2,461,365 / 5,551,565) |
| `{msg,canopus}-mist-sour-phase1` | MIST<sup>SOUR</sup> encoders after Phase 1 |
| `{msg,canopus}-mist-sour` | MIST<sup>SOUR</sup> encoders after Phase 2, used for SOUR inference |
| `decoder-pretrained` | SOUR decoder after pre-training |
| `{msg,canopus}-decoder-midtrained` | SOUR decoder after mid-training |
| `{msg,canopus}-decoder-posttrained` | SOUR decoder with correction blocks |

The encoder error models used for mid-training ship with the package (`src/sour/decoder/error_models`).

## License

MIT; see [LICENSE.md](LICENSE.md) and [NOTICE.md](NOTICE.md).

## Citation

```bibtex
@article{liu2026sour,
  title   = {{SOUR}: Scaling Synthetic Data for Small Molecule Structure Elucidation via Train- and Test-Time Guidance},
  author  = {Liu, Hongxuan and Manjrekar, Mrunali and Wang, Runzhong and Coley, Connor W.},
  journal = {arXiv preprint arXiv:2612.12176},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.12176}
}
```
