# ReVisit-AD

ReVisit-AD is a longitudinal multimodal survival model for dynamically updating
the risk of progression from mild cognitive impairment (MCI) to Alzheimer’s
dementia. This repository packages the current primary configuration:

- 37 aligned clinical input channels selected from a 79-channel raw schema;
- voxel-wise three-dimensional MRI and 20 MRI-derived regional volumes;
- at most 10 visible visits at each rolling prediction landmark;
- mask-aware learned clinical imputation and FiLM conditioning;
- a time-aware history Transformer;
- neural-ODE extrapolation and a direct-history risk path;
- patient-adaptive fusion of the two risk paths;
- discrete risks at 12, 24, 36, 48, and 60 months.

The primary reporting horizon is 36 months. The training design retains a
60-month terminal risk output and selects checkpoints using validation-set
patient-weighted concordance based on that terminal output.

## Repository scope

This is a source-only release. It does **not** contain ADNI/NACC data, derived
MRI arrays, participant-level predictions, or pretrained weights. See
[`NOTICE.md`](NOTICE.md) and [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md).

The code in this directory was extracted from the research workspace and
restricted to the ReVisit-AD training and evaluation path. Historical experiments,
ablation branches, server watchdogs, and manuscript-only analysis scripts are
not included.

## Installation

Python 3.10 or newer is recommended. Install PyTorch using the command suitable
for your CUDA version, then install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Run the CPU-only structural check:

```bash
python scripts/verify_install.py
python -m unittest discover -s tests -v
```

## Package layout

The installable package uses the standard `src` layout:

```text
src/revisit_ad/
├── model.py               ReVisit-AD model
├── model_core.py          reusable model components
├── backbone.py            multimodal encoders
├── dataset.py             temporal dataset
├── data.py                batch collation
├── training.py            lightweight training entry point
├── training_pipeline.py   staged training and checkpoint workflow
├── evaluation.py          internal evaluation command
├── external_validation.py external validation command
├── metrics.py             survival metrics
├── survival.py            landmark sampling and survival utilities
├── model.json             default configuration
└── clinical_features.csv  clinical mapping
```

The installed command-line programs are `revisit-train`, `revisit-evaluate`,
and `revisit-validate`. Shell launchers in `scripts/` provide the fixed primary
configuration used in the study.

Releases follow semantic versioning. Changes are recorded in
[`CHANGELOG.md`](CHANGELOG.md), and contributions follow
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Clinical profile

The default profile is `standard`. Its indices, names, and
cross-cohort source mappings are stored in
[`src/revisit_ad/clinical_features.csv`](src/revisit_ad/clinical_features.csv).
The executable configuration summary is
[`src/revisit_ad/model.json`](src/revisit_ad/model.json).

Feature selection is structural: excluded channels are removed from both the
clinical values and observation-indicator vector. They are not replaced by
zeros or retained as missingness indicators.

## Training

Prepare a participant-disjoint ADNI pickle following the documented data
contract, then run:

```bash
DATA_PATH=/path/to/adni_dataset.pkl \
CLINICAL_NAMES_CSV=/path/to/feature_names.csv \
MMSE_STATS_JSON=/path/to/preprocess_stats.json \
OUTPUT_DIR=outputs/revisit_ad \
DEVICE=cuda \
bash scripts/train.sh
```

The launcher calls the installed `revisit-train` package entry point and fixes
the primary architecture and preprocessing profile while
allowing machine-specific paths, device, batch size, and worker count to be
provided through environment variables.

The command can also be called directly:

```bash
revisit-train --help
revisit-evaluate --help
revisit-validate --help
```

## Evaluation

ADNI internal evaluation:

```bash
MODEL_PATH=outputs/revisit_ad/calibrated_model.pt \
DATA_PATH=/path/to/adni_dataset.pkl \
CLINICAL_NAMES_CSV=/path/to/feature_names.csv \
OUTPUT_DIR=outputs/adni_eval \
bash scripts/evaluate_internal.sh
```

NACC external evaluation uses the frozen checkpoint and the same 37-channel
mapping:

```bash
MODEL_PATH=outputs/revisit_ad/calibrated_model.pt \
DATA_PATH=/path/to/nacc_aligned_dataset.pkl \
CLINICAL_NAMES_CSV=/path/to/feature_names.csv \
OUTPUT_DIR=outputs/nacc_external \
bash scripts/evaluate_external.sh
```

Use `N_MC=0` for deterministic point estimates or set a positive value to run
Monte Carlo latent-time inference. External outcomes must not be used for model
selection, tuning, or recalibration when reporting untouched external
validation.

## Reproducibility boundaries

- Participant identifiers must not cross training, validation, and test sets.
- All visits from a sampled participant remain grouped in bootstrap analyses.
- Inputs at a rolling landmark must contain only measurements available by that
  landmark.
- The public feature mapping must match the 79-channel raw schema exactly.
- MRI acquisition and clinical-visit alignment must be implemented upstream;
  this repository assumes already aligned visit records.

## Citation

A citation file will be added after the associated manuscript metadata and DOI
are final. Until then, cite the software version/commit and the accompanying
manuscript preprint if available.

## License

ReVisit-AD is licensed under the Apache License, Version 2.0. The license
applies to the source code only and does not grant access to ADNI or NACC data;
see [`LICENSE`](LICENSE) and [`NOTICE.md`](NOTICE.md).
