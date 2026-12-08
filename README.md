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

Run the CPU-only structural checks:

```bash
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
and `revisit-validate`. These package entry points are the supported interface;
the repository does not maintain a second set of shell launchers.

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
contract. Clinical features must be preprocessed before training. Then run the
primary 37-channel, 10-visit configuration:

```bash
revisit-train \
  --data_path /path/to/adni_dataset.pkl \
  --output_dir outputs/revisit_ad \
  --clinical_names_csv /path/to/feature_names.csv \
  --mmse_stats_json /path/to/preprocess_stats.json \
  --batch_size 16 \
  --max_visits 10 \
  --landmark_mode rolling \
  --prediction_horizon 60 \
  --rolling_risk_set mci \
  --use_history_transformer \
  --history_transformer_dim 384 \
  --history_transformer_heads 6 \
  --history_transformer_layers 1 \
  --history_transformer_dropout 0.15 \
  --use_gated_history_ode_hazard \
  --history_ode_gate_init -2.5 \
  --use_last_clinical_context \
  --use_patient_adaptive_ode_gate \
  --adaptive_ode_gate_hidden 16 \
  --adaptive_ode_gate_min 0.02 \
  --adaptive_ode_gate_max 0.18 \
  --adaptive_ode_gate_reg_weight 0.03 \
  --adaptive_ode_gate_smooth_weight 0.01 \
  --rank_loss_weight 0.2 \
  --rank_temperature 0.1 \
  --rank_loss_warmup_epochs 5 \
  --stage3_unfreeze_temporal_dynamics \
  --stage3_temporal_lr_scale 0.05 \
  --stage3_temporal_warmup_epochs 5 \
  --n_mc 0 \
  --device cuda \
  --seed 42 \
  --split_seed 42
```

Inspect all available command-line options with:

```bash
revisit-train --help
revisit-evaluate --help
revisit-validate --help
```

## Evaluation

ADNI internal evaluation:

```bash
revisit-evaluate \
  --model_path outputs/revisit_ad/calibrated_model.pt \
  --data_path /path/to/adni_dataset.pkl \
  --output_dir outputs/adni_eval \
  --clinical_names_csv /path/to/feature_names.csv \
  --batch_size 16 \
  --max_visits 10 \
  --n_mc 0 \
  --device cuda
```

NACC external evaluation uses the frozen checkpoint and the same 37-channel
mapping:

```bash
revisit-validate \
  --nacc_pkl /path/to/nacc_aligned_dataset.pkl \
  --model_paths outputs/revisit_ad/calibrated_model.pt \
  --summary_path outputs/nacc_external/nacc_external_summary.json \
  --clinical_names_csv /path/to/feature_names.csv \
  --d_clinical_base 79 \
  --batch_size 16 \
  --max_visits 10 \
  --n_mc 0 \
  --device cuda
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
