# How Reliable Are Deepfake Detectors? An Experimental Analysis of Calibration and Conformal Prediction

**Gerasimos Vonitsanos and Andreas Kanavos**

- Gerasimos Vonitsanos — Computer Engineering and Informatics Department, University of Patras, Patras, Greece
- Andreas Kanavos — Department of Informatics, Ionian University, Corfu, Greece

**Submission venue:** [Future Internet](https://www.mdpi.com/journal/futureinternet) (MDPI)  
**Special Issue:** [AI and Machine Learning in Intelligent Systems](https://www.mdpi.com/journal/futureinternet/special_issues/S7UZ558I10)

## Overview

Source code for the experimental evaluation of five deepfake detector configurations and two fusion strategies on WildDeepfake. The evaluation covers sequence-level classification, archive-weighted performance, paired bootstrap analysis, temperature scaling, logistic calibration, isotonic regression, selective classification, class-conditional conformal prediction, and frame-budget sensitivity.

## Repository structure

```text
configs/
    experiment.yaml           # Dataset, model and training settings
src/
    common.py                 # Shared utilities
    build_manifest.py         # Archive-aware dataset partitioning
    validate_splits.py        # Partition and manifest checks
    preprocess_faces.py       # Frame sampling and preprocessing
    data.py                   # Dataset and transformations
    models.py                 # Five detector configurations
    train.py                  # Training, checkpointing and prediction export
evaluation/
    analyze.py                # Statistical evaluation and metric export
    tables.py                 # 15 tables in CSV and LaTeX
    plot.py                   # 13 vector PDF figures
    requirements.txt          # Evaluation dependencies
run_experiment.py              # Unified experiment driver
requirements-training.txt      # Training dependencies
```

## Model configurations

| Model | Adaptation | Selected learning rate |
|---|---|---:|
| EfficientNet-B0 | Full fine-tuning | 1e-5 |
| ViT-B/16 | Full fine-tuning | 1e-4 |
| ViT-B/16 | LayerNorm tuning | 1e-3 |
| CLIP ViT-B/16 | LayerNorm tuning | 1e-3 |
| DINOv3 ViT-B/16 | LayerNorm tuning | 3e-4 |

The training seeds are 42, 123, and 2024. The evaluation additionally constructs simple and validation-weighted fusion of CLIP and DINOv3.

## Training

Install the PyTorch and torchvision builds appropriate for the available GPU and install the remaining training dependencies:

```bash
python -m pip install -r requirements-training.txt
```

Obtain WildDeepfake from `xingjunm/WildDeepfake`. Place only the original `real_test` and `fake_test` TAR archives in the dataset directory for this experiment. The study repartitions these archives into training, validation, calibration, and test partitions using a fixed seed (2024); it does not use the official benchmark split. Each archive is treated as a class-specific group. DINOv3 requires access to the gated pretrained model on Hugging Face and authentication with an authorized account.

```bash
hf download xingjunm/WildDeepfake --repo-type dataset \
  --include "deepfake_in_the_wild/real_test/*" "deepfake_in_the_wild/fake_test/*" \
  --local-dir work/data/wilddeepfake

python run_experiment.py prepare --dataset-root work/data/wilddeepfake
python run_experiment.py smoke --device cuda
python run_experiment.py lr --device cuda
python run_experiment.py select
python run_experiment.py final --device cuda
```

The smoke stage is optional. The learning-rate search and selection use validation AUROC, and the final runs reuse the selected seed-42 checkpoint when available. Change runtime settings in `configs/experiment.yaml`. The output directory is `work/` by default; do not mix outputs produced with different manifests or split definitions. Training requires GPU resources; evaluation does not.

## Evaluation

Use a separate Python 3.12 environment for the pinned CPU-based evaluation dependencies:

```bash
python -m pip install -r evaluation/requirements.txt
python run_experiment.py evaluate --original work
```

For archived experiment exports, both directories and ZIP files are supported:

```bash
python run_experiment.py evaluate --original original_outputs.zip \
  --dino dinov3_outputs.zip --verify-original
```

The optional `--dino` argument is needed only when DINOv3 outputs were saved separately. The optional `--verify-original` checks the archived four-detector metrics against the original stored results. It is not required for fresh training runs.

The export format is:

```text
work/
    metadata/videos_manifest.csv
    metadata/videos_manifest_with_counts.csv
    splits/split_hashes.json
    splits/wilddeepfake/*.csv
    outputs/wilddeepfake/<model>/seed_<seed>/
        config.yaml
        environment.json
        summary.json
        split_hashes.json
        validation_frames.csv
        calibration_frames.csv
        test_wilddeepfake_frames.csv
```

Every prediction CSV must include the sequence ID, frame index, label, and the two logits. Evaluation verifies the split hashes, group disjointness, frame alignment across detector runs, and label consistency. The default bootstrap uses 10,000 paired, class-stratified replicates. The calibration comparison evaluates temperature scaling, regularized logistic calibration and isotonic regression using the same calibration and test partitions. Per-seed metrics, summaries and paired archive-bootstrap NLL intervals are exported in `calibration_comparison_*.csv`.

The evaluation creates three output directories:

| Directory | Contents |
|---|---|
| `results/` | Per-seed metrics, aggregate statistics, audits and prediction summaries |
| `tables/` | 15 manuscript tables in LaTeX, corresponding CSVs, and combined `tables.tex` |
| `figures/` | 13 vector PDF figures with the manuscript filenames |

The output directories are generated locally by the evaluation scripts and are not tracked in the repository. The table generator reproduces the manuscript table layouts and calculated values, retaining full numerical precision in the CSV files.

The dataset, checkpoints and full frame-level prediction exports are not included. Generate the exports using the training code or supply the archived experimental exports to reproduce the complete evaluation.

## License

This repository is distributed under the [Apache License 2.0](LICENSE).
