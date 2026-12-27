## Overview

Code for the experimental evaluation of deepfake detection on WildDeepfake. The workflow includes detector training, frame-logit export, probability calibration, archive-aware statistical analysis, selective classification, conformal prediction, and frame sampling sensitivity.

## Repository structure

```text
deepfake_wilddeepfake.ipynb  # Training and frame-level prediction export
evaluation/
    analyze.py             # CPU-based evaluation and CSV generation
    plot.py                # Manuscript figures (vector PDF)
    requirements.txt        # Evaluation dependencies
```

## Training and prediction export

Open `deepfake_wilddeepfake.ipynb` in Google Colab with a GPU runtime and execute the cells in order. The notebook creates the training configuration and source modules, prepares the dataset, trains the detectors, and exports frame-level logits.

The five detector configurations are EfficientNet-B0 (full fine-tuning), ViT-B/16 (full fine-tuning and LayerNorm tuning), CLIP ViT-B/16 (LayerNorm tuning), and DINOv3 ViT-B/16 (LayerNorm tuning). The training seeds are 42, 123, and 2024. The evaluation also constructs simple and validation-weighted CLIP/DINOv3 fusion.

For this experiment, the authentic and manipulated WildDeepfake test folders are repartitioned into training, validation, calibration, and test sets using class-specific TAR archives as groups. This is the experimental partition, not the official benchmark split. Retain the same manifest, split files and split hashes across all model runs. Use the notebooks' 20-frame setting and export the final predictions for all three seeds. The notebook's original post-processing is optional; the scripts below generate the extended evaluation.

## Evaluation

The evaluation scripts run on CPU without loading checkpoints or retraining. Python 3.12.16 was used for the evaluation. Install the pinned dependencies:

```bash
python -m pip install -r evaluation/requirements.txt
```

Run the evaluation against the output directory from the notebook (or a ZIP containing that directory):

```bash
python evaluation/analyze.py --original /path/to/deepfake_exp_work --out results --bootstrap 10000
python evaluation/plot.py --results results --out figures
```

If DINOv3 outputs were exported separately, provide the directory or ZIP containing its `seed_42`, `seed_123`, and `seed_2024` directories:

```bash
python evaluation/analyze.py --original original_outputs.zip --dino dinov3_outputs.zip --out results --bootstrap 10000
python evaluation/plot.py --results results --out figures
```

The expected training export structure is:

```text
deepfake_exp_work/
    metadata/videos_manifest.csv
    splits/split_hashes.json
    splits/wilddeepfake/...
    outputs/wilddeepfake/<model>/seed_<seed>/
        config.yaml
        environment.json
        summary.json
        split_hashes.json
        validation_frames.csv
        calibration_frames.csv
        test_wilddeepfake_frames.csv
```

Each prediction CSV must provide `video_id`, `frame_index`, `label`, `logit_0`, and `logit_1`. The analysis verifies split hashes, group disjointness, label agreement, 20 frame predictions per sequence, and alignment of the prediction files across all detectors and seeds. If reproducing the original archived four-detector outputs, optionally pass `--verify-original` to compare against `results/metrics_video_level.csv` inside the training export.

## Generated results

| Analysis | Main output files |
|---|---|
| Dataset and configuration audit | `partition_audit.csv`, `prediction_audit.csv`, `training_configuration.csv`, `training_environment.csv` |
| Classification performance | `metrics_summary.csv`, `metrics_per_seed.csv`, `fusion_weights.csv` |
| Archive-aware evaluation | `archive_weighted_summary.csv`, `bootstrap_auroc.csv`, `bootstrap_pairwise.csv` |
| Probability calibration | `metrics_summary.csv`, `reference_baseline.csv`, `reliability_bins.csv` |
| Selective classification | `selective_test_rank_summary.csv`, `selective_validation_threshold_summary.csv` |
| Conformal prediction | `conformal_summary.csv`, `conformal_per_seed.csv` |
| Frame sampling sensitivity | `frame_budget_summary.csv`, `frame_budget_per_seed.csv` |

All metrics are reported per seed and/or as the mean and sample standard deviation over the three seeds. The default bootstrap uses 10,000 paired class-stratified replicates, with sequence-level and archive-level resampling. The analysis records input-file hashes, library versions, and the bootstrap seed in `analysis_environment.json`. The plotting script generates separate PDF figures for each experimental analysis.

The dataset, trained weight files, and full prediction exports are not included in this repository. Generate the required exports with the training notebook before running the evaluation scripts.
