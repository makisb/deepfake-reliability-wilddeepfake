# Experiment driver: smoke test, LR search, LR selection, final runs and post-processing stages.
"""Orchestrates the staged protocol.

  python run_experiment.py smoke   --device cuda
  python run_experiment.py lr      --device cuda     # configs x 3 LRs, seed 42
  python run_experiment.py select                    # picks best LR per (source, model)
  python run_experiment.py final   --device cuda     # configs x 3 seeds (seed-42 pilot reused)
  python run_experiment.py evaluate                  # all metrics, tables and figures

All stages are resumable (finished runs are skipped).
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys
from pathlib import Path

from src.common import MODEL_SPECS, load_config, write_json


# Candidate learning rates for a model (depends on full vs. LayerNorm adaptation).
def lr_list(cfg, model):
    return cfg["training"]["lr_grid"][MODEL_SPECS[model][1]]


# Output directory of the pilot (LR-search) run of a (source, model, learning rate).
def pilot_dir(cfg, source, model, lr):
    return Path(cfg["paths"]["pilot_dir"]) / source / model / f"lr_{lr:g}" / f"seed_{cfg['training']['pilot_seed']}"


# Smoke test: every model for 2 epochs on a few videos (training, checkpointing, logit export).
def stage_smoke(cfg, device, bs):
    from src.train import run
    source = cfg["source_domains"][0]
    for model in cfg["models"]:
        lr = lr_list(cfg, model)[1]
        out = Path("work/outputs_smoke") / model
        run(cfg, source, model, 42, lr, out, device, export=True, smoke_n=40,
            max_epochs=2, batch_size=bs, resume_skip=False)
    print("smoke tests finished")


# LR search: one pilot run per (model, candidate LR) with the pilot seed; finished runs are skipped.
def stage_lr(cfg, device, bs):
    from src.train import run
    for source in cfg["source_domains"]:
        for model in cfg["models"]:
            for lr in lr_list(cfg, model):
                run(cfg, source, model, cfg["training"]["pilot_seed"], lr,
                    pilot_dir(cfg, source, model, lr), device, export=False, batch_size=bs,
                    max_epochs=cfg["training"].get("pilot_max_epochs"))


# Select the best LR per (source, model) by validation AUROC; optionally prune the other checkpoints.
def stage_select(cfg, prune=False):
    sel = {}
    for source in cfg["source_domains"]:
        for model in cfg["models"]:
            cands = []
            for lr in lr_list(cfg, model):
                f = pilot_dir(cfg, source, model, lr) / "summary.json"
                if f.exists():
                    s = json.loads(f.read_text())
                    cands.append((-s["best_val_auroc"], s["best_val_loss"], lr))
            if len(cands) != len(lr_list(cfg, model)):
                raise RuntimeError(f"Incomplete LR search for {source}/{model}")
            if cands:
                sel[f"{source}/{model}"] = sorted(cands)[0][2]
    write_json(sel, Path(cfg["paths"]["pilot_dir"]) / "lr_selection.json")
    print(json.dumps(sel, indent=2))
    if prune:
        for key, best_lr in sel.items():
            source, model = key.split("/")
            for lr in lr_list(cfg, model):
                if lr != best_lr:
                    f = pilot_dir(cfg, source, model, lr) / "best_model.pth"
                    if f.exists():
                        f.unlink()
        print("pruned non-selected pilot checkpoints")


# Final runs: every seed per model with the selected LR (the seed-42 pilot is reused if it was a full-length run).
def stage_final(cfg, device, bs):
    from src.train import run, export_existing
    sel = json.loads((Path(cfg["paths"]["pilot_dir"]) / "lr_selection.json").read_text())
    for source in cfg["source_domains"]:
        for model in cfg["models"]:
            lr = sel[f"{source}/{model}"]
            for seed in cfg["training"]["seeds"]:
                out = Path(cfg["paths"]["outputs_dir"]) / source / model / f"seed_{seed}"
                if (out / "summary.json").exists():
                    if all((out / f).is_file() for f in ("validation_frames.csv", "calibration_frames.csv", "test_wilddeepfake_frames.csv")):
                        continue
                    if (out / "best_model.pth").is_file():
                        export_existing(cfg, out, source, model, seed, device)
                        continue
                    raise RuntimeError(f"Incomplete final run without checkpoint: {out}")
                pilot = pilot_dir(cfg, source, model, lr)
                reusable = cfg["training"].get("pilot_max_epochs") is None
                if reusable and seed == cfg["training"]["pilot_seed"] and (pilot / "summary.json").exists() and (pilot / "best_model.pth").exists():
                    if out.exists():
                        shutil.rmtree(out)
                    shutil.copytree(pilot, out)
                    export_existing(cfg, out, source, model, seed, device)
                else:
                    run(cfg, source, model, seed, lr, out, device, export=True, batch_size=bs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "smoke", "lr", "select", "final", "evaluate", "post"])
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--dataset-root")
    ap.add_argument("--original", help="Training output directory or ZIP")
    ap.add_argument("--dino", help="Optional separate DINOv3 outputs directory or ZIP")
    ap.add_argument("--verify-original", action="store_true")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--results", default="results")
    ap.add_argument("--prune", action="store_true", help="select stage: delete non-selected pilot checkpoints")
    a = ap.parse_args()
    cfg = load_config(a.config)

    if a.stage == "select":
        return stage_select(cfg, a.prune)
    def call(*args):
        subprocess.run([sys.executable, *map(str, args)], check=True)
    if a.stage == "prepare":
        if not a.dataset_root:
            ap.error("prepare requires --dataset-root")
        dataset = Path(a.dataset_root)
        base = dataset / "deepfake_in_the_wild" if (dataset / "deepfake_in_the_wild").is_dir() else dataset
        if not all((base / name).is_dir() for name in ("real_test", "fake_test")):
            ap.error("dataset root must contain real_test and fake_test")
        if any(list((base / name).glob("*.tar*")) for name in ("real_train", "fake_train")):
            ap.error("Use a dataset directory containing only the real_test and fake_test archives, as in this study.")
        manifest = Path(cfg["paths"]["metadata_dir"]) / "videos_manifest.csv"
        if not manifest.exists():
            call("-m", "src.build_manifest", "--config", a.config, "--wild_root", a.dataset_root)
        call("-m", "src.validate_splits", "--config", a.config)
        call("-m", "src.preprocess_faces", "--config", a.config)
        call("-m", "src.preprocess_faces", "--config", a.config, "--merge")
        return call("-m", "src.validate_splits", "--config", a.config, "--frames", "auto")
    if a.stage in ("evaluate", "post"):
        original = a.original or str(Path(cfg["paths"]["metadata_dir"]).parent)
        args = ["evaluation/analyze.py", "--original", original, "--out", a.results, "--bootstrap", a.bootstrap]
        if a.dino:
            args += ["--dino", a.dino]
        if a.verify_original:
            args += ["--verify-original"]
        call(*args)
        call("evaluation/tables.py", "--results", a.results, "--out", a.tables)
        return call("evaluation/plot.py", "--results", a.results, "--out", a.figures)
    from src.models import get_device
    device = get_device(a.device)
    {"smoke": stage_smoke, "lr": stage_lr, "final": stage_final}[a.stage](cfg, device, a.batch_size)


if __name__ == "__main__":
    main()
