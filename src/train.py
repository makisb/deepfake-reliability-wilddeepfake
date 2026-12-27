# Training, checkpoint selection, and export of frame-level logits.
"""Train one (source_domain, model, seed, lr) configuration and export raw logits.

  python -m src.train --source wilddeepfake --model clip_b16_ln --seed 42 --lr 3e-4
"""
from __future__ import annotations
import argparse, json, math, platform, shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from .common import MODEL_SPECS, load_config, set_seed, target_split, write_json
from .data import (FrameDataset, build_transforms, load_manifests, select_frames,
                   video_class_weights)
from .models import apply_adaptation, build_model, get_device, trainable_state_dict


# Keep a random subset of `n_videos` videos (used by the smoke test).
def subsample_videos(df: pd.DataFrame, n_videos: int, seed: int = 0) -> pd.DataFrame:
    """Smoke-test helper: n_videos/2 videos per class, deterministic."""
    keep = []
    for c in (0, 1):
        ids = sorted(df[df.label == c].video_id.unique())
        rng = np.random.RandomState(seed)
        rng.shuffle(ids)
        keep += ids[: max(1, n_videos // 2)]
    return df[df.video_id.isin(set(keep))].reset_index(drop=True)


# Frame-level logits [N, 2] for every row of `df` (inference mode, optional fp16 autocast).
@torch.no_grad()
def predict_logits(model, df, transform, device, batch_size=32, num_workers=0, amp=False) -> np.ndarray:
    ds = FrameDataset(df, transform)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    out = []
    for x, _, _ in tqdm(dl, leave=False, desc="inference"):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            z = model(x.to(device))
        out.append(z.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))


# Video-level AUROC and balanced accuracy: frame logits are turned into z = logit_1 - logit_0
# and averaged per video (the video label is taken from its first frame).
def video_level_metrics(df: pd.DataFrame, logits: np.ndarray) -> tuple[float, float]:
    t = pd.DataFrame({"video_id": df.video_id.values, "label": df.label.values,
                      "z": logits[:, 1] - logits[:, 0]})
    v = t.groupby("video_id").agg(label=("label", "first"), z=("z", "mean"))
    auc = roc_auc_score(v.label, v.z) if v.label.nunique() == 2 else float("nan")
    bacc = balanced_accuracy_score(v.label, (v.z >= 0).astype(int))
    return float(auc), float(bacc)


# Run the model on `df` and save frame-level logits together with metadata (model, seed, split, ...).
def export_frames_csv(model, df, transform, device, path, meta: dict, **kw):
    z = predict_logits(model, df, transform, device, **kw)
    out = pd.DataFrame({**{k: v for k, v in meta.items()},
                        "video_id": df.video_id.values, "frame_index": df.frame_index.values,
                        "label": df.label.values, "logit_0": z[:, 0], "logit_1": z[:, 1],
                        "predicted_class": z.argmax(1)})
    out.to_csv(path, index=False)


# Export frame-level logits for validation, calibration and each evaluation target (in-domain test, external sets).
def export_all(cfg, run_dir: Path, source: str, model_name: str, seed: int, model, tf_eval,
               device, videos, frames, smoke_n: int | None, num_workers: int, amp: bool = False):
    """validation / calibration / in-domain test / external test logits."""
    def sub(df):
        return subsample_videos(df, smoke_n) if smoke_n else df
    base = dict(source_domain=source, model=model_name, seed=seed)
    for split in ("validation", "calibration"):
        df = sub(select_frames(videos, frames, source, split))
        export_frames_csv(model, df, tf_eval, device, run_dir / f"{split}_frames.csv",
                          dict(base, target_dataset=source, split=split), num_workers=num_workers, amp=amp)
    targets = [source] + cfg["external_targets"][source]
    for tgt in targets:
        df = sub(select_frames(videos, frames, tgt, target_split(tgt)))
        export_frames_csv(model, df, tf_eval, device, run_dir / f"test_{tgt}_frames.csv",
                          dict(base, target_dataset=tgt, split="test"), num_workers=num_workers, amp=amp)


# Restore the best checkpoint saved during training.
def load_best(model, run_dir: Path):
    sd = torch.load(run_dir / "best_model.pth", map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:3]}"
    return model


# Collect software / hardware information for reproducibility.
def env_info(device) -> dict:
    import importlib
    info = dict(python=sys.version, platform=platform.platform(), device=str(device),
                torch=torch.__version__)
    for m in ("torchvision", "transformers", "numpy", "pandas", "sklearn"):
        try:
            info[m] = importlib.import_module(m).__version__
        except Exception:
            pass
    return info


# Train one configuration (source domain, model, seed, learning rate): AdamW with class-weighted
# cross-entropy, linear warm-up + cosine decay, early stopping on video-level validation AUROC.
# The best checkpoint is reloaded afterwards and the logits are exported.
def run(cfg, source: str, model_name: str, seed: int, lr: float, run_dir: Path,
        device, export: bool = True, smoke_n: int | None = None, max_epochs: int | None = None,
        batch_size: int = 16, resume_skip: bool = True, amp: bool | None = None) -> dict:
    run_dir = Path(run_dir)
    if resume_skip and (run_dir / "summary.json").exists():
        print(f"[skip] {run_dir} already done")
        return json.loads((run_dir / "summary.json").read_text())
    run_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg["training"]
    eff_bs = tcfg["effective_batch_size"]
    assert eff_bs % batch_size == 0, "batch_size must divide effective_batch_size"
    accum = eff_bs // batch_size
    epochs = max_epochs or tcfg["max_epochs"]
    nw = tcfg["num_workers"]
    if amp is None:
        amp = bool(tcfg.get("amp", False))
    amp = amp and getattr(device, "type", "") == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    set_seed(seed)

    family, adaptation = MODEL_SPECS[model_name]
    model, head, mean, std = build_model(model_name)
    stats = apply_adaptation(model, head, adaptation)
    print(f"{model_name}: trainable {stats['trainable_parameters']:,} / {stats['total_parameters']:,} "
          f"({stats['trainable_percentage']:.3f}%)")
    model.to(device)

    size = cfg["data"]["image_size"]
    tf_train = build_transforms(mean, std, size, train=True)
    tf_eval = build_transforms(mean, std, size, train=False)

    videos, frames = load_manifests(cfg["paths"]["metadata_dir"])
    sub = (lambda d: subsample_videos(d, smoke_n)) if smoke_n else (lambda d: d)
    df_train = sub(select_frames(videos, frames, source, "train"))
    df_val = sub(select_frames(videos, frames, source, "validation"))
    class_w = video_class_weights(df_train).to(device)
    print("class weights (from training videos):", class_w.tolist())

    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(FrameDataset(df_train, tf_train), batch_size=batch_size, shuffle=True,
                    num_workers=nw, generator=g, drop_last=False)

    # optimise only parameters that require gradients (all for 'full', LayerNorm + head for 'ln')
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=tcfg["weight_decay"])
    steps_per_epoch = math.ceil(len(dl) / accum)
    total_steps = steps_per_epoch * epochs
    warm = max(1, int(tcfg["warmup_fraction"] * total_steps))

    # linear warm-up, then cosine decay to zero
    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        prog = (step - warm) / max(1, total_steps - warm)
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    # class weights come from the training *videos*, not from frames
    loss_fn = nn.CrossEntropyLoss(weight=class_w)

    cfg_out = dict(model=dict(name=model_name, family=family, adaptation=adaptation, **stats),
                   data=dict(source_domain=source, **cfg["data"]),
                   training=dict(seed=seed, learning_rate=lr, batch_size=batch_size, amp=amp,
                                 effective_batch_size=eff_bs, max_epochs=epochs,
                                 patience=tcfg["patience"], weight_decay=tcfg["weight_decay"],
                                 smoke_videos=smoke_n))
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg_out, sort_keys=False))
    write_json(env_info(device), run_dir / "environment.json")
    sp = Path(cfg["paths"]["splits_dir"]) / "split_hashes.json"
    if sp.exists():
        shutil.copy(sp, run_dir / "split_hashes.json")

    history, best = [], dict(auc=-1.0, loss=float("inf"), epoch=-1)
    bad_epochs, t0 = 0, time.time()
    for epoch in range(epochs):
        model.train()
        run_loss, n_seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y, _) in enumerate(tqdm(dl, desc=f"epoch {epoch + 1}/{epochs}", leave=False)):
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss / accum).backward()
            run_loss += loss.item() * len(y)
            n_seen += len(y)
            if (i + 1) % accum == 0 or (i + 1) == len(dl):
                scaler.unscale_(opt)
                # gradient clipping after unscaling the AMP gradients
                torch.nn.utils.clip_grad_norm_(params, tcfg["grad_clip"])
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)

        z = predict_logits(model, df_val, tf_eval, device, batch_size=32, num_workers=0, amp=amp)
        val_loss = float(nn.functional.cross_entropy(
            torch.tensor(z, dtype=torch.float32),
            torch.tensor(df_val.label.values, dtype=torch.long),
            weight=class_w.detach().cpu()).item())
        auc, bacc = video_level_metrics(df_val, z)
        history.append(dict(epoch=epoch + 1, train_loss=run_loss / max(1, n_seen),
                            validation_loss=val_loss, validation_auroc=auc,
                            validation_balanced_accuracy=bacc, learning_rate=sched.get_last_lr()[0],
                            elapsed_seconds=time.time() - t0))
        pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
        print(f"  ep{epoch + 1}: train {history[-1]['train_loss']:.4f} | val loss {val_loss:.4f} "
              f"AUROC {auc:.4f} bAcc {bacc:.4f}")

        # checkpoint selection: highest validation AUROC; ties (within 1e-6) are broken by lower validation loss
        improved = (auc > best["auc"] + 1e-6) or (abs(auc - best["auc"]) <= 1e-6 and val_loss < best["loss"])
        if improved:
            best = dict(auc=auc, loss=val_loss, epoch=epoch + 1)
            torch.save(trainable_state_dict(model), run_dir / "best_model.pth")
            bad_epochs = 0
        else:
            bad_epochs += 1
            # early stopping after `patience` epochs without improvement
            if bad_epochs >= tcfg["patience"]:
                print("  early stopping")
                break

    summary = dict(best_epoch=best["epoch"], best_val_auroc=best["auc"], best_val_loss=best["loss"],
                   lr=lr, seed=seed, source=source, model=model_name,
                   epochs_run=len(history), seconds=time.time() - t0)
    if export:
        load_best(model, run_dir)
        export_all(cfg, run_dir, source, model_name, seed, model, tf_eval, device,
                   videos, frames, smoke_n, nw, amp)
    write_json(summary, run_dir / "summary.json")
    return summary


# Re-export logits from a saved checkpoint without retraining.
def export_existing(cfg, run_dir: Path, source: str, model_name: str, seed: int, device,
                    smoke_n: int | None = None):
    """Export logits from an already-trained run (used when a pilot run is reused as final)."""
    model, head, mean, std = build_model(model_name)
    apply_adaptation(model, head, MODEL_SPECS[model_name][1])
    load_best(model, run_dir)
    model.to(device)
    tf_eval = build_transforms(mean, std, cfg["data"]["image_size"], train=False)
    videos, frames = load_manifests(cfg["paths"]["metadata_dir"])
    amp = bool(cfg["training"].get("amp", False)) and getattr(device, "type", "") == "cuda"
    export_all(cfg, run_dir, source, model_name, seed, model, tf_eval, device, videos, frames,
               smoke_n, cfg["training"]["num_workers"], amp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--source", required=True)
    ap.add_argument("--model", required=True, choices=list(MODEL_SPECS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu | directml")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--smoke", type=int, default=None, help="use only N videos per split")
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--no_export", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(a.out_dir or f"{cfg['paths']['outputs_dir']}/{a.source}/{a.model}/seed_{a.seed}")
    run(cfg, a.source, a.model, a.seed, a.lr, out, get_device(a.device), export=not a.no_export,
        smoke_n=a.smoke, max_epochs=a.max_epochs, batch_size=a.batch_size)


if __name__ == "__main__":
    main()
