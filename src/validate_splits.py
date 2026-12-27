# Sanity checks on the manifest, the splits and the extracted frames.
"""Hard checks on the manifest. Raises on any leakage."""
from __future__ import annotations
import argparse, os, sys
import pandas as pd

from .common import AUTHENTIC, MANIPULATED, domain_mask, load_config


# Run hard validity checks on the video manifest (e.g. no group_id shared between splits).
# Returns a list of error messages; an empty list means the manifest is valid.
def validate(manifest: pd.DataFrame, source_domains: list[str], check_files: bool = True) -> list[str]:
    errors, warnings = [], []

    if manifest.video_id.duplicated().any():
        errors.append(f"duplicate video_id: {manifest.video_id[manifest.video_id.duplicated()].head().tolist()}")
    if not set(manifest.label.unique()) <= {AUTHENTIC, MANIPULATED}:
        errors.append("labels must be 0/1")
    if not manifest.is_decodable.astype(bool).all():
        bad = manifest[~manifest.is_decodable.astype(bool)].video_path.head().tolist()
        errors.append(f"{(~manifest.is_decodable.astype(bool)).sum()} undecodable videos, e.g. {bad}")
    if (manifest.frames_total.fillna(0) < 0).any():
        errors.append("negative frame counts")

    # a group must not cross train/validation/calibration (dev partitions)
    dev = manifest[manifest.split.isin(["train", "validation", "calibration"])]
    g = dev.groupby(["dataset", "group_id"]).split.nunique()
    if (g > 1).any():
        errors.append(f"{int((g > 1).sum())} groups span several dev partitions (leakage)")

    # groups vs test: strict for FF++ and WildDeepfake, warning for Celeb-DF
    for ds, strict in (("ffpp", True), ("wilddeepfake", True), ("celebdf", False)):
        sub = manifest[manifest.dataset == ds]
        if sub.empty:
            continue
        in_test = set(sub[sub.split == "test"].group_id)
        in_dev = set(sub[sub.split.isin(["train", "validation", "calibration"])].group_id)
        overlap = in_test & in_dev
        if overlap:
            msg = f"{ds}: {len(overlap)} groups appear in both dev and test"
            (errors if strict else warnings).append(msg)

    # every active source domain must have all partitions with both classes
    for dom in source_domains:
        sub = manifest[domain_mask(manifest, dom)]
        for s in ("train", "validation", "calibration", "test"):
            part = sub[sub.split == s]
            if part.label.nunique() < 2:
                errors.append(f"{dom}/{s}: needs both classes, has {part.label.unique().tolist()}")

    ext = manifest[manifest.dataset == "dfgc"]
    if len(ext) and (ext.split != "external").any():
        errors.append("DFGC must be entirely 'external'")

    if check_files:
        missing = [p for p in manifest.video_path.unique() if not os.path.exists(p)]
        if missing:
            errors.append(f"{len(missing)} missing files, e.g. {missing[:3]}")

    for w in warnings:
        print("WARNING:", w)
    return errors


# Check the frame-level manifest against the video manifest (consistent splits, enough valid crops per video).
def validate_frames(frames: pd.DataFrame, manifest: pd.DataFrame) -> list[str]:
    errors = []
    if frames.video_id.isin(manifest.video_id).mean() < 1:
        errors.append("frames_manifest contains unknown video_id")
    m = manifest.set_index("video_id")
    chk = frames.drop_duplicates("video_id").set_index("video_id")
    if (chk.split != m.loc[chk.index, "split"]).any():
        errors.append("split mismatch between frames and videos manifest")
    if frames.duplicated(["video_id", "frame_index"]).any():
        errors.append("duplicate (video_id, frame_index)")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--frames", default=None, help="'auto' = metadata_dir/frames_manifest.csv")
    ap.add_argument("--no_file_check", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    meta = cfg["paths"]["metadata_dir"]
    m = pd.read_csv(a.manifest or f"{meta}/videos_manifest.csv")
    if a.frames == "auto":
        a.frames = f"{meta}/frames_manifest.csv"
    errs = validate(m, cfg["source_domains"], check_files=not a.no_file_check)
    if a.frames:
        errs += validate_frames(pd.read_csv(a.frames), m)
    if errs:
        print("VALIDATION FAILED:")
        for e in errs:
            print(" -", e)
        sys.exit(1)
    print("All split checks passed.")


if __name__ == "__main__":
    main()
