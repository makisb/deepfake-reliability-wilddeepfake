# Frame sampling of pre-extracted facial crops.
"""Sample pre-extracted WildDeepfake facial frames and merge frame manifests."""
from __future__ import annotations
import argparse, json, os, tarfile
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .common import is_image_member, load_config, norm_tar_prefix


# `n` equally spaced frame indices in [0, total_frames-1].
# If a sequence has fewer than `n` frames the indices repeat; duplicates are collapsed later, so fewer crops are kept.
def sample_indices(total_frames: int, n: int) -> np.ndarray:
    return np.linspace(0, max(total_frames - 1, 0), num=n, dtype=int)


# Sort key that orders numeric file names numerically (2.jpg before 10.jpg).
def _natural_key(member_name: str):
    base = member_name.replace("\\", "/").rsplit("/", 1)[-1]
    stem = os.path.splitext(base)[0]
    return (0, int(stem), base) if stem.isdigit() else (1, 0, base)


def _save_crop(bgr, idx: int, vdir: Path) -> dict:
    h, w = bgr.shape[:2]
    path = vdir / f"{idx:06d}.jpg"
    cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dict(frame_index=idx, timestamp=0.0, crop_path=str(path), face_confidence=1.0,
                bbox_x1=0, bbox_y1=0, bbox_x2=w, bbox_y2=h)


# Extract the sampled crops of all pending sequences of one TAR in a single pass over the archive.
# A frames.json file is written per sequence, which makes the step resumable.
def process_wilddeepfake_tar(tar_path: str, seq_rows: list[dict],
                             out_root: Path, n_frames: int) -> None:
    """Single-pass extraction of all pending sequences inside one WildDeepfake tar archive."""
    pending = {}
    for row in seq_rows:
        vdir = out_root / row["dataset"] / row["video_id"]
        if not (vdir / "frames.json").exists():
            pref = "" if pd.isna(row["sequence_prefix"]) else str(row["sequence_prefix"])
            pending[pref] = (row, vdir)
    if not pending:
        return

    with tarfile.open(tar_path, "r:*") as tf:
        by_pref: dict[str, list[tarfile.TarInfo]] = {}
        for m in tf:
            if is_image_member(m):
                pref = norm_tar_prefix(m.name)
                if pref in pending:
                    by_pref.setdefault(pref, []).append(m)

        for pref, (row, vdir) in pending.items():
            vdir.mkdir(parents=True, exist_ok=True)
            members = sorted(by_pref.get(pref, []), key=lambda m: _natural_key(m.name))
            wanted = set(int(i) for i in sample_indices(len(members), n_frames))
            records = []
            for idx, m in enumerate(members):
                if idx not in wanted:
                    continue
                fobj = tf.extractfile(m)
                if fobj is None:
                    continue
                buf = np.frombuffer(fobj.read(), dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                records.append(_save_crop(bgr, idx, vdir))
            (vdir / "frames.json").write_text(json.dumps(records))


def run_extraction(cfg, manifest_path, shard, nshards):
    out_root = Path(cfg["paths"]["faces_dir"])
    n_frames = cfg["data"]["frames_per_video"]
    m = pd.read_csv(manifest_path)
    if not m.dataset.eq("wilddeepfake").all():
        raise ValueError("Expected WildDeepfake sequences only.")
    m = m[m.is_decodable.astype(bool)].reset_index(drop=True)
    tar_paths = sorted(m.video_path.unique())[shard::nshards]
    grouped = {tp: grp.to_dict("records") for tp, grp in m.groupby("video_path")}
    for tp in tqdm(tar_paths, desc=f"wilddeepfake tars shard {shard}/{nshards}"):
        process_wilddeepfake_tar(tp, grouped[tp], out_root, n_frames)


# Merge the per-sequence frames.json files into frames_manifest.csv and apply the
# minimum-number-of-valid-crops rule to the video manifest.
def merge(cfg, manifest_path):
    out_root = Path(cfg["paths"]["faces_dir"])
    meta_dir = Path(cfg["paths"]["metadata_dir"])
    min_valid = cfg["data"]["minimum_valid_frames"]
    m = pd.read_csv(manifest_path)
    rows, n_valid = [], {}
    for r in tqdm(m.to_dict("records"), desc="merging"):
        f = out_root / r["dataset"] / r["video_id"] / "frames.json"
        recs = json.loads(f.read_text()) if f.exists() else []
        n_valid[r["video_id"]] = len(recs)
        if len(recs) < min_valid:
            continue
        for rec in recs:
            rows.append(dict(dataset=r["dataset"], subset=r["subset"], manipulation=r["manipulation"],
                             video_id=r["video_id"], source_video_id=r["source_video_id"],
                             label=r["label"], split=r["split"], **rec))
    frames = pd.DataFrame(rows)
    frames.to_csv(meta_dir / "frames_manifest.csv", index=False)
    m["n_valid_frames"] = m.video_id.map(n_valid).fillna(0).astype(int)
    m["accepted"] = m.n_valid_frames >= min_valid
    m.to_csv(manifest_path.with_name("videos_manifest_with_counts.csv"), index=False)
    print(f"{len(frames)} crops from {frames.video_id.nunique()} / {len(m)} videos "
          f"({(~m.accepted).sum()} videos rejected: <{min_valid} valid crops)")
    print(m.groupby(["dataset", "split", "label"]).accepted.agg(["sum", "count"]))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--shard", default="0/1", help="i/N")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    manifest_path = Path(cfg["paths"]["metadata_dir"]) / "videos_manifest.csv"
    if a.merge:
        merge(cfg, manifest_path)
    else:
        i, n = map(int, a.shard.split("/"))
        run_extraction(cfg, manifest_path, i, n)


if __name__ == "__main__":
    main()
