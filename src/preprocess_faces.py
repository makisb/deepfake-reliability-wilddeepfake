# Frame sampling and face cropping (WildDeepfake images are already face crops, so no detector is used).
"""Step 1: extract up to 20 equispaced face crops per video/sequence.
  - WildDeepfake: streams directly from tar archives (r:*); images are already face crops
    (optional MTCNN via data.wilddeepfake_run_mtcnn: true).
  - MP4 datasets: sequential OpenCV read + MTCNN largest-face crop.
Step 2 (--merge): build metadata/frames_manifest.csv and apply the >=5 valid crops rule.
"""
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


# Enlarge a face box around its centre by `margin` (fraction of its size), clipped to the image.
def expand_box(box, margin: float, w: int, h: int):
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = x1 + bw / 2, y1 + bh / 2
    bw, bh = bw * (1 + margin), bh * (1 + margin)
    nx1, ny1 = max(0, int(round(cx - bw / 2))), max(0, int(round(cy - bh / 2)))
    nx2, ny2 = min(w, int(round(cx + bw / 2))), min(h, int(round(cy + bh / 2)))
    return nx1, ny1, nx2, ny2


def make_mtcnn(cfg: dict):
    from facenet_pytorch import MTCNN
    m = cfg["data"]["mtcnn"]
    return MTCNN(keep_all=True, select_largest=False, min_face_size=m["min_face_size"],
                 thresholds=m["thresholds"], device=m.get("device", "cpu"))


# Save one face crop. With a detector (MTCNN) the largest detected face is cropped; without one
# (WildDeepfake: images are already face crops) the whole image is stored.
def _save_crop(bgr, idx: int, vdir: Path, detector, margin: float, fps: float = 0.0) -> dict | None:
    h, w = bgr.shape[:2]
    if detector is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        boxes, probs = detector.detect(rgb)
        if boxes is None or len(boxes) == 0:
            return None
        areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
        k = int(np.argmax(areas))
        x1, y1, x2, y2 = expand_box(boxes[k], margin, w, h)
        if x2 - x1 <= 2 or y2 - y1 <= 2:
            return None
        crop = bgr[y1:y2, x1:x2]
        conf = float(probs[k])
    else:
        x1, y1, x2, y2 = 0, 0, w, h
        crop = bgr
        conf = 1.0
    path = vdir / f"{idx:06d}.jpg"
    cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return dict(frame_index=idx, timestamp=(idx / fps) if fps else 0.0,
                crop_path=str(path), face_confidence=conf,
                bbox_x1=x1, bbox_y1=y1, bbox_x2=x2, bbox_y2=y2)


# Extract the sampled crops of all pending sequences of one TAR in a single pass over the archive.
# A frames.json file is written per sequence, which makes the step resumable.
def process_wilddeepfake_tar(tar_path: str, seq_rows: list[dict], detector,
                             out_root: Path, n_frames: int, margin: float) -> None:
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
                rec = _save_crop(bgr, idx, vdir, detector, margin)
                if rec is not None:
                    records.append(rec)
            (vdir / "frames.json").write_text(json.dumps(records))


# Frame sampling and face cropping for one video file (used by the MP4-based datasets, not by WildDeepfake).
def process_video(row: dict, detector, out_root: Path, n_frames: int, margin: float) -> list[dict]:
    vdir = out_root / row["dataset"] / row["video_id"]
    done = vdir / "frames.json"
    if done.exists():
        return json.loads(done.read_text())

    cap = cv2.VideoCapture(row["video_path"])
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    wanted = set(int(i) for i in sample_indices(total, n_frames))
    last = max(wanted) if wanted else -1
    vdir.mkdir(parents=True, exist_ok=True)

    records, idx = [], 0
    while idx <= last:
        ok, bgr = cap.read()
        if not ok:
            break
        if idx in wanted:
            rec = _save_crop(bgr, idx, vdir, detector, margin, fps=fps)
            if rec is not None:
                records.append(rec)
        idx += 1
    cap.release()
    done.write_text(json.dumps(records))
    return records


def run_extraction(cfg, manifest_path, shard, nshards):
    out_root = Path(cfg["paths"]["faces_dir"])
    n_frames = cfg["data"]["frames_per_video"]
    margin = cfg["data"]["crop_margin"]
    m = pd.read_csv(manifest_path)
    m = m[m.is_decodable.astype(bool)].reset_index(drop=True)

    wild_df = m[m.dataset == "wilddeepfake"]
    mp4_df = m[m.dataset != "wilddeepfake"]

    if not wild_df.empty:
        use_mtcnn = bool(cfg["data"].get("wilddeepfake_run_mtcnn", False))
        wild_det = make_mtcnn(cfg) if use_mtcnn else None
        tar_paths = sorted(wild_df.video_path.unique())[shard::nshards]
        grouped = {tp: grp.to_dict("records") for tp, grp in wild_df.groupby("video_path")}
        for tp in tqdm(tar_paths, desc=f"wilddeepfake tars shard {shard}/{nshards}"):
            process_wilddeepfake_tar(tp, grouped[tp], wild_det, out_root, n_frames, margin)

    if not mp4_df.empty:
        mp4_det = make_mtcnn(cfg)
        for row in tqdm(mp4_df.iloc[shard::nshards].to_dict("records"), desc=f"videos shard {shard}/{nshards}"):
            process_video(row, mp4_det, out_root, n_frames, margin)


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
