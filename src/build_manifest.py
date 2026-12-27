# Builds videos_manifest.csv and the group-aware splits (one group_id = one TAR archive for WildDeepfake).
"""Build metadata/videos_manifest.csv and the split files.

Supports xingjunm/WildDeepfake tar archives (auto-detecting uncompressed tar vs gzip via r:*)
as well as optional FF++, Celeb-DF v2, and DFGC 2022.
"""
from __future__ import annotations
import argparse, json, random, tarfile
from pathlib import Path
import cv2
import pandas as pd
from tqdm import tqdm

from .common import (AUTHENTIC, MANIPULATED, is_image_member, load_config,
                     norm_tar_prefix, safe_id, sha256_file, write_json)

FFPP_FAKES = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]
COLUMNS = ["dataset", "subset", "manipulation", "video_id", "source_video_id", "group_id",
           "video_path", "sequence_prefix", "label", "compression", "split",
           "is_decodable", "frames_total", "fps", "duration_seconds"]


def _tar_stem(p: Path) -> str:
    name = p.name
    for suf in (".tar.gz", ".tgz", ".tar"):
        if name.endswith(suf):
            return name[:-len(suf)]
    return p.stem


# Class-stratified, group-aware split: all sequences with the same group_id (one TAR archive)
# are assigned to the same partition. Groups are shuffled with `seed` and allocated greedily so that
# the share of *sequences* per partition approaches the target fractions.
def _assign_group_splits(rows: list[dict], seed: int, fracs: dict[str, float]) -> None:
    """Class-stratified, group-aware split assignment (in-place)."""
    rng = random.Random(seed)
    for lbl in (AUTHENTIC, MANIPULATED):
        groups: dict[str, list[dict]] = {}
        for r in rows:
            if r["label"] == lbl:
                groups.setdefault(r["group_id"], []).append(r)
        keys = sorted(groups)
        # shuffle the groups (TAR archives) with the split seed
        rng.shuffle(keys)
        total = sum(len(groups[k]) for k in keys)
        if total == 0:
            continue
        targets = {s: f * total for s, f in fracs.items()}
        counts = {s: 0 for s in fracs}
        for k in keys:
            empty = [s for s in fracs if counts[s] == 0]
            if empty:
                name = max(empty, key=lambda s: targets[s])
            else:
                name = max(fracs, key=lambda s: (targets[s] - counts[s]) / max(1.0, targets[s]))
            # every sequence of a group receives the same split name
            for r in groups[k]:
                r["split"] = name
            counts[name] += len(groups[k])


# -------------------------------------------------------------------- WildDeepfake
def build_wilddeepfake(root: Path, seed: int, min_valid: int = 5) -> list[dict]:
    base = root / "deepfake_in_the_wild"
    if not base.is_dir():
        base = root

    folders = [
        ("real_train", AUTHENTIC,   "original",  "dev"),
        ("fake_train", MANIPULATED, "wild_fake", "dev"),
        ("real_test",  AUTHENTIC,   "original",  "test"),
        ("fake_test",  MANIPULATED, "wild_fake", "test"),
    ]
    tar_jobs = []
    for folder, label, manip, role in folders:
        d = base / folder
        if d.is_dir():
            for p in sorted(d.glob("*.tar*")):
                tar_jobs.append((folder, label, manip, role, p))

    if not tar_jobs:
        raise FileNotFoundError(f"No WildDeepfake tar archives found under {base}")

    rows, skipped_short = [], 0
    for folder, label, manip, role, p in tqdm(tar_jobs, desc="scanning WildDeepfake tars"):
        stem = _tar_stem(p)
        seq_counts: dict[str, int] = {}
        with tarfile.open(p, "r:*") as tf:
            for m in tf:
                if is_image_member(m):
                    pref = norm_tar_prefix(m.name)
                    seq_counts[pref] = seq_counts.get(pref, 0) + 1
        for seq_idx, (pref, n_imgs) in enumerate(sorted(seq_counts.items())):
            # discard sequences with fewer than `min_valid` images
            if n_imgs < min_valid:
                skipped_short += 1
                continue
            rows.append(dict(
                dataset="wilddeepfake",
                subset=folder,
                manipulation=manip,
                video_id=safe_id(f"wild__{folder}__{stem}__s{seq_idx:04d}"),
                source_video_id=f"{folder}__{stem}",
                # group = TAR archive; sequences of one archive are never divided across partitions
                group_id=f"wild__{folder}__{stem}",
                video_path=str(p),
                sequence_prefix=pref,
                label=label,
                compression="as_provided",
                split=role,
                is_decodable=True,
                frames_total=int(n_imgs),
                fps=0.0,
                duration_seconds=0.0,
            ))

    dev_rows = [r for r in rows if r["split"] == "dev"]
    test_rows = [r for r in rows if r["split"] == "test"]
    has_both_dev = len({r["label"] for r in dev_rows}) == 2

    if has_both_dev and test_rows:
        print("  WildDeepfake: found train + test folders -> official test, 80/10/10 group split on train")
        _assign_group_splits(dev_rows, seed, {"train": 0.80, "validation": 0.10, "calibration": 0.10})
    else:
        print("  WildDeepfake: ONLY test folders found -> 60/10/10/20 group-aware split on available tars")
        _assign_group_splits(rows, seed, {"train": 0.60, "validation": 0.10, "calibration": 0.10, "test": 0.20})

    print(f"  WildDeepfake: {len(rows)} sequences kept ({skipped_short} skipped with <{min_valid} frames)")
    for s in ("train", "validation", "calibration", "test"):
        sub = [r for r in rows if r["split"] == s]
        fake = sum(r["label"] for r in sub)
        print(f"  WildDeepfake {s:<11}: {len(sub):5d} seqs ({len(sub)-fake} real / {fake} fake)")
    return rows


# ------------------------------------------------------------------ Optional legacy builders
def _read_pairs(path: Path) -> list[list[str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [[str(x) for x in e] if isinstance(e, (list, tuple)) else [str(e)] for e in data]


def make_ffpp_splits(official_dir: Path, out_dir: Path, seed: int) -> dict[str, list[list[str]]]:
    train = _read_pairs(official_dir / "train.json")
    val = _read_pairs(official_dir / "val.json")
    test = _read_pairs(official_dir / "test.json")
    val = val[:]
    random.Random(seed).shuffle(val)
    half = len(val) // 2
    splits = {"train": train, "validation": val[:half], "calibration": val[half:], "test": test}
    for name, pairs in splits.items():
        write_json(pairs, out_dir / "ffpp" / f"{name}.json")
    return splits


def build_ffpp(root: Path, splits: dict, compression: str) -> list[dict]:
    id_split, id_group = {}, {}
    for split, pairs in splits.items():
        for pair in pairs:
            g = "pair_" + "_".join(sorted(pair))
            for i in pair:
                if i in id_split:
                    raise ValueError(f"FF++ id {i} appears in several splits")
                id_split[i], id_group[i] = split, g
    rows = []
    orig_dir = root / "original_sequences" / "youtube" / compression / "videos"
    for p in sorted(orig_dir.glob("*.mp4")):
        i = p.stem
        if i not in id_split:
            continue
        rows.append(dict(dataset="ffpp", subset="original", manipulation="original",
                         video_id=safe_id(f"ffpp__original__{i}"), source_video_id=i,
                         group_id=id_group[i], video_path=str(p), sequence_prefix="",
                         label=AUTHENTIC, compression=compression, split=id_split[i]))
    for m in FFPP_FAKES:
        d = root / "manipulated_sequences" / m / compression / "videos"
        for p in sorted(d.glob("*.mp4")):
            a, _, b = p.stem.partition("_")
            if a not in id_split or b not in id_split:
                continue
            if id_split[a] != id_split[b]:
                raise ValueError(f"LEAKAGE: {p.name} mixes ids from {id_split[a]} and {id_split[b]}")
            rows.append(dict(dataset="ffpp", subset=m, manipulation=m,
                             video_id=safe_id(f"ffpp__{m}__{p.stem}"), source_video_id=a,
                             group_id=id_group[a], video_path=str(p), sequence_prefix="",
                             label=MANIPULATED, compression=compression, split=id_split[a]))
    return rows


def build_celebdf(root: Path, seed: int) -> list[dict]:
    test_list = set()
    with open(root / "List_of_testing_videos.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                test_list.add(parts[-1].replace("\\", "/"))
    rows = []
    for folder, manip, label in [("Celeb-real", "celeb_real", AUTHENTIC),
                                 ("YouTube-real", "youtube_real", AUTHENTIC),
                                 ("Celeb-synthesis", "celeb_synthesis", MANIPULATED)]:
        for p in sorted((root / folder).glob("*.mp4")):
            stem = p.stem
            group = stem.split("_")[0] if folder != "YouTube-real" else f"yt_{stem}"
            rel = f"{folder}/{p.name}"
            rows.append(dict(dataset="celebdf", subset=folder, manipulation=manip,
                             video_id=safe_id(f"celebdf__{folder}__{stem}"),
                             source_video_id=group, group_id=group, video_path=str(p),
                             sequence_prefix="", label=label, compression="as_provided",
                             split="test" if rel in test_list else "dev"))
    dev_rows = [r for r in rows if r["split"] == "dev"]
    _assign_group_splits(dev_rows, seed, {"train": 0.80, "validation": 0.10, "calibration": 0.10})
    return rows


def build_dfgc(csv_path: Path, root: Path | None) -> list[dict]:
    df = pd.read_csv(csv_path)
    rows = []
    for i, r in df.iterrows():
        p = Path(r["video_path"])
        if root is not None and not p.is_absolute():
            p = root / p
        rows.append(dict(dataset="dfgc", subset="dfgc", manipulation=str(r.get("manipulation", "dfgc")),
                         video_id=safe_id(f"dfgc__{p.stem}__{i}"), source_video_id=p.stem,
                         group_id=f"dfgc_{p.stem}_{i}", video_path=str(p), sequence_prefix="",
                         label=int(r["label"]), compression="multiple", split="external"))
    return rows


def probe_videos(rows: list[dict]) -> None:
    for r in tqdm(rows, desc="probing videos"):
        if r.get("is_decodable") is not None:
            continue
        ok, n, fps = False, 0, 0.0
        if Path(r["video_path"]).exists():
            cap = cv2.VideoCapture(r["video_path"])
            if cap.isOpened():
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(cap.get(cv2.CAP_PROP_FPS))
                ok = n > 0 and fps > 0
            cap.release()
        r.update(is_decodable=ok, frames_total=n, fps=fps,
                 duration_seconds=(n / fps) if ok else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--wild_root", default=None, help="Root of xingjunm/WildDeepfake")
    ap.add_argument("--ffpp_root", default=None)
    ap.add_argument("--ffpp_official_splits", default=None)
    ap.add_argument("--compression", default="c23")
    ap.add_argument("--celeb_root", default=None)
    ap.add_argument("--dfgc_csv", default=None)
    ap.add_argument("--dfgc_root", default=None)
    ap.add_argument("--skip_probe", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["data"]["split_seed"]
    min_valid = cfg["data"]["minimum_valid_frames"]
    splits_dir = Path(cfg["paths"]["splits_dir"])
    meta_dir = Path(cfg["paths"]["metadata_dir"])
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.wild_root:
        rows += build_wilddeepfake(Path(args.wild_root), seed, min_valid=min_valid)
    if args.ffpp_root:
        ffpp_splits = make_ffpp_splits(Path(args.ffpp_official_splits), splits_dir, seed)
        rows += build_ffpp(Path(args.ffpp_root), ffpp_splits, args.compression)
    if args.celeb_root:
        rows += build_celebdf(Path(args.celeb_root), seed)
    if args.dfgc_csv:
        rows += build_dfgc(Path(args.dfgc_csv), Path(args.dfgc_root) if args.dfgc_root else None)

    if not rows:
        raise ValueError("Provide at least one dataset (e.g. --wild_root /content/data/wilddeepfake)")

    if args.skip_probe:
        for r in rows:
            r.setdefault("is_decodable", True)
            r.setdefault("frames_total", 0)
            r.setdefault("fps", 0.0)
            r.setdefault("duration_seconds", 0.0)
    else:
        probe_videos(rows)

    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(meta_dir / "videos_manifest.csv", index=False)

    for ds in sorted(df.dataset.unique()):
        if ds == "ffpp":
            continue
        sub = df[df.dataset == ds]
        (splits_dir / ds).mkdir(parents=True, exist_ok=True)
        for s in sorted(sub.split.unique()):
            sub[sub.split == s][["video_path", "sequence_prefix", "label", "source_video_id", "group_id", "split"]] \
                .to_csv(splits_dir / ds / f"{s}.csv", index=False)

    hashes = {str(p): sha256_file(p) for p in sorted(splits_dir.rglob("*")) if p.is_file()
              and p.name != "split_hashes.json"}
    write_json(hashes, splits_dir / "split_hashes.json")
    print(f"Wrote {meta_dir / 'videos_manifest.csv'} ({len(df)} sequences/videos)")
    print(df.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
