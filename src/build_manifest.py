# Builds videos_manifest.csv and the group-aware splits (one group_id = one TAR archive for WildDeepfake).
"""Build the WildDeepfake manifest and archive-disjoint partitions."""
from __future__ import annotations
import argparse, random, tarfile
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from .common import (AUTHENTIC, MANIPULATED, is_image_member, load_config,
                     norm_tar_prefix, safe_id, sha256_file, write_json)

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

    if any(list((base / name).glob("*.tar*")) for name in ("real_train", "fake_train")):
        raise ValueError("Use only the original real_test and fake_test archives.")
    folders = [("real_test", AUTHENTIC, "original"),
               ("fake_test", MANIPULATED, "wild_fake")]
    tar_jobs = []
    for folder, label, manip in folders:
        files = sorted((base / folder).glob("*.tar*"))
        if not files:
            raise FileNotFoundError(f"No TAR archives in {base / folder}")
        tar_jobs.extend((folder, label, manip, p) for p in files)

    rows, skipped_short = [], 0
    for folder, label, manip, p in tqdm(tar_jobs, desc="scanning WildDeepfake tars"):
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
                split="test",
                is_decodable=True,
                frames_total=int(n_imgs),
                fps=0.0,
                duration_seconds=0.0,
            ))

    _assign_group_splits(rows, seed, {"train": 0.60, "validation": 0.10, "calibration": 0.10, "test": 0.20})

    print(f"  WildDeepfake: {len(rows)} sequences kept ({skipped_short} skipped with <{min_valid} frames)")
    for s in ("train", "validation", "calibration", "test"):
        sub = [r for r in rows if r["split"] == s]
        fake = sum(r["label"] for r in sub)
        print(f"  WildDeepfake {s:<11}: {len(sub):5d} seqs ({len(sub)-fake} real / {fake} fake)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--wild_root", required=True, help="Root of xingjunm/WildDeepfake")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = cfg["data"]["split_seed"]
    min_valid = cfg["data"]["minimum_valid_frames"]
    splits_dir = Path(cfg["paths"]["splits_dir"])
    meta_dir = Path(cfg["paths"]["metadata_dir"])
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows = build_wilddeepfake(Path(args.wild_root), seed, min_valid=min_valid)
    if not rows:
        raise ValueError("No valid facial sequences found.")

    df = pd.DataFrame(rows)[COLUMNS]
    df.to_csv(meta_dir / "videos_manifest.csv", index=False)

    (splits_dir / "wilddeepfake").mkdir(parents=True, exist_ok=True)
    for split in sorted(df.split.unique()):
        df[df.split == split][["video_path", "sequence_prefix", "label", "source_video_id", "group_id", "split"]] \
            .to_csv(splits_dir / "wilddeepfake" / f"{split}.csv", index=False)

    hashes = {str(p): sha256_file(p) for p in sorted(splits_dir.rglob("*")) if p.is_file()
              and p.name != "split_hashes.json"}
    write_json(hashes, splits_dir / "split_hashes.json")
    print(f"Wrote {meta_dir / 'videos_manifest.csv'} ({len(df)} sequences/videos)")
    print(df.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
