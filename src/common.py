# Shared constants and helpers: config loading, seeding, tar/image utilities, domain selection.
"""Shared constants and helpers."""
from __future__ import annotations
import hashlib, json, os, random
from pathlib import Path
import numpy as np
import yaml

AUTHENTIC = 0
MANIPULATED = 1

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Experimental "domains" = views over the physical-video manifest.
DOMAINS = {
    "ffpp_mixed": dict(
        dataset="ffpp",
        manipulations=["original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]),
    "ffpp_faceshifter": dict(
        dataset="ffpp",
        manipulations=["original", "FaceShifter"]),
    "celebdf": dict(dataset="celebdf", manipulations=None),
    "dfgc": dict(dataset="dfgc", manipulations=None),
    "wilddeepfake": dict(dataset="wilddeepfake", manipulations=None),
}

MODEL_SPECS = {
    # name: (family, adaptation)
    "efficientnet_b0_full": ("efficientnet_b0", "full"),
    "vit_b16_full":         ("vit_b16",         "full"),
    "vit_b16_ln":           ("vit_b16",         "ln"),
    "clip_b16_ln":          ("clip_b16",        "ln"),
    "dinov3_b16_ln":        ("dinov3_b16",      "ln"),
}


def load_config(path: str = "configs/experiment.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Seed Python, NumPy and PyTorch (CPU and all GPUs) for reproducibility.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# SHA-256 digest of a file, read in 1 MiB chunks.
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Replace every character other than letters, digits, '-', '_' and '.' with '_' (safe folder / file name).
def safe_id(s: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in s)


def norm_tar_prefix(member_name: str) -> str:
    """Normalized directory prefix inside a tar archive (identifies a sequence)."""
    norm = member_name.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm.rsplit("/", 1)[0] if "/" in norm else ""


def is_image_member(member) -> bool:
    if not member.isfile():
        return False
    base = member.name.replace("\\", "/").rsplit("/", 1)[-1]
    if base.startswith("."):
        return False
    return os.path.splitext(base)[1].lower() in IMG_EXTS


# Boolean mask of the manifest rows that belong to `domain` (dataset and, if specified, manipulation types).
def domain_mask(manifest, domain: str):
    spec = DOMAINS[domain]
    m = manifest["dataset"] == spec["dataset"]
    if spec["manipulations"] is not None:
        m &= manifest["manipulation"].isin(spec["manipulations"])
    return m


def target_split(domain: str, split: str = "test") -> str:
    """Split used when a domain is the *evaluation target*."""
    return "external" if domain == "dfgc" else split


def write_json(obj, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
