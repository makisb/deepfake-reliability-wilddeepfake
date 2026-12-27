# Datasets, class weights and image transforms.
"""Frame dataset + transforms. Requires torch/torchvision."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .common import domain_mask


# Load the video-level and frame-level manifests.
def load_manifests(meta_dir: str):
    meta = Path(meta_dir)
    videos = pd.read_csv(meta / "videos_manifest.csv")
    frames = pd.read_csv(meta / "frames_manifest.csv")
    return videos, frames


def select_frames(videos: pd.DataFrame, frames: pd.DataFrame, domain: str, split: str) -> pd.DataFrame:
    """Frames of `domain` in partition `split`."""
    vids = videos[domain_mask(videos, domain) & (videos.split == split)]
    out = frames[frames.video_id.isin(set(vids.video_id))].copy()
    out["domain"] = domain
    return out.reset_index(drop=True)


def video_class_weights(df: pd.DataFrame) -> torch.Tensor:
    """w_c = N / (2 N_c), computed on *training videos* (not frames)."""
    v = df.drop_duplicates("video_id")
    n = len(v)
    counts = v.label.value_counts()
    return torch.tensor([n / (2 * counts[c]) for c in (0, 1)], dtype=torch.float32)


# Resize to size x size and normalize with the pretrained model's mean/std.
# Training adds horizontal flip, rotation (±10°) and mild colour jitter (hue is left unchanged).
def build_transforms(mean, std, size: int = 224, train: bool = False):
    norm = T.Normalize(mean=list(mean), std=list(std))
    if train:
        return T.Compose([T.Resize((size, size)), T.RandomHorizontalFlip(0.5),
                          T.RandomRotation(10),
                          T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.0),
                          T.ToTensor(), norm])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), norm])


# Frame-level dataset; returns (image tensor, label, row index).
class FrameDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r.crop_path).convert("RGB")
        return self.transform(img), int(r.label), i
