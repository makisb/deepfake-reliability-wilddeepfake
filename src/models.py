# Model definitions (EfficientNet-B0, ViT-B/16, CLIP, DINOv3) and the full / LayerNorm adaptation strategies.
"""Model builders. Every model returns raw logits of shape [B, 2].

Checkpoints (fixed by the protocol)
  efficientnet_b0_full : torchvision EfficientNet_B0_Weights.IMAGENET1K_V1   (full fine-tuning)
  vit_b16_full         : torchvision ViT_B_16_Weights.IMAGENET1K_V1          (full fine-tuning)
  vit_b16_ln           : same torchvision weights, LayerNorm tuning
  clip_b16_ln          : openai/clip-vit-base-patch16 (vision tower only), LayerNorm tuning
  dinov3_b16_ln        : facebook/dinov3-vitb16-pretrain-lvd1689m (gated on HF: accept licence + login)
"""
from __future__ import annotations
import torch
import torch.nn as nn

from .common import MODEL_SPECS

CLIP_NAME = "openai/clip-vit-base-patch16"
DINOV3_NAME = "facebook/dinov3-vitb16-pretrain-lvd1689m"


# CLIP image encoder with a linear classification head (2 classes).
class CLIPClassifier(nn.Module):
    def __init__(self, name: str = CLIP_NAME):
        super().__init__()
        from transformers import CLIPVisionModel
        self.backbone = CLIPVisionModel.from_pretrained(name)
        self.head = nn.Linear(self.backbone.config.hidden_size, 2)

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).pooler_output)


# DINOv3 image encoder with a linear classification head (2 classes).
class DINOv3Classifier(nn.Module):
    def __init__(self, name: str = DINOV3_NAME):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(name)
        self.head = nn.Linear(self.backbone.config.hidden_size, 2)

    def forward(self, x):
        cls = self.backbone(pixel_values=x).last_hidden_state[:, 0]
        return self.head(cls)


def build_model(model_name: str):
    """Returns (model, head_module, mean, std)."""
    family, _ = MODEL_SPECS[model_name]
    if family == "efficientnet_b0":
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        w = EfficientNet_B0_Weights.IMAGENET1K_V1
        m = efficientnet_b0(weights=w)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 2)
        tf = w.transforms()
        return m, m.classifier[-1], tf.mean, tf.std
    if family == "vit_b16":
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        w = ViT_B_16_Weights.IMAGENET1K_V1
        m = vit_b_16(weights=w)
        m.heads.head = nn.Linear(m.heads.head.in_features, 2)
        tf = w.transforms()
        return m, m.heads.head, tf.mean, tf.std
    if family == "clip_b16":
        from transformers import CLIPImageProcessor
        proc = CLIPImageProcessor.from_pretrained(CLIP_NAME)
        m = CLIPClassifier()
        return m, m.head, proc.image_mean, proc.image_std
    if family == "dinov3_b16":
        from transformers import AutoImageProcessor
        proc = AutoImageProcessor.from_pretrained(DINOV3_NAME)
        m = DINOv3Classifier()
        return m, m.head, proc.image_mean, proc.image_std
    raise ValueError(model_name)


def apply_adaptation(model: nn.Module, head: nn.Module, adaptation: str) -> dict:
    """'full' -> everything trainable; 'ln' -> only LayerNorm params + classification head."""
    if adaptation == "full":
        for p in model.parameters():
            p.requires_grad = True
    elif adaptation == "ln":
        for p in model.parameters():
            p.requires_grad = False
        allowed = set()
        n_ln = 0
        for mod in model.modules():
            if isinstance(mod, nn.LayerNorm):
                n_ln += 1
                for p in mod.parameters(recurse=False):
                    p.requires_grad = True
                    allowed.add(id(p))
        for p in head.parameters():
            p.requires_grad = True
            allowed.add(id(p))
        assert n_ln > 0, "no nn.LayerNorm found - LN tuning would train only the head"
        # safety check: only LayerNorm parameters and the classification head may be trainable
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert id(p) in allowed, f"unexpected trainable parameter: {n}"
    else:
        raise ValueError(adaptation)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable < total or adaptation == "full"
    assert head.weight.requires_grad
    return dict(total_parameters=total, trainable_parameters=trainable,
                trainable_percentage=100.0 * trainable / total)


# Only trainable parameters are stored in checkpoints (small files for LayerNorm tuning).
def trainable_state_dict(model: nn.Module) -> dict:
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in names}


def get_device(arg: str = "auto"):
    if arg != "auto":
        if arg == "directml":
            import torch_directml
            return torch_directml.device()
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        return torch.device("cpu")
