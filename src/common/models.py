from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

from .data import class_names

CLIP_ARCH, CLIP_WEIGHTS = "ViT-B-32", "openai"


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_resnet(arch: str = "resnet50", pretrained: bool = True, num_classes: int | None = None) -> nn.Module:
    """resnet50 (ImageNet weights) for fine-tuning, or resnet18 with pretrained=False for the baseline."""
    n = num_classes or len(class_names())
    weights = {"resnet50": tvm.ResNet50_Weights.IMAGENET1K_V2, "resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1}[arch]
    m = getattr(tvm, arch)(weights=weights if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m


def load_resnet(ckpt_path: str) -> nn.Module:
    """Load a checkpoint saved as {"arch": ..., "state_dict": ..., "classes": [...]}; eval mode, on get_device()."""
    ck = torch.load(ckpt_path, map_location="cpu")
    if ck.get("classes") and ck["classes"] != class_names():
        raise ValueError(f"checkpoint classes {ck['classes']} != classes.yaml {class_names()}")
    m = build_resnet(ck.get("arch", "resnet50"), pretrained=False, num_classes=len(ck.get("classes") or class_names()))
    m.load_state_dict(ck["state_dict"])
    return m.eval().to(get_device())


def load_clip():
    """(model, preprocess, tokenizer) for CLIP ViT-B/32 (OpenAI weights), eval mode, on get_device()."""
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(CLIP_ARCH, pretrained=CLIP_WEIGHTS)
    return model.eval().to(get_device()), preprocess, open_clip.get_tokenizer(CLIP_ARCH)
