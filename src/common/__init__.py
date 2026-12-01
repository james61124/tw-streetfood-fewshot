"""Shared interface for all work lines. Signatures are frozen (see PLAN.md 介面與交接); internals may change."""
from .data import class_names, load_split, split_table
from .models import get_device, build_resnet, load_resnet, load_clip
from .clip_utils import encode_images, encode_texts
from .results import save_result, collect_results
