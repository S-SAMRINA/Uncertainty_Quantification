"""Shared helpers: dataset registry + paths. Used by every script."""
import os

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))
REGISTRY = os.path.join(ROOT, "configs", "datasets.yaml")
YOLO_DATA = os.path.join(ROOT, "data", "yolo")   # converted datasets land here


def path(p):
    """Expand ${VARS} and ~, make relative paths relative to the project folder."""
    p = os.path.expanduser(os.path.expandvars(p or ""))
    return p if (not p or os.path.isabs(p)) else os.path.join(ROOT, p)


def load_dataset(name):
    with open(REGISTRY) as f:
        reg = yaml.safe_load(f)
    if name not in reg:
        raise KeyError(f"dataset '{name}' not in {REGISTRY}. Available: {list(reg)}")
    cfg = reg[name]
    cfg["image_root"] = path(cfg.get("image_root", ""))
    cfg["splits"] = {k: path(v) for k, v in cfg["splits"].items()}
    return cfg


def data_yaml(name):
    """YOLO data.yaml written by scripts/coco_to_yolo.py."""
    p = os.path.join(YOLO_DATA, name, "data.yaml")
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing - run: python scripts/coco_to_yolo.py --dataset {name}")
    return p
