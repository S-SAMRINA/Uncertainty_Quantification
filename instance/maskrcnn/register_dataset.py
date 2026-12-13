"""
Register any COCO-format dataset from configs/datasets.yaml with Detectron2.

    from register_dataset import register
    info = register("bupst20")
    info["train"], info["val"], info["test"]   # -> Detectron2 dataset names, e.g. "bupst20_train"
    info["classes"]                            # -> list of class names
"""
import os

import yaml
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = os.path.join(ROOT, "configs", "datasets.yaml")


def _path(p):
    """Expand ${VARS} and ~, make relative paths relative to the project folder."""
    p = os.path.expanduser(os.path.expandvars(p or ""))
    return p if (not p or os.path.isabs(p)) else os.path.join(ROOT, p)


def load_config(name, config_file=DEFAULT_CONFIG):
    with open(config_file) as f:
        all_cfg = yaml.safe_load(f)
    if name not in all_cfg:
        raise KeyError(f"dataset '{name}' not in {config_file}. Available: {list(all_cfg)}")
    return all_cfg[name]


def register(name, config_file=DEFAULT_CONFIG):
    cfg = load_config(name, config_file)
    classes = list(cfg["classes"])
    image_root = _path(cfg.get("image_root", ""))
    info = {"name": name, "classes": classes}

    for split in ("train", "val", "test"):
        json_file = _path(cfg["splits"][split])
        d2_name = f"{name}_{split}"
        info[split] = d2_name
        if d2_name in DatasetCatalog.list():  # already registered (e.g. imported twice)
            continue
        if not os.path.exists(json_file):
            raise FileNotFoundError(f"[{name}] {split} annotations not found: {json_file}")
        register_coco_instances(d2_name, {}, json_file, image_root)
        MetadataCatalog.get(d2_name).set(thing_classes=classes)
    return info
