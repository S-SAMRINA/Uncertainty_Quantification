#!/usr/bin/env python3
"""
Mask R-CNN instance-segmentation baseline (Detectron2, R50-FPN, COCO-pretrained).
Dataset-agnostic: the dataset is picked by name from configs/datasets.yaml.

  python train_maskrcnn.py --dataset dummy  --iters 300 --output output/smoke      # pipeline test
  python train_maskrcnn.py --dataset bupst20 --output output/bupst20_seed0          # real run
  python train_maskrcnn.py --dataset bupst20 --output output/bupst20_seed0 --resume # continue after time limit
  python train_maskrcnn.py --dataset bupst20 --seed 1 --output output/bupst20_seed1 # extra deep-ensemble member

Any Detectron2 config key can be overridden at the end, e.g.  ... MODEL.DEVICE cpu INPUT.MIN_SIZE_TRAIN "(512,)"
"""
import argparse
import json
import os

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.engine import DefaultTrainer, default_setup, hooks
from detectron2.evaluation import COCOEvaluator

from register_dataset import DEFAULT_CONFIG, register

BASE_CFG = "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(dataset_name, output_dir=output_folder or os.path.join(cfg.OUTPUT_DIR, "eval_val"))

    def build_hooks(self):
        hks = super().build_hooks()
        # keep the checkpoint with the best validation mask AP as model_best.pth
        if self.cfg.TEST.EVAL_PERIOD > 0:
            hks.append(hooks.BestCheckpointer(self.cfg.TEST.EVAL_PERIOD, self.checkpointer,
                                              "segm/AP", "max", file_prefix="model_best"))
        return hks


def setup(args, ds):
    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file(BASE_CFG))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(BASE_CFG) if args.weights is None else args.weights

    cfg.DATASETS.TRAIN = (ds["train"],)
    cfg.DATASETS.TEST = (ds["val"],)                 # used for validation during training only
    cfg.DATALOADER.NUM_WORKERS = args.workers
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = True
    cfg.INPUT.MASK_FORMAT = "bitmask"                # our COCO JSONs store masks as RLE, not polygons

    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(ds["classes"])   # from the dataset config
    cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256

    cfg.SOLVER.IMS_PER_BATCH = args.batch
    cfg.SOLVER.BASE_LR = args.lr                     # 0.005 for batch 4 (linear scaling of 0.02 @ 16)
    cfg.SOLVER.MAX_ITER = args.iters
    cfg.SOLVER.STEPS = (int(0.7 * args.iters), int(0.9 * args.iters))
    cfg.SOLVER.WARMUP_ITERS = min(1000, args.iters // 10)
    cfg.SOLVER.CHECKPOINT_PERIOD = args.ckpt_period
    cfg.SOLVER.AMP.ENABLED = True
    cfg.TEST.EVAL_PERIOD = args.eval_period

    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = args.output
    cfg.merge_from_list(args.opts)
    if cfg.MODEL.DEVICE == "cpu":
        cfg.SOLVER.AMP.ENABLED = False
    cfg.freeze()
    default_setup(cfg, args)                          # logging + saves config.yaml in OUTPUT_DIR
    return cfg


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--dataset", required=True, help="name of an entry in configs/datasets.yaml")
    ap.add_argument("--dataset-config", default=DEFAULT_CONFIG)
    ap.add_argument("--output", required=True)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--eval-period", type=int, default=2000, help="validate every N iters (0 = never)")
    ap.add_argument("--ckpt-period", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=None, help='default: COCO-pretrained. "" = no pretraining')
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("opts", nargs=argparse.REMAINDER, help="extra Detectron2 KEY VALUE overrides")
    args = ap.parse_args()
    args.config_file, args.eval_only = "", False      # needed by default_setup

    ds = register(args.dataset, args.dataset_config)
    cfg = setup(args, ds)

    # remember which dataset this run used, so evaluate/predict scripts need no extra flags
    with open(os.path.join(cfg.OUTPUT_DIR, "run_info.json"), "w") as f:
        json.dump({"dataset": args.dataset, "dataset_config": os.path.abspath(args.dataset_config),
                   "classes": ds["classes"], "seed": args.seed}, f, indent=2)

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
