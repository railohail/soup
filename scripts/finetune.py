"""
Finetune RF-DETR Large with auxiliary township head.

Usage:
    # Basic: train from COCO pretrained weights (default)
    python scripts/finetune.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --epochs 50 --batch_size 4

    # Resume from a checkpoint
    python scripts/finetune.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --resume output_township/checkpoint.pth \
        --epochs 50 --batch_size 4

    # Load your own county-finetuned checkpoint
    python scripts/finetune.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --pretrain_weights /path/to/county_finetuned.pth \
        --epochs 50 --batch_size 4

    # Sweep township loss weight
    python scripts/finetune.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --township_loss_coef 0.5 --epochs 50

Prerequisites:
    1. Run scripts/prepare_hierarchy_dataset.py first to create
       _annotations_hierarchy.coco.json in each split folder.
    2. conda activate sub2sup
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rfdetr.detr import RFDETRLargeTownship


def main():
    parser = argparse.ArgumentParser(
        description="Finetune RF-DETR Large with auxiliary township head",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---------- dataset ----------
    parser.add_argument(
        "--dataset_dir", type=str, required=True,
        help="Path to dataset with train/valid folders containing "
             "_annotations_hierarchy.coco.json",
    )

    # ---------- training ----------
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4,
                        help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_encoder", type=float, default=1.5e-4,
                        help="LR for DINOv2 backbone")
    parser.add_argument("--lr_drop", type=int, default=100,
                        help="Epoch to drop LR by 10x (set >= epochs to disable)")
    parser.add_argument("--warmup_epochs", type=float, default=0.0,
                        help="Warmup epochs for LR scheduler")
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    # ---------- township head ----------
    parser.add_argument("--num_townships", type=int, default=369,
                        help="Number of township classes")
    parser.add_argument("--township_loss_coef", type=float, default=1.0,
                        help="Loss weight for township auxiliary task")

    # ---------- model / weights ----------
    parser.add_argument("--pretrain_weights", type=str, default=None,
                        help="Path to a custom checkpoint to start from. "
                             "If not set, uses the default COCO-pretrained rf-detr-large-2026.pth")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint.pth to resume training from "
                             "(restores optimizer, scheduler, epoch)")

    # ---------- output ----------
    parser.add_argument("--output_dir", type=str, default="output_township")
    parser.add_argument("--checkpoint_interval", type=int, default=10,
                        help="Save checkpoint every N epochs")

    # ---------- EMA ----------
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--no_ema", dest="use_ema", action="store_false")
    parser.add_argument("--ema_decay", type=float, default=0.993)

    # ---------- misc ----------
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--run_test", action="store_true", default=True,
                        help="Run test evaluation after training finishes")
    parser.add_argument("--no_test", dest="run_test", action="store_false")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tensorboard", action="store_true", default=True)
    parser.add_argument("--no_tensorboard", dest="tensorboard", action="store_false")
    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--mlflow", action="store_true", default=False)

    args = parser.parse_args()

    # ---- validate dataset ----
    for split in ("train", "valid"):
        ann = os.path.join(args.dataset_dir, split, "_annotations_hierarchy.coco.json")
        if not os.path.exists(ann):
            print(f"ERROR: {ann} not found.")
            print("Run scripts/prepare_hierarchy_dataset.py first.")
            sys.exit(1)

    # ---- print config summary ----
    train_ann = os.path.join(args.dataset_dir, "train", "_annotations_hierarchy.coco.json")
    with open(train_ann) as f:
        meta = json.load(f)
    n_train_images = len(meta["images"])
    n_train_anns = len(meta["annotations"])
    n_categories = len(meta["categories"])
    n_township_cats = len(meta.get("categories_l1", []))

    print("=" * 60)
    print("  RF-DETR Large + Township Auxiliary Head  -  Finetuning")
    print("=" * 60)
    print(f"  Dataset:          {args.dataset_dir}")
    print(f"  Train images:     {n_train_images}")
    print(f"  Train annotations:{n_train_anns}")
    print(f"  County classes:   {n_categories}")
    print(f"  Township classes: {n_township_cats}")
    print(f"  Epochs:           {args.epochs}")
    print(f"  Batch size:       {args.batch_size} (x{args.grad_accum_steps} accum = {args.batch_size * args.grad_accum_steps} effective)")
    print(f"  LR:               {args.lr}")
    print(f"  LR encoder:       {args.lr_encoder}")
    print(f"  Township coef:    {args.township_loss_coef}")
    print(f"  EMA:              {args.use_ema}")
    print(f"  Output:           {args.output_dir}")
    if args.pretrain_weights:
        print(f"  Pretrain weights: {args.pretrain_weights}")
    else:
        print(f"  Pretrain weights: rf-detr-large-2026.pth (default COCO)")
    if args.resume:
        print(f"  Resume from:      {args.resume}")
    print("=" * 60)

    # ---- create model ----
    model_kwargs = {}
    if args.pretrain_weights:
        model_kwargs["pretrain_weights"] = args.pretrain_weights

    model = RFDETRLargeTownship(**model_kwargs)

    # ---- build train kwargs ----
    train_kwargs = dict(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        lr_encoder=args.lr_encoder,
        lr_drop=args.lr_drop,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
        output_dir=args.output_dir,
        checkpoint_interval=args.checkpoint_interval,
        num_townships=args.num_townships,
        township_loss_coef=args.township_loss_coef,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        num_workers=args.num_workers,
        run_test=args.run_test,
        seed=args.seed,
        device=args.device,
        tensorboard=args.tensorboard,
        wandb=args.wandb,
        mlflow=args.mlflow,
    )
    if args.resume:
        train_kwargs["resume"] = args.resume

    # ---- train ----
    model.train(**train_kwargs)

    print(f"\nTraining complete. Outputs saved to {args.output_dir}/")
    print(f"  Best checkpoint: {args.output_dir}/checkpoint_best_regular.pth")
    print(f"  Results:         {args.output_dir}/results.json")


if __name__ == "__main__":
    main()
