"""
Train RF-DETR Large with township-aware feature enrichment (Plan 3).

Township features are extracted, classified, and fused back into decoder
output to enrich county/bbox predictions. The enrichment module stays
active at inference time.

Usage:
    # Quick test
    python scripts/train_township_enrichment.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --epochs 2 --batch_size 2

    # Full training
    python scripts/train_township_enrichment.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --epochs 50 --batch_size 4 --output_dir output_enrichment

Prerequisites:
    1. Run scripts/prepare_hierarchy_dataset.py first to create
       _annotations_hierarchy.coco.json in each split folder.
    2. conda activate sub2sup
"""

import argparse
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rfdetr.detr import RFDETRLargeTownshipEnrichment


def main():
    parser = argparse.ArgumentParser(
        description="Train RF-DETR Large with township feature enrichment")

    # Required
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to preprocessed coco_hierarchy dataset")

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad_accum_steps", type=int, default=4,
                        help="Gradient accumulation steps (effective batch = batch_size * this)")
    parser.add_argument("--lr_scheduler", type=str, default="cosine",
                        choices=["cosine", "step"],
                        help="LR scheduler type")
    parser.add_argument("--lr_min_factor", type=float, default=0.01,
                        help="Minimum LR as fraction of initial LR (cosine only)")
    parser.add_argument("--warmup_epochs", type=float, default=2.0,
                        help="Linear warmup epochs")
    parser.add_argument("--output_dir", type=str, default="output_enrichment")

    # Township config
    parser.add_argument("--num_townships", type=int, default=369,
                        help="Number of township classes")
    parser.add_argument("--township_loss_coef", type=float, default=1.0,
                        help="Loss weight for township auxiliary task")
    parser.add_argument("--township_feat_dim", type=int, default=None,
                        help="Township feature dimension (default: hidden_dim // 4 = 64)")

    # Model
    parser.add_argument("--pretrain_weights", type=str, default=None,
                        help="Path to county-finetuned checkpoint (optional)")

    # Misc
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--num_workers", type=int, default=2)

    args = parser.parse_args()

    # Verify dataset exists
    ann_file = os.path.join(args.dataset_dir, "train",
                            "_annotations_hierarchy.coco.json")
    if not os.path.exists(ann_file):
        ann_file_valid = os.path.join(args.dataset_dir, "valid",
                                      "_annotations_hierarchy.coco.json")
        if not os.path.exists(ann_file_valid):
            print(f"ERROR: {ann_file} not found.")
            print("Run scripts/prepare_hierarchy_dataset.py first.")
            sys.exit(1)

    # Create model
    model_kwargs = {}
    if args.pretrain_weights:
        model_kwargs["pretrain_weights"] = args.pretrain_weights
    if args.township_feat_dim is not None:
        model_kwargs["township_feat_dim"] = args.township_feat_dim

    model = RFDETRLargeTownshipEnrichment(**model_kwargs)

    # Train
    train_kwargs = dict(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        grad_accum_steps=args.grad_accum_steps,
        lr_scheduler=args.lr_scheduler,
        lr_min_factor=args.lr_min_factor,
        warmup_epochs=args.warmup_epochs,
        output_dir=args.output_dir,
        num_townships=args.num_townships,
        township_loss_coef=args.township_loss_coef,
        use_ema=args.use_ema,
        num_workers=args.num_workers,
    )
    if args.township_feat_dim is not None:
        train_kwargs["township_feat_dim"] = args.township_feat_dim

    model.train(**train_kwargs)

    print(f"\nTraining complete. Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
