"""
Train RF-DETR Large with auxiliary township head.

Usage:
    # Quick test on valid set (360 images, ~2 epochs)
    python scripts/train_township_aux.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --epochs 2 --batch_size 2

    # Full training
    python scripts/train_township_aux.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --epochs 50 --batch_size 4 --output_dir output_township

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

from rfdetr.detr import RFDETRLargeTownship


def main():
    parser = argparse.ArgumentParser(description="Train RF-DETR Large with township auxiliary head")

    # Required
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to preprocessed coco_hierarchy_north dataset")

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--output_dir", type=str, default="output_township")

    # Township config
    parser.add_argument("--num_townships", type=int, default=369,
                        help="Number of township classes (+1 for background)")
    parser.add_argument("--township_loss_coef", type=float, default=1.0,
                        help="Loss weight for township auxiliary task")

    # Model
    parser.add_argument("--pretrain_weights", type=str, default=None,
                        help="Path to county-finetuned checkpoint (optional)")

    # Misc
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--num_workers", type=int, default=2)

    args = parser.parse_args()

    # Verify dataset exists
    ann_file = os.path.join(args.dataset_dir, "train", "_annotations_hierarchy.coco.json")
    if not os.path.exists(ann_file):
        ann_file_valid = os.path.join(args.dataset_dir, "valid", "_annotations_hierarchy.coco.json")
        if not os.path.exists(ann_file_valid):
            print(f"ERROR: {ann_file} not found.")
            print("Run scripts/prepare_hierarchy_dataset.py first.")
            sys.exit(1)

    # Create model
    model_kwargs = {}
    if args.pretrain_weights:
        model_kwargs["pretrain_weights"] = args.pretrain_weights

    model = RFDETRLargeTownship(**model_kwargs)

    # Train
    model.train(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        output_dir=args.output_dir,
        num_townships=args.num_townships,
        township_loss_coef=args.township_loss_coef,
        use_ema=args.use_ema,
        num_workers=args.num_workers,
    )

    print(f"\nTraining complete. Outputs saved to {args.output_dir}")


if __name__ == "__main__":
    main()
