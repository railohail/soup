"""
Independent evaluation of township models against original county-only annotations.

The hierarchy dataloader inflates GT from 2,207 to 15,059 boxes (adding township
sub-boxes with the same category_id). This makes COCO eval unfair — the model
predicts county-level boxes but is scored against township-level GT it can't match.

This script loads each model's best EMA checkpoint and evaluates against the
ORIGINAL _annotations.coco.json (county-only, 2,207 boxes) for a fair comparison.

Usage:
    python scripts/eval_independent.py
"""

import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rfdetr.datasets.coco import CocoDetection, make_coco_transforms_square_div_64
from rfdetr.datasets import get_coco_api_from_dataset
from rfdetr.engine import evaluate
from rfdetr.models import build_model, build_criterion_and_postprocessors, PostProcess
import rfdetr.util.misc as utils


def load_model_from_checkpoint(checkpoint_path, device):
    """Load a model from checkpoint, using saved args."""
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    args = checkpoint['args']

    # Force eval mode
    args.eval = True
    args.device = str(device)

    # build_model does: num_classes = args.num_classes + 1
    # The saved args.num_classes already includes +1 from roboflow indexing,
    # so we derive the correct value from the checkpoint weights directly.
    ckpt_num_classes = checkpoint['model']['class_embed.bias'].shape[0]
    args.num_classes = ckpt_num_classes - 1  # build_model will add +1 back

    # Build model from saved args
    model = build_model(args)
    model.load_state_dict(checkpoint['model'], strict=True)
    model = model.to(device)
    model.eval()

    return model, args


def build_val_dataset_original(dataset_dir, resolution):
    """Build validation dataset using ORIGINAL _annotations.coco.json."""
    from pathlib import Path
    root = Path(dataset_dir)
    img_folder = root / "valid"
    ann_file = root / "valid" / "_annotations.coco.json"

    if not ann_file.exists():
        raise FileNotFoundError(f"Original annotation file not found: {ann_file}")

    transforms = make_coco_transforms_square_div_64("val", resolution)
    dataset = CocoDetection(img_folder, ann_file, transforms=transforms)
    return dataset


def run_eval(model_name, checkpoint_path, dataset_dir, output_dir, device):
    """Run evaluation for a single model."""
    print(f"\n{'='*70}")
    print(f"Evaluating: {model_name}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"{'='*70}")

    # Load model
    model, args = load_model_from_checkpoint(checkpoint_path, device)

    # Build val dataset with ORIGINAL annotations
    dataset_val = build_val_dataset_original(dataset_dir, args.resolution)
    print(f"Val dataset: {len(dataset_val)} images (original annotations)")

    sampler_val = torch.utils.data.SequentialSampler(dataset_val)
    data_loader_val = DataLoader(
        dataset_val, batch_size=4, sampler=sampler_val,
        drop_last=False, collate_fn=utils.collate_fn, num_workers=2)

    # Build criterion + postprocess
    # Disable township loss for eval — original annotations have no township_labels
    saved_num_townships = getattr(args, 'num_townships', 0)
    args.num_townships = 0
    base_ds = get_coco_api_from_dataset(dataset_val)
    criterion, _ = build_criterion_and_postprocessors(args)
    criterion = criterion.to(device)
    criterion.eval()
    postprocess = PostProcess(num_select=args.num_select)
    args.num_townships = saved_num_townships  # restore for logging

    # Evaluate
    with torch.no_grad():
        test_stats, coco_evaluator = evaluate(
            model, criterion, postprocess, data_loader_val, base_ds, device, args=args)

    # Save results
    os.makedirs(output_dir, exist_ok=True)
    results_file = os.path.join(output_dir, f"{model_name}_results.json")

    results = {
        "model": model_name,
        "checkpoint": checkpoint_path,
        "annotation_file": "_annotations.coco.json (original county-only)",
        "coco_eval_bbox": test_stats.get("coco_eval_bbox", []),
        "results_json": test_stats.get("results_json", {}),
    }

    with open(results_file, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {results_file}")

    # Print summary
    coco = results["coco_eval_bbox"]
    if coco:
        print(f"\n  AP@50:95 = {coco[0]:.4f}")
        print(f"  AP@50    = {coco[1]:.4f}")
        print(f"  AP@75    = {coco[2]:.4f}")
        print(f"  AP(s)    = {coco[3]:.4f}")
        print(f"  AP(m)    = {coco[4]:.4f}")
        print(f"  AP(l)    = {coco[5]:.4f}")
        print(f"  AR(1)    = {coco[6]:.4f}")
        print(f"  AR(10)   = {coco[7]:.4f}")
        print(f"  AR(100)  = {coco[8]:.4f}")

    rj = results["results_json"]
    if rj:
        print(f"\n  mAP@50   = {rj.get('map', 0):.4f}")
        print(f"  Precision= {rj.get('precision', 0):.4f}")
        print(f"  Recall   = {rj.get('recall', 0):.4f}")
        print(f"  F1       = {rj.get('f1_score', 0):.4f}")

        print(f"\n  Per-class:")
        for c in rj.get("class_map", []):
            print(f"    {c['class']:8s}  mAP50:95={c['map@50:95']:.3f}  "
                  f"mAP50={c['map@50']:.3f}  P={c['precision']:.3f}  "
                  f"R={c['recall']:.3f}  F1={c['f1_score']:.3f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Independent eval of township models against original annotations")
    parser.add_argument("--dataset_dir", type=str,
                        default="/home/railohail/GIS_GEN/coco_hierarchy_north")
    parser.add_argument("--output_dir", type=str,
                        default="/home/railohail/sub2sup_plus/eval_independent")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)

    models = [
        ("bench_ema_best",
         "/home/railohail/bench/large/checkpoint_best_ema.pth"),
        ("aux_ema_best",
         "/home/railohail/sub2sup/output_township-aux/checkpoint_best_ema.pth"),
        ("enrichment_ema_best",
         "/home/railohail/sub2sup_plus/output_enrichment/checkpoint_best_ema.pth"),
    ]

    all_results = {}
    for model_name, ckpt_path in models:
        if not os.path.exists(ckpt_path):
            print(f"SKIP {model_name}: checkpoint not found at {ckpt_path}")
            continue
        results = run_eval(model_name, ckpt_path, args.dataset_dir,
                           args.output_dir, device)
        all_results[model_name] = results

    # Save combined summary
    summary_file = os.path.join(args.output_dir, "comparison_summary.json")
    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nCombined summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
