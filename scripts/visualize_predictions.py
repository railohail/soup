"""
Visualize predictions from all three models on a single val image.

Outputs side-by-side images showing GT + predictions for:
  1. Benchmark (county-only training)
  2. Aux head (hierarchy training)
  3. Enrichment (hierarchy training)
"""

import json
import os
import sys

import numpy as np
import supervision as sv
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rfdetr.datasets.coco import make_coco_transforms_square_div_64
from rfdetr.models import build_model, PostProcess
from rfdetr.util.misc import nested_tensor_from_tensor_list


VAL_DIR = "/home/railohail/GIS_GEN/coco_hierarchy_north/valid"
ANN_FILE = os.path.join(VAL_DIR, "_annotations.coco.json")
OUTPUT_DIR = "/home/railohail/sub2sup_plus/eval_independent"
IMAGE_NAME = "hier_combined_TW_CountyMap_1982_t017_modified_noise_clean_win0_xy_90.png"
THRESHOLD = 0.3


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    args = checkpoint['args']
    args.eval = True
    args.device = str(device)
    ckpt_num_classes = checkpoint['model']['class_embed.bias'].shape[0]
    args.num_classes = ckpt_num_classes - 1
    model = build_model(args)
    model.load_state_dict(checkpoint['model'], strict=True)
    model = model.to(device)
    model.eval()
    return model, args


def get_gt_for_image(ann_file, image_name):
    with open(ann_file) as f:
        data = json.load(f)
    cats = {c['id']: c['name'] for c in data['categories']}
    img_id = None
    for img in data['images']:
        if img['file_name'] == image_name:
            img_id = img['id']
            break
    if img_id is None:
        return [], [], []
    boxes, labels, names = [], [], []
    for ann in data['annotations']:
        if ann['image_id'] == img_id:
            x, y, w, h = ann['bbox']
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])
            names.append(cats[ann['category_id']])
    return boxes, labels, names


def predict_image(model, args, image_path, device):
    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size

    transforms = make_coco_transforms_square_div_64("val", args.resolution)
    img_t, _ = transforms(img, {
        "boxes": torch.zeros(0, 4),
        "labels": torch.zeros(0, dtype=torch.int64),
        "image_id": torch.tensor([0]),
        "area": torch.zeros(0),
        "iscrowd": torch.zeros(0, dtype=torch.int64),
        "orig_size": torch.as_tensor([orig_h, orig_w]),
        "size": torch.as_tensor([orig_h, orig_w]),
    })

    samples = nested_tensor_from_tensor_list([img_t]).to(device)
    target_sizes = torch.tensor([[orig_h, orig_w]], device=device)

    postprocess = PostProcess(num_select=args.num_select)

    with torch.no_grad():
        outputs = model(samples)
        results = postprocess(outputs, target_sizes)[0]

    scores = results['scores'].cpu().numpy()
    labels = results['labels'].cpu().numpy()
    boxes = results['boxes'].cpu().numpy()

    mask = scores >= THRESHOLD
    return boxes[mask], labels[mask], scores[mask]


def annotate_image(image, gt_boxes, gt_names, pred_boxes, pred_labels, pred_scores,
                   class_names, title):
    img = np.array(image).copy()

    # Draw GT in green
    if len(gt_boxes) > 0:
        gt_det = sv.Detections(
            xyxy=np.array(gt_boxes, dtype=np.float32),
            class_id=np.zeros(len(gt_boxes), dtype=int),
        )
        gt_annotator = sv.BoxAnnotator(thickness=3, color=sv.Color(0, 200, 0))
        img = gt_annotator.annotate(scene=img, detections=gt_det)
        gt_label_annotator = sv.LabelAnnotator(
            color=sv.Color(0, 200, 0),
            text_color=sv.Color.WHITE,
            text_position=sv.Position.TOP_LEFT,
        )
        gt_labels = [f"GT: {n}" for n in gt_names]
        img = gt_label_annotator.annotate(scene=img, detections=gt_det, labels=gt_labels)

    # Draw predictions in red/orange
    if len(pred_boxes) > 0:
        pred_det = sv.Detections(
            xyxy=np.array(pred_boxes, dtype=np.float32),
            confidence=np.array(pred_scores, dtype=np.float32),
            class_id=np.array(pred_labels, dtype=int),
        )
        pred_annotator = sv.BoxAnnotator(thickness=2, color=sv.Color(255, 80, 0))
        img = pred_annotator.annotate(scene=img, detections=pred_det)
        pred_label_annotator = sv.LabelAnnotator(
            color=sv.Color(255, 80, 0),
            text_color=sv.Color.WHITE,
            text_position=sv.Position.BOTTOM_LEFT,
        )
        pred_labels_text = []
        for lbl, sc in zip(pred_labels, pred_scores):
            name = class_names.get(lbl, f"cls{lbl}")
            pred_labels_text.append(f"{name} {sc:.2f}")
        img = pred_label_annotator.annotate(scene=img, detections=pred_det, labels=pred_labels_text)

    # Add title
    result = Image.fromarray(img)
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, result.width, 50], fill=(0, 0, 0))
    draw.text((10, 8), title, fill=(255, 255, 255), font=font)

    return result


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_path = os.path.join(VAL_DIR, IMAGE_NAME)
    image = Image.open(image_path).convert("RGB")

    # Load class names
    with open(ANN_FILE) as f:
        ann_data = json.load(f)
    class_names = {c['id']: c['name'] for c in ann_data['categories']}

    # GT
    gt_boxes, gt_labels, gt_names = get_gt_for_image(ANN_FILE, IMAGE_NAME)
    print(f"Image: {IMAGE_NAME}")
    print(f"GT boxes: {len(gt_boxes)}")

    models = [
        ("Benchmark", "/home/railohail/bench/large/checkpoint_best_ema.pth"),
        ("Aux Head", "/home/railohail/sub2sup/output_township-aux/checkpoint_best_ema.pth"),
        ("Enrichment", "/home/railohail/sub2sup_plus/output_enrichment/checkpoint_best_ema.pth"),
    ]

    panels = []
    for name, ckpt in models:
        print(f"\nRunning {name}...")
        model, args = load_model(ckpt, device)
        pred_boxes, pred_labels, pred_scores = predict_image(model, args, image_path, device)
        print(f"  Predictions (>={THRESHOLD}): {len(pred_boxes)}")

        panel = annotate_image(
            image, gt_boxes, gt_names,
            pred_boxes, pred_labels, pred_scores,
            class_names, f"{name} ({len(pred_boxes)} preds, thresh={THRESHOLD})"
        )
        panels.append(panel)

        # Also save individual
        individual_path = os.path.join(OUTPUT_DIR, f"viz_{name.lower().replace(' ', '_')}.png")
        panel.save(individual_path)
        print(f"  Saved: {individual_path}")

        del model
        torch.cuda.empty_cache()

    # Create combined side-by-side (stacked vertically since images may be large)
    max_w = max(p.width for p in panels)
    total_h = sum(p.height for p in panels)
    combined = Image.new("RGB", (max_w, total_h))
    y_offset = 0
    for p in panels:
        combined.paste(p, (0, y_offset))
        y_offset += p.height

    combined_path = os.path.join(OUTPUT_DIR, "viz_comparison.png")
    combined.save(combined_path)
    print(f"\nCombined visualization saved to: {combined_path}")


if __name__ == "__main__":
    main()
