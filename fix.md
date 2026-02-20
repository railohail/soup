# Fix: Township annotations poisoning detection loss

## Problem

`prepare_hierarchy_dataset.py` remaps township annotations' `category_id` to
their parent county ID and puts them into the SAME annotation pool as county
boxes. This means `_annotations_hierarchy.coco.json` has **~7x more
annotations** than the original `_annotations.coco.json`:

| | `_annotations.coco.json` | `_annotations_hierarchy.coco.json` |
|---|---|---|
| Valid annotations | 2,207 (county only) | 15,059 (2,207 county + 12,852 township) |
| Avg per image | 6.1 | 41.8 |
| Median bbox area | 1,701,287 | county: 1,701,287 / township: 348,633 |

The 12,852 township-sized bounding boxes are labeled as their parent county.
This causes three cascading failures:

1. **Hungarian matching wastes predictions** on tiny township boxes instead of
   county boxes
2. **Detection loss is confused** — same class has wildly different box sizes
3. **COCO evaluation is impossible** — 15,059 GT boxes (including tiny
   townships) vs only ~300 predictions per image

Both the **aux** and **enrichment** modules suffer equally because they share
the same dataset pipeline and the same `_annotations_hierarchy.coco.json` file.

## Root cause

The bug is NOT in the enrichment or aux module code — it's in the data flow:

```
prepare_hierarchy_dataset.py
    → remaps township category_id → county_id        ← THIS IS THE PROBLEM
    → writes both into annotations[]
    → _annotations_hierarchy.coco.json has 7x more boxes

ConvertCocoHierarchy (coco_hierarchy.py)
    → puts ALL annotations into target["boxes"]/target["labels"]
    → Hungarian matcher sees all 15k boxes as detection targets
    → detection head tries to predict township-sized county boxes
```

## Fix (3 files)

### 1. `src/rfdetr/datasets/coco_hierarchy.py` — Split annotations

In `ConvertCocoHierarchy.__call__`, split annotations by `township_id`:

- **County annotations** (`township_id == -1`) → `target["boxes"]`, `target["labels"]`
  — used by Hungarian matching and all detection losses (class, bbox, giou)
- **Township annotations** (`township_id >= 0`) → `target["township_boxes"]`, `target["township_ids"]`
  — used ONLY by the township auxiliary loss via IoU-based assignment

The old `target["township_labels"]` field is removed entirely.

Key changes:
```python
# --- Split into county (detection targets) and township (aux only) ---
is_county = (township_ids == -1)
is_township = ~is_county

target["boxes"] = boxes[is_county]           # detection targets
target["labels"] = classes[is_county]
target["area"] = area[is_county]
target["iscrowd"] = iscrowd[is_county]

target["township_boxes"] = boxes[is_township] # auxiliary only
target["township_ids"] = township_ids[is_township]
```

### 2. `src/rfdetr/datasets/transforms.py` — Handle township_boxes

Every spatial transform that modifies `target["boxes"]` must also handle
`target["township_boxes"]` (and filter `target["township_ids"]` in sync).

Affected transforms:
- `crop()` — translate, clamp, and filter degenerate township boxes
- `hflip()` — horizontally flip township boxes
- `resize()` — scale township boxes
- `SquareResize` — scale township boxes
- `Normalize` — convert township boxes from xyxy to cxcywh normalized
- `Pad` class — translate township boxes when pad_mode != 0

The old `township_labels` handling is removed (the `fields.append("township_labels")` line).

Helper functions added:
- `_crop_boxes(boxes, region)` — shared crop logic for both box types
- `_hflip_boxes(boxes, image_width)` — shared flip logic

### 3. `src/rfdetr/models/lwdetr.py` — IoU-based township loss

`loss_township()` is rewritten to use **IoU-based assignment** instead of
Hungarian matching indices:

**Old** (broken): Used `indices` from Hungarian matching → looked up
`township_labels` on matched GT boxes → all county-matched = -1 → only
township-matched got supervision → but township boxes contaminated detection

**New** (fixed): For each predicted box, compute IoU against
`target["township_boxes"]`. The best-overlapping township GT box provides the
`township_id` target (if IoU > 0). This is independent of Hungarian matching.

```python
# pred_boxes are cxcywh normalised; convert to xyxy for IoU
pred_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(outputs['pred_boxes'][b])
t_boxes_xyxy = box_ops.box_cxcywh_to_xyxy(t_boxes)
iou, _ = box_ops.box_iou(pred_boxes_xyxy, t_boxes_xyxy)
best_iou, best_idx = iou.max(dim=1)
valid = best_iou > 0
target_classes[b, valid] = t_ids[best_idx[valid]]
```

### 4. Tests — Update target format

`tests/models/test_township_enrichment.py`: Replace `township_labels` in fake
targets with `township_boxes` + `township_ids`.

## How to apply to sub2sup (aux repo)

The sub2sup repo has copies of the same 3 files. Apply the same changes:

1. **`src/rfdetr/datasets/coco_hierarchy.py`** — same changes as above
   (split county/township in `ConvertCocoHierarchy.__call__`)

2. **`src/rfdetr/datasets/transforms.py`** — same changes as above
   (handle `township_boxes` in crop/hflip/resize/Normalize/SquareResize/Pad,
   remove `township_labels` handling)

3. **`src/rfdetr/models/lwdetr.py`** — same `loss_township` rewrite
   (IoU-based assignment with `township_boxes`/`township_ids` instead of
   Hungarian indices with `township_labels`)

No changes needed to:
- `prepare_hierarchy_dataset.py` (the annotation file is fine as-is)
- `config.py`
- `detr.py`
- `township_enrichment.py`
- Training scripts

## Pretrained weights

This fix is **fully compatible with existing pretrained weights**. The model
architecture is unchanged — only the loss computation and data splitting are
different. You can resume training from any existing checkpoint.

## Additional recommendation

The bench/large run also used better training hyperparameters:

| | bench/large | township models |
|---|---|---|
| LR scheduler | cosine (min 1e-6) | constant 1e-4 |
| Warmup | 2 epochs | none |
| Grad accumulation | 4 (effective batch 64) | none (effective batch 4) |

Consider adding `lr_scheduler="cosine"`, `warmup_epochs=2.0`,
`lr_min_factor=0.01`, and `grad_accum_steps=4` to the township training
scripts for a fairer comparison.
