"""
Hierarchical COCO dataset for county + township detection.

Reads preprocessed `_annotations_hierarchy.coco.json` files that contain:
- Standard COCO categories (22 counties)
- Standard COCO annotations with extra `township_id` field per annotation
  (-1 for county-only boxes, 0-367 for township boxes)

The dataset returns targets with both `labels` (county IDs) and
`township_labels` (township IDs or -1).
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.utils.data
import torchvision
from PIL import Image

import rfdetr.datasets.transforms as T
from rfdetr.datasets.coco import (
    CocoDetection,
    convert_coco_poly_to_mask,
    make_coco_transforms,
    make_coco_transforms_square_div_64,
)
from rfdetr.util.logger import get_logger

logger = get_logger()


class ConvertCocoHierarchy:
    """Convert COCO annotations to target dict.

    County-level annotations (township_id == -1) become the main detection
    targets (boxes, labels) used by Hungarian matching and detection losses.

    Township-level annotations (township_id >= 0) are stored separately as
    township_boxes / township_ids and used ONLY by the township auxiliary loss
    via IoU-based assignment — they never enter the main detection loss.
    """

    def __init__(self, include_masks: bool = False) -> None:
        self.include_masks = include_masks

    def __call__(self, image: Image.Image, target: Dict[str, Any]) -> Tuple[Image.Image, Dict[str, Any]]:
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno = target["annotations"]
        anno = [obj for obj in anno if 'iscrowd' not in obj or obj['iscrowd'] == 0]

        boxes = [obj["bbox"] for obj in anno]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        # Township labels: -1 for county-only boxes, 0-367 for township boxes
        township_ids = [obj.get("township_id", -1) for obj in anno]
        township_ids = torch.tensor(township_ids, dtype=torch.int64)

        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])

        # Filter degenerate boxes
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]
        classes = classes[keep]
        township_ids = township_ids[keep]
        area = area[keep]
        iscrowd = iscrowd[keep]

        # --- Split into county (detection targets) and township (aux only) ---
        is_county = (township_ids == -1)
        is_township = ~is_county

        target = {}
        # Main detection targets: county-level only
        target["boxes"] = boxes[is_county]
        target["labels"] = classes[is_county]
        target["area"] = area[is_county]
        target["iscrowd"] = iscrowd[is_county]
        target["image_id"] = image_id

        # Township auxiliary targets: stored separately, never enter detection loss
        target["township_boxes"] = boxes[is_township]
        target["township_ids"] = township_ids[is_township]

        if self.include_masks:
            if len(anno) > 0 and 'segmentation' in anno[0]:
                segmentations = [obj.get("segmentation", []) for obj in anno]
                masks = convert_coco_poly_to_mask(segmentations, h, w)
                if masks.numel() > 0:
                    masks = masks[keep]
                    target["masks"] = masks[is_county]
                else:
                    target["masks"] = torch.zeros((0, h, w), dtype=torch.uint8)
            else:
                target["masks"] = torch.zeros((0, h, w), dtype=torch.uint8)
            target["masks"] = target["masks"].bool()

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        return image, target


class CocoHierarchyDetection(torchvision.datasets.CocoDetection):
    """COCO dataset with hierarchical county/township labels."""

    def __init__(self, img_folder: Union[str, Path], ann_file: Union[str, Path],
                 transforms: Optional[Any], include_masks: bool = False) -> None:
        super().__init__(img_folder, ann_file)
        self._transforms = transforms
        self.include_masks = include_masks
        self.prepare = ConvertCocoHierarchy(include_masks=include_masks)

    def __getitem__(self, idx: int) -> Tuple[Any, Any]:
        img, target = super().__getitem__(idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}
        img, target = self.prepare(img, target)
        if self._transforms is not None:
            img, target = self._transforms(img, target)
        return img, target


def build_hierarchy_dataset(image_set: str, args: Any, resolution: int) -> CocoHierarchyDetection:
    """Build a hierarchical COCO dataset for county+township training."""
    root = Path(args.dataset_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset path {root} does not exist")

    ann_filename = getattr(args, 'hierarchy_ann_file', '_annotations_hierarchy.coco.json')

    PATHS = {
        "train": (root / "train", root / "train" / ann_filename),
        "val": (root / "valid", root / "valid" / ann_filename),
        "test": (root / "test", root / "test" / ann_filename),
    }

    img_folder, ann_file = PATHS[image_set.split("_")[0]]

    if not ann_file.exists():
        raise FileNotFoundError(
            f"Annotation file {ann_file} not found. "
            f"Run scripts/prepare_hierarchy_dataset.py first."
        )

    include_masks = getattr(args, 'segmentation_head', False)
    square_resize_div_64 = getattr(args, 'square_resize_div_64', False)
    multi_scale = getattr(args, 'multi_scale', False)
    expanded_scales = getattr(args, 'expanded_scales', False)
    do_random_resize_via_padding = getattr(args, 'do_random_resize_via_padding', False)
    patch_size = getattr(args, 'patch_size', 16)
    num_windows = getattr(args, 'num_windows', 4)

    if square_resize_div_64:
        logger.info(f"Building hierarchy {image_set} dataset with square resize at resolution {resolution}")
        transforms = make_coco_transforms_square_div_64(
            image_set, resolution,
            multi_scale=multi_scale,
            expanded_scales=expanded_scales,
            skip_random_resize=not do_random_resize_via_padding,
            patch_size=patch_size,
            num_windows=num_windows,
        )
    else:
        logger.info(f"Building hierarchy {image_set} dataset at resolution {resolution}")
        transforms = make_coco_transforms(
            image_set, resolution,
            multi_scale=multi_scale,
            expanded_scales=expanded_scales,
            skip_random_resize=not do_random_resize_via_padding,
            patch_size=patch_size,
            num_windows=num_windows,
        )

    dataset = CocoHierarchyDetection(img_folder, ann_file, transforms=transforms, include_masks=include_masks)
    logger.info(f"Hierarchy dataset {image_set}: {len(dataset)} images from {ann_file}")
    return dataset
