"""
Preprocess hierarchical COCO annotations for township auxiliary head training.

Reads `_annotations_full.coco.json` (county + township annotations with segmentation
polygons) and creates a lightweight `_annotations_hierarchy.coco.json` in standard
COCO format with:
  - categories = 22 counties only
  - Each annotation mapped to county-level category_id
  - Extra `township_id` field per annotation (-1 for county-only boxes)
  - Segmentation polygons preserved for mask loss

Also writes:
  - township_to_county.json: {township_id: county_id, ...}
  - township_categories.json: list of township category dicts

Usage:
    python scripts/prepare_hierarchy_dataset.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --splits valid            # start with valid for testing
    python scripts/prepare_hierarchy_dataset.py \
        --dataset_dir /home/railohail/GIS_GEN/coco_hierarchy_north \
        --splits train valid test  # all splits
"""

import argparse
import json
import os
import sys
import time


def process_split(dataset_dir: str, split: str) -> dict:
    split_dir = os.path.join(dataset_dir, split)
    input_file = os.path.join(split_dir, "_annotations_full.coco.json")

    if not os.path.exists(input_file):
        print(f"  Skipping {split}: {input_file} not found")
        return None

    file_size_gb = os.path.getsize(input_file) / (1024**3)
    print(f"  Loading {split} annotations ({file_size_gb:.1f} GB)...")

    if file_size_gb > 5.0:
        print(f"  WARNING: Large file ({file_size_gb:.1f} GB). This may require significant RAM.")
        print(f"  Consider using --splits valid first for testing.")

    t0 = time.time()
    with open(input_file, "r") as f:
        data = json.load(f)
    print(f"  Loaded in {time.time() - t0:.1f}s")

    # Extract metadata
    categories_l0 = data["categories_l0"]  # 22 counties
    categories_l1 = data["categories_l1"]  # 368 townships
    hierarchy = data.get("hierarchy", {})
    images = data["images"]
    annotations = data["annotations"]

    # Build township -> county mapping from categories_l1
    township_to_county = {}
    for cat in categories_l1:
        township_to_county[cat["id"]] = cat["parent_class"]

    # Process annotations
    processed_annotations = []
    county_count = 0
    township_count = 0

    for ann in annotations:
        category_level = ann.get("category_level", 0)
        new_ann = {
            "id": ann["id"],
            "image_id": ann["image_id"],
            "bbox": ann["bbox"],
            "area": ann["area"],
            "iscrowd": ann.get("iscrowd", 0),
        }
        if "segmentation" in ann:
            new_ann["segmentation"] = ann["segmentation"]

        if category_level == 0:
            # County-level annotation: keep category_id as county ID
            new_ann["category_id"] = ann["category_id"]
            new_ann["township_id"] = -1
            county_count += 1
        elif category_level == 1:
            # Township-level annotation: map to parent county
            township_id = ann["category_id"]
            county_id = ann.get("parent_class", township_to_county.get(township_id))
            if county_id is None:
                print(f"  WARNING: Township {township_id} has no parent county mapping, skipping")
                continue
            new_ann["category_id"] = county_id
            new_ann["township_id"] = township_id
            township_count += 1
        else:
            print(f"  WARNING: Unknown category_level {category_level} for annotation {ann['id']}")
            continue

        processed_annotations.append(new_ann)

    # Build output COCO-format dict
    output = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": images,
        "categories": categories_l0,  # Standard COCO 'categories' key = counties
        "annotations": processed_annotations,
    }

    # Write output
    output_file = os.path.join(split_dir, "_annotations_hierarchy.coco.json")
    print(f"  Writing {output_file}...")
    t0 = time.time()
    with open(output_file, "w") as f:
        json.dump(output, f)
    print(f"  Written in {time.time() - t0:.1f}s")

    output_size_mb = os.path.getsize(output_file) / (1024**2)
    print(f"  Output: {len(images)} images, {len(processed_annotations)} annotations "
          f"({county_count} county + {township_count} township), {output_size_mb:.1f} MB")

    return {
        "township_to_county": township_to_county,
        "township_categories": categories_l1,
        "county_categories": categories_l0,
        "hierarchy": hierarchy,
    }


def main():
    parser = argparse.ArgumentParser(description="Preprocess hierarchy dataset")
    parser.add_argument("--dataset_dir", type=str, required=True,
                        help="Path to coco_hierarchy_north dataset root")
    parser.add_argument("--splits", type=str, nargs="+", default=["valid"],
                        help="Splits to process (default: valid)")
    args = parser.parse_args()

    print(f"Dataset: {args.dataset_dir}")
    print(f"Splits: {args.splits}")

    metadata = None
    for split in args.splits:
        print(f"\nProcessing {split}...")
        result = process_split(args.dataset_dir, split)
        if result is not None:
            metadata = result

    if metadata is not None:
        # Save shared metadata files
        meta_dir = args.dataset_dir
        t2c_path = os.path.join(meta_dir, "township_to_county.json")
        tc_path = os.path.join(meta_dir, "township_categories.json")

        with open(t2c_path, "w") as f:
            json.dump(metadata["township_to_county"], f, indent=2)
        print(f"\nSaved township_to_county.json ({len(metadata['township_to_county'])} mappings)")

        with open(tc_path, "w") as f:
            json.dump(metadata["township_categories"], f, indent=2, ensure_ascii=False)
        print(f"Saved township_categories.json ({len(metadata['township_categories'])} townships)")

        print(f"\nCounty classes: {len(metadata['county_categories'])}")
        print(f"Township classes: {len(metadata['township_categories'])}")

    print("\nDone!")


if __name__ == "__main__":
    main()
