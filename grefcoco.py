#!/usr/bin/env python3
"""Prepare a gRefCOCO subset for SteerViT evaluation.

Keeps pure absolute-spatial sentence entries with exactly one matched COCO
annotation, caps at 10 entries per image (deterministic random sample), and
excludes targets for which MORE THAN 50% of the resized mask area falls
outside the 336x336 centre crop.

Run:
    python prepare_grefcoco.py

Optional:
    python prepare_grefcoco.py --max-per-image 10 --seed 42 --threshold 0.50
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm
from torchvision.transforms import CenterCrop, Resize, InterpolationMode


DEFAULT_DATASET_ROOT = Path("/storage/datasets/gRefCOCO")
DEFAULT_OUTPUT_DIR = Path("/storage/users/saeshwaran/grefcoco_steervit_prepared")
IMAGE_SIZE = 336

# First-pass taxonomy used in the earlier dataset exploration.
PROMPT_PATTERNS = {
    "absolute_spatial": [
        r"\b(on the )?left\b",
        r"\b(on the )?right\b",
        r"\b(top|bottom|center|middle)\b",
        r"\bupper\b",
        r"\blower\b",
    ],
    "relative_spatial": [
        r"\bnext to\b", r"\bnear\b", r"\bbeside\b",
        r"\bbehind\b", r"\bin front of\b",
        r"\bto the left of\b", r"\bto the right of\b",
        r"\babove\b", r"\bbelow\b", r"\bbetween\b",
        r"\binside\b", r"\bunder\b", r"\bover\b",
    ],
    "appearance": [
        r"\b(red|blue|green|yellow|black|white)\b",
        r"\b(big|small|large|little|tall|short)\b",
        r"\bwearing\b", r"\bwith\b",
    ],
    "action_interaction": [
        r"\b(holding|riding|carrying|sitting|standing|walking|playing|looking|feeding)\b",
    ],
}


def classify_prompt(prompt):
    prompt = prompt.lower()
    labels = []
    for category, patterns in PROMPT_PATTERNS.items():
        if any(re.search(pattern, prompt) for pattern in patterns):
            labels.append(category)
    if not labels:
        labels.append("object_or_other")
    if len(labels) > 1:
        labels.append("compositional")
    return labels


def decode_annotation_mask(annotation, width, height):
    """Rasterise a COCO polygon or RLE segmentation to an original-size mask."""
    segmentation = annotation.get("segmentation")

    if isinstance(segmentation, list):
        mask_image = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(mask_image)
        for polygon in segmentation:
            if len(polygon) >= 6:
                points = [
                    (polygon[i], polygon[i + 1])
                    for i in range(0, len(polygon), 2)
                ]
                draw.polygon(points, fill=1)
        return np.asarray(mask_image, dtype=np.uint8)

    if isinstance(segmentation, dict):
        try:
            from pycocotools import mask as mask_utils
        except ImportError as exc:
            raise RuntimeError(
                "RLE segmentation encountered. Install pycocotools with "
                "`pip install pycocotools`."
            ) from exc
        decoded = mask_utils.decode(segmentation)
        if decoded.ndim == 3:
            decoded = np.any(decoded, axis=2)
        return decoded.astype(np.uint8)

    raise ValueError(
        f"Unsupported segmentation format for annotation {annotation.get('id')}"
    )


def retained_mask_ratio(image, annotation, mask_resize, center_crop):
    """Fraction of the resized full mask that remains after centre cropping."""
    width, height = image.size
    original_mask = decode_annotation_mask(annotation, width, height)
    mask_pil = Image.fromarray(original_mask * 255)

    resized_mask = mask_resize(mask_pil)
    cropped_mask = center_crop(resized_mask)

    resized_area = np.asarray(resized_mask).astype(bool).sum()
    cropped_area = np.asarray(cropped_mask).astype(bool).sum()

    if resized_area == 0:
        return 0.0
    return float(cropped_area / resized_area)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-per-image", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.50,
        help="Minimum retained fraction; 0.50 excludes >50%% outside crop."
    )
    args = parser.parse_args()

    dataset_root = args.dataset_root
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    grefs_path = dataset_root / "grefcoco" / "grefs(unc).json"
    instances_path = dataset_root / "grefcoco" / "instances.json"
    images_dir = dataset_root / "images" / "train2014"

    for path in (grefs_path, instances_path):
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    print(f"Loading {grefs_path}")
    with grefs_path.open("r") as f:
        grefs = json.load(f)

    print(f"Loading {instances_path}")
    with instances_path.open("r") as f:
        instances = json.load(f)

    ann_by_id = {ann["id"]: ann for ann in instances["annotations"]}
    stats = defaultdict(int)
    candidates = []

    # Sentence-level filtering: pure absolute-spatial + one target annotation.
    for ref in tqdm(grefs, desc="Filtering expressions"):
        stats["gref_records"] += 1

        if ref.get("no_target", False):
            stats["no_target_records"] += 1
            continue

        matched = [
            ann_by_id[ann_id]
            for ann_id in ref.get("ann_id", [])
            if ann_id in ann_by_id
        ]

        if len(matched) != 1:
            stats["not_exactly_one_annotation"] += 1
            continue

        annotation = matched[0]
        if annotation.get("image_id") != ref.get("image_id"):
            stats["image_id_mismatch"] += 1
            continue

        for sentence in ref.get("sentences", []):
            prompt = sentence.get("raw") or sentence.get("sent") or ""
            if classify_prompt(prompt) != ["absolute_spatial"]:
                continue

            candidates.append({
                "ref_id": ref["ref_id"],
                "image_id": ref["image_id"],
                "file_name": ref["file_name"],
                "prompt": prompt,
                "sent_id": sentence.get("sent_id"),
                "ann_id": annotation["id"],
                "category_id": annotation.get("category_id"),
            })

    stats["pure_absolute_single_annotation_entries"] = len(candidates)
    print(f"Eligible sentence entries before cap: {len(candidates)}")

    # Deterministic cap of 10 entries per image, matching prior preparation.
    grouped = defaultdict(list)
    for item in candidates:
        grouped[item["image_id"]].append(item)

    rng = random.Random(args.seed)
    capped = []
    for image_id in sorted(grouped):
        entries = grouped[image_id]
        if len(entries) > args.max_per_image:
            entries = rng.sample(entries, args.max_per_image)
        else:
            entries = list(entries)
        capped.extend(entries)

    stats["after_per_image_cap"] = len(capped)
    stats["images_after_per_image_cap"] = len(grouped)

    # Same spatial geometry as Resize(336) -> CenterCrop(336, 336).
    mask_resize = Resize(IMAGE_SIZE, interpolation=InterpolationMode.NEAREST)
    center_crop = CenterCrop((IMAGE_SIZE, IMAGE_SIZE))

    # Cache by image + annotation, since multiple prompts may share a target.
    ratio_cache = {}
    kept = []
    excluded = []

    for item in tqdm(capped, desc="Checking centre-crop visibility"):
        cache_key = (item["image_id"], item["ann_id"])

        if cache_key not in ratio_cache:
            image_path = images_dir / item["file_name"]
            if not image_path.exists():
                stats["missing_image_files"] += 1
                rejected = dict(item)
                rejected["exclusion_reason"] = "missing_image"
                excluded.append(rejected)
                continue

            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
                ratio_cache[cache_key] = retained_mask_ratio(
                    image, ann_by_id[item["ann_id"]],
                    mask_resize, center_crop
                )

        ratio = ratio_cache[cache_key]
        prepared = dict(item)
        prepared["retained_ratio"] = ratio
        prepared["outside_crop_ratio"] = 1.0 - ratio

        # Strict comparison: exactly 50% retained is kept; below 50% is excluded.
        if ratio < args.threshold:
            prepared["exclusion_reason"] = (
                f"retained_ratio_below_{args.threshold:.2f}"
            )
            excluded.append(prepared)
        else:
            kept.append(prepared)

    stats["unique_image_annotation_masks_checked"] = len(ratio_cache)
    stats["kept_after_crop_filter"] = len(kept)
    stats["excluded_after_crop_filter"] = len(excluded)

    # Persist manifest and audit trail.
    manifest_json = output_dir / "benchmark_manifest.json"
    manifest_csv = output_dir / "benchmark_manifest.csv"
    excluded_csv = output_dir / "excluded_samples.csv"
    metadata_json = output_dir / "metadata.json"

    with manifest_json.open("w") as f:
        json.dump(kept, f, indent=2)
    pd.DataFrame(kept).to_csv(manifest_csv, index=False)
    pd.DataFrame(excluded).to_csv(excluded_csv, index=False)

    metadata = {
        "dataset_root": str(dataset_root),
        "images_dir": str(images_dir),
        "image_size": IMAGE_SIZE,
        "prompt_filter": "pure absolute_spatial using PROMPT_PATTERNS in script",
        "annotation_filter": "exactly one matched COCO annotation per ref record",
        "max_per_image": args.max_per_image,
        "random_seed": args.seed,
        "minimum_retained_ratio": args.threshold,
        "crop_exclusion_rule": (
            f"exclude retained_ratio < {args.threshold}; at 0.50 this "
            "excludes samples with more than 50% of resized mask area "
            "outside the centre crop"
        ),
        "counts": dict(stats),
        "kept_samples": len(kept),
        "excluded_samples": len(excluded),
    }
    with metadata_json.open("w") as f:
        json.dump(metadata, f, indent=2)

    print("\n========== PREPARATION SUMMARY ==========")
    for key, value in stats.items():
        print(f"{key}: {value}")
    print(f"\nFinal samples: {len(kept)}")
    print(f"Excluded samples: {len(excluded)}")
    print(f"Output directory: {output_dir}")
    print(f"  {manifest_json}")
    print(f"  {manifest_csv}")
    print(f"  {excluded_csv}")
    print(f"  {metadata_json}")


if __name__ == "__main__":
    main()
