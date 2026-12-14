
import os
import json
import re
import random
import numpy as np

from PIL import Image, ImageDraw
from collections import Counter, defaultdict
from itertools import combinations


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE = "/storage/datasets/gRefCOCO"
ANNOTATION_DIR = os.path.join(BASE, "grefcoco")
IMAGE_DIR = os.path.join(BASE, "images/train2014")

GREF_PATH = os.path.join(ANNOTATION_DIR, "grefs(unc).json")
INSTANCES_PATH = os.path.join(ANNOTATION_DIR, "instances.json")

RANDOM_SEED = 42
MAX_EXPRESSIONS_PER_IMAGE = 10


# ============================================================
# 2. LOAD DATASETS
# ============================================================

with open(GREF_PATH, "r") as f:
    grefs = json.load(f)

with open(INSTANCES_PATH, "r") as f:
    instances = json.load(f)

annotations = instances["annotations"]

# Lookup tables
ref_by_id = {
    ref["ref_id"]: ref
    for ref in grefs
}

ann_by_id = {
    ann["id"]: ann
    for ann in annotations
}


# ============================================================
# 3. VALIDATE REFERRING EXPRESSIONS AND ANNOTATIONS
# ============================================================

total_refs = len(grefs)
total_ann_ids = 0
missing_ann_ids = 0
image_mismatches = 0
multi_target_refs = 0
no_target_refs = 0

for ref in grefs:

    ann_ids = ref["ann_id"]

    total_ann_ids += len(ann_ids)

    if len(ann_ids) > 1:
        multi_target_refs += 1

    if ref["no_target"]:
        no_target_refs += 1

    for ann_id in ann_ids:

        ann = ann_by_id.get(ann_id)

        if ann is None:
            missing_ann_ids += 1

        elif ann["image_id"] != ref["image_id"]:
            image_mismatches += 1


# print("Total referring expressions:", total_refs)
# print("Total referenced annotation IDs:", total_ann_ids)
# print("Missing annotation IDs:", missing_ann_ids)
# print("Image ID mismatches:", image_mismatches)
# print("Multiple-target expressions:", multi_target_refs)
# print("No-target expressions:", no_target_refs)


# ============================================================
# 4. PROMPT CLASSIFICATION
# ============================================================

PROMPT_PATTERNS = {

    "absolute_spatial": [
        r"\b(on the )?left\b",
        r"\b(on the )?right\b",
        r"\b(top|bottom|center|middle)\b",
        r"\bupper\b",
        r"\blower\b",
    ],

    "relative_spatial": [
        r"\bnext to\b",
        r"\bnear\b",
        r"\bbeside\b",
        r"\bbehind\b",
        r"\bin front of\b",
        r"\bto the left of\b",
        r"\bto the right of\b",
        r"\babove\b",
        r"\bbelow\b",
        r"\bbetween\b",
        r"\binside\b",
        r"\bunder\b",
        r"\bover\b",
    ],

    "appearance": [
        r"\b(red|blue|green|yellow|black|white)\b",
        r"\b(big|small|large|little|tall|short)\b",
        r"\bwearing\b",
        r"\bwith\b",
    ],

    "action_interaction": [
        r"\bholding\b",
        r"\briding\b",
        r"\bcarrying\b",
        r"\bsitting\b",
        r"\bstanding\b",
        r"\bwalking\b",
        r"\bplaying\b",
        r"\blooking\b",
        r"\bfeeding\b",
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


# Classify all referring expressions
classified_prompts = []

for ref in grefs:

    for sentence in ref["sentences"]:

        prompt = sentence["raw"]
        labels = classify_prompt(prompt)

        classified_prompts.append({
            "ref_id": ref["ref_id"],
            "image_id": ref["image_id"],
            "prompt": prompt,
            "labels": labels
        })


# ============================================================
# 5. PROMPT CATEGORY STATISTICS
# ============================================================

category_counts = Counter()

for item in classified_prompts:
    category_counts.update(item["labels"])


# print("Prompt category frequencies:")
# for category, count in category_counts.most_common():
#     print(f"{category:25s}: {count}")


# ============================================================
# 6. CATEGORY CO-OCCURRENCES
# ============================================================

pair_counts = Counter()

for item in classified_prompts:

    labels = [
        label for label in item["labels"]
        if label != "compositional"
    ]

    for a, b in combinations(sorted(labels), 2):
        pair_counts[(a, b)] += 1


# print("Category co-occurrences:")
# for (a, b), count in pair_counts.most_common():
#     print(f"{a:25s} + {b:25s}: {count}")


# ============================================================
# 7. COMPOSITIONALITY ANALYSIS
# ============================================================

dimension_counts = Counter()

for item in classified_prompts:

    labels = [
        label for label in item["labels"]
        if label != "compositional"
    ]

    dimension_counts[len(labels)] += 1


semantic_labels = [
    "absolute_spatial",
    "relative_spatial",
    "appearance",
    "action_interaction"
]

# Extract prompts containing multiple semantic dimensions
compositional_prompts = []

for item in classified_prompts:

    labels = set(item["labels"]) - {
        "compositional",
        "object_or_other"
    }

    if len(labels) > 1:

        compositional_prompts.append({
            **item,
            "semantic_labels": labels
        })


# Pairwise intersections
pairwise_intersections = Counter()

for item in compositional_prompts:

    for pair in combinations(
        sorted(item["semantic_labels"]), 2
    ):
        pairwise_intersections[pair] += 1


# print("Pairwise intersections:")
# for pair, count in pairwise_intersections.most_common():
#     print(f"{pair[0]:25s} ∩ {pair[1]:25s}: {count}")


# ============================================================
# 8. PURE ABSOLUTE-SPATIAL PROMPTS
# ============================================================

pure_absolute_refs = [
    item for item in classified_prompts
    if set(item["labels"]) == {"absolute_spatial"}
]


# ============================================================
# 9. VALIDATE ABSOLUTE-SPATIAL ANNOTATIONS
# ============================================================

total = len(pure_absolute_refs)

valid = 0
missing = 0
no_target = 0

for item in pure_absolute_refs:

    ref = ref_by_id[item["ref_id"]]

    if ref["no_target"]:
        no_target += 1
        continue

    matched = [
        ann_by_id[ann_id]
        for ann_id in ref["ann_id"]
        if ann_id in ann_by_id
    ]

    if matched:
        valid += 1
    else:
        missing += 1


# print("Pure absolute-spatial prompts:", total)
# print("With valid annotations:", valid)
# print("Without valid annotations:", missing)
# print("Marked no_target:", no_target)


# ============================================================
# 10. SEGMENTATION MASK GENERATION
# ============================================================

def create_union_mask(image_size, annotations):
    """
    Create a binary union mask from polygon annotations.

    Args:
        image_size: (width, height)
        annotations: List of COCO annotation dictionaries

    Returns:
        Binary numpy mask of shape (height, width).
    """

    width, height = image_size

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for ann in annotations:

        segmentation = ann["segmentation"]

        # Polygon segmentation
        if isinstance(segmentation, list):

            for polygon in segmentation:

                if len(polygon) >= 6:

                    points = [
                        (polygon[i], polygon[i + 1])
                        for i in range(0, len(polygon), 2)
                    ]

                    draw.polygon(points, fill=1)

    return np.array(mask, dtype=bool)


# ============================================================
# 11. FILTER SINGLE-ANNOTATION ENTRIES
# ============================================================

single_mask_refs = []

for item in pure_absolute_refs:

    ref = ref_by_id[item["ref_id"]]

    if ref["no_target"]:
        continue

    matched_annotations = [
        ann_by_id[ann_id]
        for ann_id in ref["ann_id"]
        if ann_id in ann_by_id
    ]

    if len(matched_annotations) == 1:

        single_mask_refs.append({
            **item,
            "annotation": matched_annotations[0]
        })


# ============================================================
# 12. SEGMENTATION TYPE ANALYSIS
# ============================================================

segmentation_types = Counter()

for item in single_mask_refs:

    segmentation = item["annotation"]["segmentation"]

    if isinstance(segmentation, list):
        segmentation_types["polygon"] += 1

    elif isinstance(segmentation, dict):
        segmentation_types["RLE"] += 1

    else:
        segmentation_types["other"] += 1


# ============================================================
# 13. IMAGE AND EXPRESSION DISTRIBUTION
# ============================================================

image_to_entries = defaultdict(list)

for item in single_mask_refs:

    ref = ref_by_id[item["ref_id"]]

    image_to_entries[ref["image_id"]].append(item)


image_counts = Counter(
    len(entries)
    for entries in image_to_entries.values()
)


# ============================================================
# 14. LIMIT EXPRESSIONS PER IMAGE
# ============================================================

random.seed(RANDOM_SEED)

truncated_refs = []

for image_id, entries in image_to_entries.items():

    if len(entries) > MAX_EXPRESSIONS_PER_IMAGE:

        selected = random.sample(
            entries,
            MAX_EXPRESSIONS_PER_IMAGE
        )

    else:
        selected = entries.copy()

    truncated_refs.extend(selected)


# ============================================================
# 15. FINAL DATASET STATISTICS
# ============================================================

final_image_counts = Counter(
    ref_by_id[item["ref_id"]]["image_id"]
    for item in truncated_refs
)

benchmark_entries = len(truncated_refs)
unique_images = len(final_image_counts)

max_expressions = (
    max(final_image_counts.values())
    if final_image_counts else 0
)


# ============================================================
# 16. VERIFY IMAGE AVAILABILITY
# ============================================================

missing_images = []

for item in truncated_refs:

    ref = ref_by_id[item["ref_id"]]

    image_path = os.path.join(
        IMAGE_DIR,
        ref["file_name"]
    )

    if not os.path.isfile(image_path):
        missing_images.append(image_path)


# ============================================================
# 17. SUMMARY
# ============================================================

# print("\n========== DATASET SUMMARY ==========")
# print("Total referring expressions:", total_refs)
# print("Total classified prompts:", len(classified_prompts))
# print("Pure absolute-spatial prompts:", len(pure_absolute_refs))
# print("Single-annotation entries:", len(single_mask_refs))
# print("Benchmark entries:", benchmark_entries)
# print("Unique images:", unique_images)
# print("Maximum expressions per image:", max_expressions)
# print("Segmentation types:", segmentation_types)
# print("Missing images:", len(missing_images))
# print("=====================================")
