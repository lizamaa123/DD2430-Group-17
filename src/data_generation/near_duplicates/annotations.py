"""
Shared helpers for reviewing duplicate annotations: two annotations of the
same item in one scene whose boxes overlap. Either it is the same physical
object annotated twice (an annotation error), or two real copies of the item
standing close together / behind each other.

Box overlap is the IoU (intersection over union) of the two bounding boxes,
see download_DeepFurniture._box_iou. The raw annotations are used here (no
cleanup), so the review sees every annotation.

There are two sets of pairs: a random SAMPLE per IoU band (to see how the
categories behave) and ALL pairs above a per-category limit
(REVIEW_ALL_MIN_IOU), which are all labelled by hand; only the pairs
labelled duplicate are dropped (write_duplicate_annotations.py).

Not meant to be run; imported by the review / analysis / write scripts.
"""

import csv
import os
import random
import sys
from collections import defaultdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_generation import download_DeepFurniture as deepfurniture  # noqa: E402
from src.data_generation.near_duplicates import pairs as P  # noqa: E402

SAMPLE_PATH = os.path.join(P.OUTPUT_DIR, "annotation_review_sample.csv")
REVIEWS_PATH = os.path.join(P.OUTPUT_DIR, "annotation_reviews.csv")

# Box-IoU bands the sample is drawn from, PER_BAND pairs each. Below 0.3
# almost all pairs are clearly separate objects (26k of the ~29k same-item
# pairs don't overlap at all).
BANDS = [(0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
PER_BAND = 15
SEED = 42

# Every pair at or above this box IoU is reviewed by hand (review_annotations.py
# with MODE = "all"); below it nothing is dropped. First set from the sample
# (lowest duplicates: lamp 0.40, other 0.70, chair 0.73; 45 reviewed chair
# pairs below 0.65 were all separate, of ~1,700). The full review then found
# duplicates down to lamp 0.25 and other 0.44, so the lamp and other limits
# were lowered by 0.1 to check the boundary.
REVIEW_ALL_MIN_IOU = {"Chair#Stool": 0.65, "Lamp": 0.1, "default": 0.3}

LABELS = {
    "1": "duplicate",  # the same physical object annotated twice
    "2": "separate",   # two real copies of the item
    "s": "skip",       # can't tell
}

FIELDS = ["scene_id", "index_a", "index_b", "furniture_id", "category", "iou", "band"]


def load_raw_scenes():
    """Every scene's raw instances (duplicate annotations kept), exact-duplicate scenes left out."""
    return deepfurniture._load_scene_items(deepfurniture.DATA_DIR, keep_duplicate_annotations=True)


def find_annotation_pairs(scenes, min_iou):
    """
    Every pair of annotations of the same item in the same scene with box
    IoU >= min_iou.

    Args:
        scenes: Dict scene_id -> raw list of instances.
        min_iou: Threshold in [0, 1].

    Returns:
        List of dicts with the FIELDS (band set for values inside BANDS,
        else None). index_a < index_b are positions in the scene's list.
    """
    found = []
    for scene_id, instances in scenes.items():
        by_item = defaultdict(list)
        for index, instance in enumerate(instances):
            by_item[instance["furniture_id"]].append(index)
        for furniture_id, indices in by_item.items():
            for i, index_a in enumerate(indices):
                for index_b in indices[i + 1:]:
                    iou = deepfurniture._box_iou(instances[index_a]["box"], instances[index_b]["box"])
                    if iou >= min_iou:
                        band = P.band_of(iou, BANDS)
                        found.append({
                            "scene_id": scene_id, "index_a": index_a, "index_b": index_b,
                            "furniture_id": furniture_id, "category": instances[index_a]["category"],
                            "iou": iou, "band": None if band is None else P.band_name(band, BANDS),
                        })
    return found


def pairs_to_review_all(scenes, limits=REVIEW_ALL_MIN_IOU, seed=SEED):
    """
    Every same-item pair with box IoU >= its category's limit, in a random
    order (seed), so categories and IoUs are mixed while reviewing.

    Args:
        scenes: Dict scene_id -> raw list of instances.
        limits: Dict category -> IoU limit, with "default" for the rest
            (None: never reviewed).
        seed: Random seed for the order.

    Returns:
        List of dicts with the FIELDS (band None outside BANDS).
    """
    lowest = min(value for value in limits.values() if value is not None)
    found = []
    for pair in find_annotation_pairs(scenes, lowest):
        limit = deepfurniture._annotation_min_iou(pair["category"], limits)
        if limit is not None and pair["iou"] >= limit:
            found.append(pair)
    found.sort(key=pair_key)
    random.Random(seed).shuffle(found)
    return found


def load_or_draw_sample(scenes, path=SAMPLE_PATH):
    """
    The review sample: read from path if it exists, else PER_BAND random
    pairs per band (SEED), shuffled, saved to path.

    Args:
        scenes: Dict scene_id -> raw list of instances (only used to draw).
        path: The sample CSV.

    Returns:
        List of dicts with the FIELDS (index_a, index_b int; iou float).
    """
    if os.path.exists(path):
        with open(path, newline="") as f:
            return [{**row, "index_a": int(row["index_a"]), "index_b": int(row["index_b"]), "iou": float(row["iou"])}
                    for row in csv.DictReader(f)]

    by_band = defaultdict(list)
    for pair in find_annotation_pairs(scenes, BANDS[0][0]):
        if pair["band"] is not None:
            by_band[pair["band"]].append(pair)
    rng = random.Random(SEED)
    sample = []
    for index in range(len(BANDS)):
        candidates = by_band[P.band_name(index, BANDS)]
        sample += rng.sample(candidates, k=min(PER_BAND, len(candidates)))
    rng.shuffle(sample)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in sample:
            writer.writerow({**row, "iou": f"{row['iou']:.4f}"})
    print(f"Drew {len(sample)} annotation pairs and saved them to {path}")
    return sample


def pair_key(pair):
    """(scene_id, index_a, index_b) as strings, the key used in the reviews CSV."""
    return (pair["scene_id"], str(pair["index_a"]), str(pair["index_b"]))


def read_reviews(path=REVIEWS_PATH):
    """
    The hand labels so far.

    Returns:
        Dict (scene_id, index_a, index_b) -> label (strings). Later rows win.
    """
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {(row["scene_id"], row["index_a"], row["index_b"]): row["label"] for row in csv.DictReader(f)}


def append_review(pair, label, path=REVIEWS_PATH):
    """Add one label to the reviews CSV (creating it with a header if needed)."""
    new_file = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["scene_id", "index_a", "index_b", "label"])
        writer.writerow([*pair_key(pair), label])
