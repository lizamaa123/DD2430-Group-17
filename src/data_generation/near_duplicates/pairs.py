"""
Shared helpers for the near-duplicate scripts in this folder: paths, the
hand-review labels, finding similar scene pairs, and drawing the review
sample.

Similarity between two scenes is the item overlap (Jaccard index) of their
distinct item ids, as in download_DeepFurniture._item_overlap:

    overlap = |A ∩ B| / |A ∪ B|

Exact duplicates (deepfurniture_excluded_scenes.txt) are already left out by
the loaders used here.

Not meant to be run; imported by the other files.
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

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Everything the scripts write goes here (data/ is git-ignored)...
OUTPUT_DIR = os.path.join(REPO_ROOT, "data", "deepfurniture", "near_duplicates")
SAMPLE_PATH = os.path.join(OUTPUT_DIR, "review_sample.csv")
REVIEWS_PATH = os.path.join(OUTPUT_DIR, "hand_reviews.csv")

# ...except the list of removed near duplicates, which is tracked like the
# exact-duplicate list. Unlike that list it is NOT applied everywhere: only
# build_deepfurniture_rooms.py reads it, to write a second rooms file.
NEAR_DUPLICATES_PATH = os.path.join(REPO_ROOT, "src", "data_generation", "deepfurniture_near_duplicate_scenes.txt")

# ---------------------------------------------------------------------------
# Review sample and labels
# ---------------------------------------------------------------------------

# Overlap bands the review sample is drawn from, PAIRS_PER_BAND each. The last
# band includes 1.0 (same distinct items, different number of repeats). The
# sample started at 0.4; 0.2-0.4 was added after the first review found
# almost half of the 0.4-0.5 pairs to be the same room. Bands missing from a
# saved sample are drawn and appended (load_or_draw_sample).
BANDS = [(0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
PAIRS_PER_BAND = 25
SAMPLE_SEED = 42

# Scenes with fewer items are ignored: small scenes overlap a lot by chance.
MIN_ITEMS = 3

# Key -> label in the hand review.
LABELS = {
    "1": "same_room_view",     # the same room seen from another angle
    "2": "same_room_swapped",  # the same room with a few items swapped
    "3": "same_room_both",     # the same room, another angle AND a few items swapped
    "4": "open_plan",          # different parts of one open space / adjoining rooms
    "5": "different",          # different rooms
    "s": "skip",               # can't tell / broken image
}
SAME_ROOM = ("same_room_view", "same_room_swapped", "same_room_both")  # -> remove one
SAME_SPLIT = SAME_ROOM + ("open_plan",)                # -> keep on one side of the split


def load_scenes():
    """
    Every scene's item list, exact duplicates left out.

    Returns:
        Dict scene_id -> list of instances (dicts with "furniture_id",
        "category", "styles", "box").
    """
    return deepfurniture._load_scene_items(deepfurniture.DATA_DIR)


def without_categories(scenes, ignore_categories):
    """
    The scenes with the items of some categories removed (e.g. doors, which
    rooms of one apartment share).

    Args:
        scenes: Dict scene_id -> list of instances.
        ignore_categories: Categories to drop. Empty: scenes are returned as is.

    Returns:
        Dict scene_id -> list of instances.
    """
    if not ignore_categories:
        return scenes
    ignore = set(ignore_categories)
    return {scene_id: [i for i in instances if i["category"] not in ignore] for scene_id, instances in scenes.items()}


def item_set(instances):
    """Distinct furniture ids of a scene."""
    return frozenset(instance["furniture_id"] for instance in instances)


def overlap(instances_a, instances_b):
    """Item overlap (Jaccard index of distinct items) of two scenes, in [0, 1]."""
    return deepfurniture._item_overlap(item_set(instances_a), item_set(instances_b))


def shared_items(instances_a, instances_b):
    """Number of distinct items two scenes have in common."""
    return len(item_set(instances_a) & item_set(instances_b))


def find_pairs(scenes, min_overlap, min_items=MIN_ITEMS, ignore_categories=(), min_shared=0):
    """
    Every pair of scenes with item overlap >= min_overlap (exact, see
    download_DeepFurniture._find_similar_pairs) and at least min_shared
    distinct items in common.

    Args:
        scenes: Dict scene_id -> list of instances.
        min_overlap: Threshold in (0, 1].
        min_items: Scenes with fewer items are ignored. With
            ignore_categories, counted after dropping those categories.
        ignore_categories: Categories left out before comparing.
        min_shared: Minimum number of shared distinct items. Small rooms
            reach a high overlap by sharing just 2 items (e.g. a door and
            a lamp), which in the review were mostly different rooms.

    Returns:
        List of (overlap, scene_id_a, scene_id_b), scene_id_a < scene_id_b.
    """
    scenes = without_categories(scenes, ignore_categories)
    found = deepfurniture._find_similar_pairs(scenes, min_overlap, min_items)
    if min_shared:
        found = [pair for pair in found if shared_items(scenes[pair[1]], scenes[pair[2]]) >= min_shared]
    return found


def neighbours(pairs):
    """
    Pairs as a graph.

    Args:
        pairs: Iterable of (overlap, scene_id_a, scene_id_b).

    Returns:
        Dict scene_id -> {similar scene_id: overlap}.
    """
    graph = defaultdict(dict)
    for value, scene_a, scene_b in pairs:
        graph[scene_a][scene_b] = value
        graph[scene_b][scene_a] = value
    return graph


def band_of(value, bands=BANDS):
    """Index into bands for a value, or None if below the lowest band (the last band includes its top)."""
    for index, (low, high) in enumerate(bands):
        if low <= value < high or (index == len(bands) - 1 and value == high):
            return index
    return None


def band_name(index, bands=BANDS):
    """E.g. '0.4-0.5'."""
    low, high = bands[index]
    return f"{low:.1f}-{high:.1f}"


def id_key(scene_id):
    """
    The part of a scene id that near-duplicate pairs share much more often
    than random pairs: the 9 characters before the "3P3..888" ending of the
    "L3D..." ids. Possibly a designer / apartment id; this is a hypothesis
    that analyse_reviews.py checks, not something DeepFurniture documents.

    Args:
        scene_id: DeepFurniture scene id.

    Returns:
        str, or None for ids of the other ("DVD...") format.
    """
    if scene_id.startswith("L3D") and scene_id.endswith("888") and len(scene_id) >= 17:
        return scene_id[-17:-8]
    return None


def same_id_key(scene_a, scene_b):
    """True/False whether two scenes share the id key, None if either has none."""
    key_a, key_b = id_key(scene_a), id_key(scene_b)
    if key_a is None or key_b is None:
        return None
    return key_a == key_b


def draw_sample(scenes, band_indices=None, per_band=PAIRS_PER_BAND, seed=SAMPLE_SEED):
    """
    Draw the pairs to review: per_band random pairs from each band, then
    shuffled so the bands are mixed while reviewing.

    Args:
        scenes: Dict scene_id -> list of instances.
        band_indices: Indices into BANDS to draw from. None: all.
        per_band: Pairs per band (fewer if a band has fewer).
        seed: Random seed.

    Returns:
        List of dicts with "scene_a", "scene_b", "overlap", "band".
    """
    band_indices = list(range(len(BANDS))) if band_indices is None else sorted(band_indices)
    by_band = defaultdict(list)
    for value, scene_a, scene_b in find_pairs(scenes, BANDS[band_indices[0]][0]):
        index = band_of(value)
        if index in band_indices:
            by_band[index].append((value, scene_a, scene_b))

    rng = random.Random(seed)
    sample = []
    for index in band_indices:
        chosen = rng.sample(by_band[index], k=min(per_band, len(by_band[index])))
        sample += [{"scene_a": a, "scene_b": b, "overlap": value, "band": band_name(index)} for value, a, b in chosen]
    rng.shuffle(sample)
    return sample


def load_or_draw_sample(scenes, path=SAMPLE_PATH):
    """
    The review sample: read from path if it exists, else drawn and saved
    there, so it stays the same even if the scene data changes later. Bands
    of BANDS that the saved sample has no pairs from are drawn and appended
    (so they come last in the review).

    Args:
        scenes: Dict scene_id -> list of instances (only used to draw).
        path: The sample CSV.

    Returns:
        List of dicts with "scene_a", "scene_b", "overlap" (float), "band".
    """
    sample = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            sample = [{**row, "overlap": float(row["overlap"])} for row in csv.DictReader(f)]
    have = {row["band"] for row in sample}
    missing = [index for index in range(len(BANDS)) if band_name(index) not in have]
    if not missing:
        return sample

    added = draw_sample(scenes, missing, seed=SAMPLE_SEED + len(sample))
    sample += added
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["scene_a", "scene_b", "overlap", "band"])
        writer.writeheader()
        for row in sample:
            writer.writerow({**row, "overlap": f"{row['overlap']:.4f}"})
    print(f"Drew {len(added)} pairs from bands {', '.join(band_name(i) for i in missing)} and saved them to {path}")
    return sample


def read_reviews(path=REVIEWS_PATH):
    """
    The hand labels so far.

    Args:
        path: The reviews CSV written by review_pairs.py.

    Returns:
        Dict (scene_a, scene_b) -> label. Later rows win (going back and
        relabelling appends a row).
    """
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {(row["scene_a"], row["scene_b"]): row["label"] for row in csv.DictReader(f)}


def append_review(scene_a, scene_b, label, path=REVIEWS_PATH):
    """Add one label to the reviews CSV (creating it with a header if needed)."""
    new_file = not os.path.exists(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["scene_a", "scene_b", "label"])
        writer.writerow([scene_a, scene_b, label])


def read_near_duplicates(path=NEAR_DUPLICATES_PATH):
    """
    The removed near duplicates written by remove_near_duplicates.py.

    Args:
        path: The near-duplicates .txt file (lines "scene_id  # kept=X overlap=0.83").

    Returns:
        Dict removed scene_id -> kept scene_id (None if the line has no
        kept=). Empty if the file doesn't exist.
    """
    if not os.path.exists(path):
        return {}
    removed = {}
    with open(path) as f:
        for line in f:
            scene_id, _, comment = line.partition("#")
            scene_id = scene_id.strip()
            if not scene_id:
                continue
            kept = next((word[len("kept="):] for word in comment.split() if word.startswith("kept=")), None)
            removed[scene_id] = kept
    return removed
