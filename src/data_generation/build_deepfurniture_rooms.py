"""
Turn the DeepFurniture scenes into rooms in the same format as
data/synthetic_rooms.json, so the same RoomDataset and models can be used
on both datasets:

    {"room_id": "DVD3HFDYEJI4OKYQBT3WKSY8",
     "room_type": "bedroom",
     "room_type_confidence": "high",
     "item_ids": [2880315, 2639579, 2823756, 3465459],
     "split": "train"}

- room_id:   the DeepFurniture scene id (a string, unlike the synthetic ints).
- room_type: the room type from room_labelling/run_room_labelling.py (Qwen
             looking at the scene image). Labels below MIN_CONFIDENCE become
             UNCERTAIN_ROOM_TYPE ("other"): checked by eye, those are mostly
             views of a ceiling, a bare wall or an empty room. None if
             ROOM_LABELS_PATH is None.
- room_type_confidence: the model's own confidence ("high", "medium",
             "low"), kept so the rule above can be changed later.
- item_ids:  the scene's furniture ids as ints, the same keys as the embedding
             files from image_to_text/build_texts.py. Repeated identical items
             are kept, and all categories (doors, lamps, ...) are kept.
             Duplicate annotations (the same item annotated twice at the same
             place) listed in deepfurniture_duplicate_annotations.txt are
             dropped.
- split:     random train/val/test split (80/10/10, seed 42, as
             room_generator.split_rooms), stratified by room type so each
             split has about the same share of every room type. Similar
             scenes (item overlap >= GROUP_MIN_OVERLAP with >= GROUP_MIN_SHARED
             shared items, see near_duplicates/) are kept in the same split,
             so no test room has a near copy in train.

Scenes listed in deepfurniture_excluded_scenes.txt (exact duplicates) are
left out. If near_duplicates/remove_near_duplicates.py has written
deepfurniture_near_duplicate_scenes.txt, a second file without those scenes
is written too (OUTPUT_PATH_NO_NEAR_DUPLICATES). It is the first file minus
those rooms, with the same splits, so results on the two are comparable.
The text version (short, caption, ...) is not part of this file: it is chosen
by which embeddings file is loaded together with it.

How to use: run this file. The settings are below.
"""

import json
import os
import random
import sys
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_generation.download_DeepFurniture import _drop_listed_annotations  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

SCENE_ITEMS_PATH = os.path.join(REPO_ROOT, "data", "deepfurniture", "data", "metadata", "scene_items.json")
EXCLUDED_SCENES_PATH = os.path.join(REPO_ROOT, "src", "data_generation", "deepfurniture_excluded_scenes.txt")
OUTPUT_PATH = os.path.join(REPO_ROOT, "data", "deepfurniture", "deepfurniture_rooms.json")

# Near duplicates chosen by near_duplicates/remove_near_duplicates.py. If the
# file exists, a second rooms file without them is written.
NEAR_DUPLICATES_PATH = os.path.join(REPO_ROOT, "src", "data_generation", "deepfurniture_near_duplicate_scenes.txt")
OUTPUT_PATH_NO_NEAR_DUPLICATES = os.path.join(
    REPO_ROOT, "data", "deepfurniture", "deepfurniture_rooms_no_near_duplicates.json"
)

# Optional: a caption file from run_captioning.py, to check that every item in
# the rooms has a description. Set to None to skip the check.
CAPTIONS_PATH = os.path.join(
    REPO_ROOT, "data", "deepfurniture", "image_to_text", "captions", "full_Qwen3.5-2B_full_v2.jsonl"
)

# The full run of room_labelling/run_room_labelling.py. None: room_type = None.
ROOM_LABELS_PATH = os.path.join(
    REPO_ROOT, "data", "deepfurniture", "room_labels", "labels", "full_Qwen3.5-2B_v1.jsonl"
)
# Labels with a lower confidence than this become UNCERTAIN_ROOM_TYPE.
# "high" keeps only high-confidence labels, "low" keeps every label.
MIN_CONFIDENCE = "high"
UNCERTAIN_ROOM_TYPE = "other"

# Same proportions and seed as room_generator.split_rooms.
TRAIN_FRACTION = 0.8
VAL_FRACTION = 0.1
TEST_FRACTION = 0.1
SEED = 42

# Every split gets about the same share of each room type.
STRATIFY_BY_ROOM_TYPE = True

# Scenes with item overlap >= GROUP_MIN_OVERLAP and >= GROUP_MIN_SHARED shared
# distinct items (chains included) go to the same split. Chosen with
# near_duplicates/analyse_reviews.py, looser than the removal rule
# (REMOVE_MIN_OVERLAP 0.4, MIN_SHARED 3), so every removed scene shares a split
# with its kept twin and most same-room pairs that removal misses do too.
# Without the shared-items condition, small rooms chain into huge groups
# (one of 344 rooms at overlap 0.4). None: every room is its own group.
GROUP_MIN_OVERLAP = 0.3
GROUP_MIN_SHARED = 3
GROUP_IGNORE_CATEGORIES = ()
GROUP_MIN_ITEMS = 3  # smaller scenes are never grouped

# ===========================================================================


def load_excluded_scenes(path):
    """
    Scene ids to leave out, read the same way as download_DeepFurniture.py.

    Args:
        path: The excluded-scenes .txt file (one scene id per line, # = comment).

    Returns:
        Set of scene ids.
    """
    with open(path) as f:
        lines = (line.strip() for line in f)
        return {line for line in lines if line and not line.startswith("#")}


CONFIDENCE_ORDER = ("low", "medium", "high")


def load_room_labels(path, min_confidence=MIN_CONFIDENCE, uncertain_room_type=UNCERTAIN_ROOM_TYPE):
    """
    Room type per scene from a run_room_labelling.py output file.

    Args:
        path: The .jsonl label file (one record per scene; the last record
            for a scene wins).
        min_confidence: "low", "medium" or "high". Labels below it become
            uncertain_room_type.
        uncertain_room_type: Room type given to uncertain labels.

    Returns:
        Dict scene_id -> (room_type, model confidence).
    """
    labels = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                if record["valid"]:
                    labels[record["scene_id"]] = (record["room_type"], record["confidence"])

    threshold = CONFIDENCE_ORDER.index(min_confidence)
    changed = 0
    for scene_id, (room_type, confidence) in labels.items():
        if confidence not in CONFIDENCE_ORDER or CONFIDENCE_ORDER.index(confidence) < threshold:
            if room_type != uncertain_room_type:
                changed += 1
            labels[scene_id] = (uncertain_room_type, confidence)
    print(f"Room labels: {len(labels)}, below {min_confidence!r} confidence changed to "
          f"{uncertain_room_type!r}: {changed}")
    return labels


def build_rooms(scene_items_path, excluded_scenes_path, room_labels=None):
    """
    One room per kept scene, without a split yet.

    Args:
        scene_items_path: DeepFurniture metadata/scene_items.json.
        excluded_scenes_path: The excluded-scenes .txt file.
        room_labels: Output of load_room_labels, or None for room_type = None.

    Returns:
        List of room dicts, sorted by room_id.
    """
    with open(scene_items_path) as f:
        scene_items = json.load(f)
    excluded = load_excluded_scenes(excluded_scenes_path)

    rooms = []
    for scene_id in sorted(scene_items):
        if scene_id in excluded:
            continue
        room_type, confidence = None, None
        if room_labels is not None:
            if scene_id not in room_labels:
                raise KeyError(f"Scene {scene_id} has no valid room label in the label file")
            room_type, confidence = room_labels[scene_id]
        rooms.append({
            "room_id": scene_id,
            "room_type": room_type,
            "room_type_confidence": confidence,
            "item_ids": [int(item["furniture_id"]) for item in _drop_listed_annotations(scene_id, scene_items[scene_id])],
        })

    print(f"Scenes in scene_items.json: {len(scene_items)}, excluded: {len(excluded)}, "
          f"kept: {len(rooms)}")
    return rooms


def similar_room_groups(rooms, scene_items_path, min_overlap, ignore_categories=(), min_items=3, min_shared=0):
    """
    Groups of rooms that must share a split: rooms linked by a chain of pairs
    with item overlap >= min_overlap and >= min_shared shared distinct items
    (see near_duplicates/pairs.find_pairs). Every other room is its own group.

    Args:
        rooms: List of room dicts.
        scene_items_path: DeepFurniture metadata/scene_items.json.
        min_overlap: Item overlap that links two scenes. None: no linking,
            every room is its own group.
        ignore_categories: Categories left out when computing the overlap.
        min_items: Scenes with fewer items are never grouped.
        min_shared: Minimum shared distinct items to link two scenes.

    Returns:
        List of lists of room ids.
    """
    room_ids = sorted(room["room_id"] for room in rooms)
    if min_overlap is None:
        return [[room_id] for room_id in room_ids]
    from src.data_generation.near_duplicates import pairs as P

    with open(scene_items_path) as f:
        scene_items = json.load(f)
    scenes = {scene_id: _drop_listed_annotations(scene_id, scene_items[scene_id]) for scene_id in room_ids}
    linked = P.deepfurniture._connected_groups(P.find_pairs(scenes, min_overlap, min_items, ignore_categories, min_shared))
    grouped = {room_id for group in linked for room_id in group}
    print(f"Similar-room groups: {len(grouped)} rooms in {len(linked)} groups (overlap >= {min_overlap}, "
          f"shared items >= {min_shared}, largest {max(map(len, linked), default=0)}), "
          f"{len(room_ids) - len(grouped)} rooms on their own")
    return linked + [[room_id] for room_id in room_ids if room_id not in grouped]


def split_rooms(rooms, groups, stratify=True, train=TRAIN_FRACTION, val=VAL_FRACTION, test=TEST_FRACTION, seed=SEED):
    """
    Random train/val/test split of whole groups (see similar_room_groups),
    stratified by room type: every split gets about the same share of each
    room type as the whole dataset.

    The groups are shuffled (seed) and then taken largest first (big groups
    are the hardest to place). Each group goes to the split that is furthest
    below its target for the room types in the group, measured relative to
    the target: sum over the group's rooms of (target - current) / target of
    that split and room type. Without stratify, all rooms count as one type
    and only the split sizes are balanced.

    Args:
        rooms: List of room dicts with "room_type".
        groups: List of lists of room ids, covering every room once.
        stratify: Balance room types (True) or only split sizes (False).
        train, val, test: Fractions, summing to 1.
        seed: Random seed.

    Returns:
        The rooms in a random order (by group), each with a "split" key.
    """
    assert abs(train + val + test - 1.0) < 1e-6
    fractions = {"train": train, "val": val, "test": test}
    type_of = {room["room_id"]: (str(room["room_type"]) if stratify else "all") for room in rooms}
    totals = Counter(type_of.values())
    target = {split: {t: fraction * n for t, n in totals.items()} for split, fraction in fractions.items()}
    current = {split: Counter() for split in fractions}

    groups = [list(group) for group in groups]
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)  # stable: random order within each size

    split_of = {}
    for group in groups:
        types = Counter(type_of[room_id] for room_id in group)

        def need(split):
            return sum(n * (target[split][t] - current[split][t]) / target[split][t]
                       for t, n in types.items() if target[split][t] > 0)

        split = max(fractions, key=need)
        current[split].update(types)
        for room_id in group:
            split_of[room_id] = split

    order = {room_id: index for index, room_id in enumerate(room_id for group in groups for room_id in group)}
    shuffled = sorted(rooms, key=lambda room: order[room["room_id"]])
    for room in shuffled:
        room["split"] = split_of[room["room_id"]]
    return shuffled


def check_twins_share_split(rooms, near_duplicates):
    """
    Warn about removed near duplicates whose kept twin is in another split
    (happens when GROUP_MIN_OVERLAP is None or higher than the removal
    threshold): in the file with near duplicates, such pairs leak across
    the split.

    Args:
        rooms: Room dicts with "split".
        near_duplicates: Dict removed scene_id -> kept scene_id.

    Returns:
        None.
    """
    split_of = {room["room_id"]: room["split"] for room in rooms}
    different = sum(
        1 for removed, kept in near_duplicates.items()
        if removed in split_of and kept in split_of and split_of[removed] != split_of[kept]
    )
    if different:
        print(f"WARNING: {different} of {len(near_duplicates)} removed near duplicates are in another split than "
              f"their kept twin. Set GROUP_MIN_OVERLAP <= the removal threshold to avoid this.")


def print_summary(rooms, captions_path=None):
    """Rooms per split, room sizes, and (optionally) items without a caption."""
    splits = Counter(room["split"] for room in rooms)
    print("Rooms per split: " + ", ".join(f"{s}={splits[s]}" for s in ("train", "val", "test")))

    sizes = sorted(len(room["item_ids"]) for room in rooms)
    print(f"Items per room: min={sizes[0]}, median={sizes[len(sizes) // 2]}, max={sizes[-1]}, "
          f"total={sum(sizes)}")
    print(f"Rooms with 1 item: {sizes.count(1)}, with 2 items: {sizes.count(2)}")

    repeated = sum(len(set(room["item_ids"])) < len(room["item_ids"]) for room in rooms)
    print(f"Rooms with a repeated identical item: {repeated}")

    by_split = {split: Counter(room["room_type"] for room in rooms if room["split"] == split)
                for split in ("train", "val", "test")}
    print(f"Room types per split (share of the split):\n  {'room type':<14}" +
          "".join(f"{split:>8}" for split in by_split) + f"{'all':>8}")
    overall = Counter(room["room_type"] for room in rooms)
    for room_type, _ in overall.most_common():
        cells = "".join(f"{by_split[s][room_type] / max(sum(by_split[s].values()), 1):>8.1%}" for s in by_split)
        print(f"  {str(room_type):<14}{cells}{overall[room_type] / len(rooms):>8.1%}")

    room_types = Counter(room["room_type"] for room in rooms)
    print("Room types:")
    for room_type, count in room_types.most_common():
        print(f"  {str(room_type):<14} {count:>6}  ({count / len(rooms):.1%})")

    if captions_path is None:
        return
    if not os.path.exists(captions_path):
        print(f"Caption file not found, skipping the caption check: {captions_path}")
        return
    captioned = set()
    with open(captions_path) as f:
        for line in f:
            record = json.loads(line)
            if record.get("valid"):
                captioned.add(int(record["furniture_id"]))
    room_items = {item_id for room in rooms for item_id in room["item_ids"]}
    missing = room_items - captioned
    print(f"Unique items in rooms: {len(room_items)}, without a valid caption: {len(missing)}")
    if missing:
        print(f"  e.g. {sorted(missing)[:10]}")


def main():
    """Run with the SETTINGS at the top of this file."""
    room_labels = load_room_labels(ROOM_LABELS_PATH) if ROOM_LABELS_PATH else None
    rooms = build_rooms(SCENE_ITEMS_PATH, EXCLUDED_SCENES_PATH, room_labels)
    groups = similar_room_groups(rooms, SCENE_ITEMS_PATH, GROUP_MIN_OVERLAP, GROUP_IGNORE_CATEGORIES,
                                 GROUP_MIN_ITEMS, GROUP_MIN_SHARED)
    rooms = split_rooms(rooms, groups, stratify=STRATIFY_BY_ROOM_TYPE and room_labels is not None)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(rooms, f, indent=2)
    print(f"Wrote {len(rooms)} rooms to {OUTPUT_PATH}")
    print_summary(rooms, CAPTIONS_PATH)

    if not os.path.exists(NEAR_DUPLICATES_PATH):
        print(f"\nNo near-duplicates file ({NEAR_DUPLICATES_PATH}), so no second rooms file.")
        return
    from src.data_generation.near_duplicates.pairs import read_near_duplicates

    near_duplicates = read_near_duplicates(NEAR_DUPLICATES_PATH)
    check_twins_share_split(rooms, near_duplicates)
    without = [room for room in rooms if room["room_id"] not in near_duplicates]
    with open(OUTPUT_PATH_NO_NEAR_DUPLICATES, "w") as f:
        json.dump(without, f, indent=2)
    print(f"\nWrote {len(without)} rooms ({len(rooms) - len(without)} near duplicates left out) "
          f"to {OUTPUT_PATH_NO_NEAR_DUPLICATES}")
    print_summary(without, CAPTIONS_PATH)


if __name__ == "__main__":
    main()
