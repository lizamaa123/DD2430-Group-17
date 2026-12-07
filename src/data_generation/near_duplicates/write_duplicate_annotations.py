"""
Turn the hand labels from review_annotations.py into the list of duplicate
annotations that every scene loader drops:
src/data_generation/deepfurniture_duplicate_annotations.txt (tracked).

For every pair labelled duplicate, the later annotation of the two is
listed. Pairs labelled separate or skip are kept. Pairs below
annotations.REVIEW_ALL_MIN_IOU are never dropped unless you labelled them
duplicate in the sample. It refuses to write while pairs at or above the
limits are unlabelled (set ALLOW_UNLABELLED to write anyway).

Prints what the list changes: annotations dropped per category, scenes
changed, and scenes that become exact duplicates of another scene. Remove
those by rerunning delete_duplicate_scenes in download_DeepFurniture.py
(dry run first), then rebuild the rooms files.

How to use: finish review_annotations.py with MODE = "all", run this file
with DRY_RUN = True, then with DRY_RUN = False.
"""

import datetime
import os
import sys
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_generation import download_DeepFurniture as deepfurniture  # noqa: E402
from src.data_generation.near_duplicates import annotations as A  # noqa: E402
from src.data_generation.near_duplicates import pairs as P  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

DRY_RUN = True
ALLOW_UNLABELLED = False  # write even if some pairs above the limits have no label

# ===========================================================================


def duplicate_rows(scenes, reviews):
    """
    The annotations to drop: the later one of every pair labelled duplicate.

    Args:
        scenes: Dict scene_id -> raw list of instances.
        reviews: Dict (scene_id, index_a, index_b) -> label (strings).

    Returns:
        Dict (scene_id, index) -> dict with "furniture_id", "category",
        "duplicate_of" and "iou".
    """
    rows = {}
    for (scene_id, index_a, index_b), label in sorted(reviews.items()):
        if label != "duplicate" or scene_id not in scenes:
            continue
        index_a, index_b = int(index_a), int(index_b)
        instances = scenes[scene_id]
        rows[(scene_id, index_b)] = {
            "furniture_id": instances[index_b]["furniture_id"],
            "category": instances[index_b]["category"],
            "duplicate_of": index_a,
            "iou": deepfurniture._box_iou(instances[index_a]["box"], instances[index_b]["box"]),
        }
    return rows


def report(scenes, rows):
    """Print what dropping rows changes. Returns nothing."""
    cleaned = {
        scene_id: [i for index, i in enumerate(instances) if (scene_id, index) not in rows]
        for scene_id, instances in scenes.items()
    }
    per_category = Counter(row["category"] for row in rows.values())
    changed = len({scene_id for scene_id, _ in rows})
    _, before = deepfurniture._find_duplicate_groups(scenes, P.MIN_ITEMS)
    _, after = deepfurniture._find_duplicate_groups(cleaned, P.MIN_ITEMS)
    new_duplicates = sum(len(g) - 1 for g in after) - sum(len(g) - 1 for g in before)
    print(f"Annotations to drop: {len(rows)} ({', '.join(f'{c} {n}' for c, n in per_category.most_common())})")
    print(f"Scenes changed: {changed}; scenes that become exact duplicates of another scene: {new_duplicates}")


def write_list(rows, path=deepfurniture.DUPLICATE_ANNOTATIONS_PATH):
    """Write the list (sorted, with the settings in the header)."""
    with open(path, "w") as f:
        f.write("# Duplicate annotations (the same item annotated twice at the same place), dropped by every\n")
        f.write("# DeepFurniture scene loader. Labelled by hand with near_duplicates/review_annotations.py;\n")
        f.write(f"# written by near_duplicates/write_duplicate_annotations.py on {datetime.date.today()}.\n")
        f.write(f"# Every same-item pair with box IoU >= {A.REVIEW_ALL_MIN_IOU} was reviewed.\n")
        f.write("# Format: scene_id index furniture_id  # duplicate of <index> (category, box IoU)\n")
        for (scene_id, index), row in sorted(rows.items()):
            f.write(f"{scene_id} {index} {row['furniture_id']}  # duplicate of {row['duplicate_of']} "
                    f"({row['category']}, box IoU {row['iou']:.2f})\n")


def main():
    """Run with the SETTINGS at the top of this file."""
    scenes = A.load_raw_scenes()
    reviews = A.read_reviews()
    to_review = A.pairs_to_review_all(scenes)
    unlabelled = [pair for pair in to_review if A.pair_key(pair) not in reviews]
    skipped = [pair for pair in to_review if reviews.get(A.pair_key(pair)) == "skip"]
    print(f"Pairs at or above the limits {A.REVIEW_ALL_MIN_IOU}: {len(to_review)}; "
          f"unlabelled: {len(unlabelled)}; skipped (kept): {len(skipped)}")

    rows = duplicate_rows(scenes, reviews)
    report(scenes, rows)

    if unlabelled and not ALLOW_UNLABELLED:
        print(f"\n{len(unlabelled)} pairs have no label yet: finish review_annotations.py (MODE = 'all') "
              "or set ALLOW_UNLABELLED = True. Nothing written.")
        return
    if DRY_RUN:
        print("\nDry run: nothing written. Set DRY_RUN = False to write the list.")
        return
    write_list(rows)
    print(f"\nWrote {len(rows)} annotations to {deepfurniture.DUPLICATE_ANNOTATIONS_PATH}. Next: rerun "
          "delete_duplicate_scenes (dry run first) in download_DeepFurniture.py, then the rooms files.")


if __name__ == "__main__":
    main()
