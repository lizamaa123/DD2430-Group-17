"""
Choose which near-duplicate scenes to remove (the same room from another
view, or with a few items swapped) and write them to
src/data_generation/deepfurniture_near_duplicate_scenes.txt.

Two scenes are near duplicates if their item overlap is at least
REMOVE_MIN_OVERLAP and they share at least MIN_SHARED distinct items (chosen
with review_pairs.py + analyse_reviews.py).
Which scene of a near-duplicate set is removed is decided by random greedy:
go through the scenes in a random order (SEED) and keep a scene unless it is
a near duplicate of a scene already kept. So:
  - nothing about a scene (size, room type, ...) decides whether it is
    kept, only the random order;
  - a scene is only removed if it is a near duplicate of a kept scene, so
    chains of similar scenes don't snowball (unlike "one per connected
    group"), and every removed scene has a kept twin, written as kept=.
For comparison it also prints how many would be removed when always keeping
the scene with the fewest near duplicates first (fewest removals, but
systematic), and how the removed scenes differ from the kept ones.

The list is NOT applied everywhere like deepfurniture_excluded_scenes.txt:
only build_deepfurniture_rooms.py reads it, to write a second rooms file
without these scenes. No files are deleted.

How to use: set REMOVE_MIN_OVERLAP, run with DRY_RUN = True to see the
numbers, then with DRY_RUN = False to write the list.
"""

import datetime
import heapq
import json
import os
import random
import sys
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.data_generation.near_duplicates import pairs as P  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

# Item overlap at or above which two scenes count as the same room. Must be
# set (from analyse_reviews.py) before running.
REMOVE_MIN_OVERLAP = None
# Minimum number of shared distinct items (0: overlap only). Small rooms reach
# a high overlap by sharing just 2 items; in the review those were mostly
# different rooms.
MIN_SHARED = 0
# Categories left out when computing the overlap, e.g. ("Door", "Curtain",
# "Lamp"), if analyse_reviews.py shows that separates the labels better.
IGNORE_CATEGORIES = ()
MIN_ITEMS = P.MIN_ITEMS
SEED = 42

DRY_RUN = True

# For comparing removed and kept scenes by room type. None: skip that part.
ROOMS_PATH = os.path.join(REPO_ROOT, "data", "deepfurniture", "deepfurniture_rooms.json")

# ===========================================================================


def random_greedy(graph, seed=SEED):
    """
    Random greedy removal (see the top of the file).

    Args:
        graph: Dict scene_id -> {near-duplicate scene_id: overlap}.
        seed: Random seed for the order.

    Returns:
        Dict removed scene_id -> (kept scene_id, overlap): the most similar
        kept near duplicate.
    """
    order = sorted(graph)
    random.Random(seed).shuffle(order)
    kept, removed = set(), {}
    for scene_id in order:
        kept_twins = [other for other in graph[scene_id] if other in kept]
        if kept_twins:
            twin = max(kept_twins, key=lambda other: (graph[scene_id][other], other))
            removed[scene_id] = (twin, graph[scene_id][twin])
        else:
            kept.add(scene_id)
    return removed


def fewest_first_count(graph):
    """
    How many scenes are removed when always keeping the remaining scene with
    the fewest remaining near duplicates (a standard heuristic for removing
    as few as possible). Only used for comparison.

    Args:
        graph: Dict scene_id -> {near-duplicate scene_id: overlap}.

    Returns:
        int.
    """
    degree = {scene_id: len(others) for scene_id, others in graph.items()}
    heap = [(d, scene_id) for scene_id, d in degree.items()]
    heapq.heapify(heap)
    remaining, removed = set(graph), 0
    while heap:
        d, scene_id = heapq.heappop(heap)
        if scene_id not in remaining or d != degree[scene_id]:
            continue
        remaining.discard(scene_id)
        for twin in graph[scene_id]:
            if twin not in remaining:
                continue
            remaining.discard(twin)
            removed += 1
            for other in graph[twin]:
                if other in remaining:
                    degree[other] -= 1
                    heapq.heappush(heap, (degree[other], other))
    return removed


def compare_removed_and_kept(scenes, removed, graph, rooms_path=ROOMS_PATH):
    """
    Print how the removed scenes differ from the kept ones: size, room
    type and item categories. "kept, twin" are the kept scenes that have a
    near duplicate: removed vs kept-twin shows the effect of the random
    choice, kept-twin vs kept-all shows which rooms have near duplicates.

    Args:
        scenes: Dict scene_id -> list of instances.
        removed: Removed scene ids.
        graph: Dict scene_id -> {near-duplicate scene_id: overlap}.
        rooms_path: deepfurniture_rooms.json for room types, or None.

    Returns:
        None.
    """
    groups = {
        "removed": [s for s in scenes if s in removed],
        "kept, twin": [s for s in scenes if s in graph and s not in removed],
        "kept, all": [s for s in scenes if s not in removed],
    }

    print("\nRemoved vs kept scenes:")
    for name, ids in groups.items():
        sizes = sorted(len(scenes[s]) for s in ids)
        print(f"  {name:<10} n={len(ids):>6}  items: mean {sum(sizes) / len(sizes):5.1f}, median {sizes[len(sizes) // 2]}")

    if rooms_path and os.path.exists(rooms_path):
        with open(rooms_path) as f:
            room_type = {room["room_id"]: room["room_type"] for room in json.load(f)}
        counts = {name: Counter(room_type.get(s) for s in ids) for name, ids in groups.items()}
        print(f"  {'room type':<16}" + "".join(f"{name:>12}" for name in groups))
        for label in sorted(counts["kept, all"], key=lambda t: -counts["kept, all"][t]):
            print(f"  {str(label):<16}" + "".join(f"{counts[name][label] / max(len(ids), 1):>12.1%}"
                                                  for name, ids in groups.items()))
        print("  (share of each group; the room types come from the room-labelling run)")

    counts = {name: Counter(i["category"] for s in ids for i in scenes[s]) for name, ids in groups.items()}
    print(f"  {'item category':<16}" + "".join(f"{name:>12}" for name in groups))
    for category in sorted(counts["kept, all"], key=lambda c: -counts["kept, all"][c]):
        print(f"  {category:<16}" + "".join(f"{counts[name][category] / max(sum(counts[name].values()), 1):>12.1%}"
                                            for name in groups))
    print("  (share of all item instances in each group)")


def write_list(removed, path=P.NEAR_DUPLICATES_PATH):
    """
    Write the removed scenes, one per line with the kept twin and overlap,
    and the settings in the header.

    Args:
        removed: Dict removed scene_id -> (kept scene_id, overlap).
        path: Output .txt.

    Returns:
        None.
    """
    with open(path, "w") as f:
        f.write("# Near-duplicate scenes (same room, another view or a few items swapped).\n")
        f.write("# NOT excluded everywhere: only build_deepfurniture_rooms.py reads this, to write a\n")
        f.write("# rooms file without them. Written by near_duplicates/remove_near_duplicates.py on\n")
        f.write(f"# {datetime.date.today()} with REMOVE_MIN_OVERLAP={REMOVE_MIN_OVERLAP}, MIN_SHARED={MIN_SHARED}, "
                f"IGNORE_CATEGORIES={list(IGNORE_CATEGORIES)}, MIN_ITEMS={MIN_ITEMS}, SEED={SEED}.\n")
        f.write("# Format: removed scene_id  # kept=<its near duplicate that is kept> overlap=<item overlap>\n")
        for scene_id in sorted(removed):
            kept, value = removed[scene_id]
            f.write(f"{scene_id}  # kept={kept} overlap={value:.2f}\n")


def main():
    """Run with the SETTINGS at the top of this file."""
    if REMOVE_MIN_OVERLAP is None:
        raise ValueError("Set REMOVE_MIN_OVERLAP first (see analyse_reviews.py).")

    scenes = P.load_scenes()
    graph = P.neighbours(P.find_pairs(scenes, REMOVE_MIN_OVERLAP, MIN_ITEMS, IGNORE_CATEGORIES, MIN_SHARED))
    removed = random_greedy(graph)

    print(f"Near-duplicate pairs (overlap >= {REMOVE_MIN_OVERLAP}, shared items >= {MIN_SHARED}"
          f"{', without ' + ', '.join(IGNORE_CATEGORIES) if IGNORE_CATEGORIES else ''}): "
          f"{sum(len(others) for others in graph.values()) // 2}, involving {len(graph)} scenes")
    print(f"Random greedy removes {len(removed)} of {len(scenes)} scenes, leaving {len(scenes) - len(removed)}.")
    print(f"For comparison, keeping the scene with the fewest near duplicates first would remove "
          f"{fewest_first_count(graph)}.")

    compare_removed_and_kept(scenes, removed, graph)

    if DRY_RUN:
        print("\nDry run: nothing written. Set DRY_RUN = False to write the list.")
        return
    write_list(removed)
    print(f"\nWrote {len(removed)} scenes to {P.NEAR_DUPLICATES_PATH}. "
          "Now run build_deepfurniture_rooms.py (with GROUP_MIN_OVERLAP <= REMOVE_MIN_OVERLAP and "
          "GROUP_MIN_SHARED <= MIN_SHARED).")


if __name__ == "__main__":
    main()
