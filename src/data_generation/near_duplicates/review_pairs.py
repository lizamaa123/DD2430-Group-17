"""
Review similar scene pairs by hand, to choose the near-duplicate thresholds
(analyse_reviews.py).

Shows one pair at a time: both scene images on top, then their items in
three colour-coded blocks (shared, only in A, only in B; "A×2" means the item
appears twice in A). Press a key:
    1  same room, another view           -> one of them is removed
    2  same room, a few items swapped    -> one of them is removed
    3  same room, other view AND swapped -> one of them is removed
    4  open plan / adjoining areas       -> both kept, same side of the split
    5  different rooms                   -> nothing
    s  skip (can't tell / broken image)
    b  go back one pair and label it again
    q  quit (everything labelled so far is saved)

The pairs are PAIRS_PER_BAND random pairs from each overlap band in pairs.py
(seed 42), shuffled so the bands are mixed. The sample is saved the first
time to data/deepfurniture/near_duplicates/review_sample.csv and reused
after that. The overlap is hidden by default so it doesn't influence the
answer. Each key press is saved straight away to hand_reviews.csv in the same
folder; running the file again continues with the unlabelled pairs.

How to use: run this file (it opens a matplotlib window).
"""

import os
import sys
from collections import Counter

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.pyplot as plt  # noqa: E402

from src.data_generation import download_DeepFurniture as deepfurniture  # noqa: E402
from src.data_generation.near_duplicates import pairs as P  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

SHOW_OVERLAP = False  # show the item overlap in the title (off: no anchoring)
THUMBNAIL_COLUMNS = 10

# ===========================================================================

BLOCK_COLOURS = {"both": "black", "only A": "tab:blue", "only B": "tab:orange"}


def item_blocks(instances_a, instances_b):
    """
    The pair's distinct items split into shared / only A / only B.

    Args:
        instances_a, instances_b: The two scenes' instance lists.

    Returns:
        List of (block name, furniture_id, label text), shared items first.
    """
    count_a = Counter(i["furniture_id"] for i in instances_a)
    count_b = Counter(i["furniture_id"] for i in instances_b)
    category = {i["furniture_id"]: i["category"] for i in instances_a + instances_b}

    rows = []
    for block, ids in (
        ("both", count_a.keys() & count_b.keys()),
        ("only A", count_a.keys() - count_b.keys()),
        ("only B", count_b.keys() - count_a.keys()),
    ):
        for furniture_id in sorted(ids, key=lambda i: (category[i], i)):
            repeats = [f"{name}×{count[furniture_id]}" for name, count in (("A", count_a), ("B", count_b))
                       if count[furniture_id] > 1]
            label = category[furniture_id] + (f"\n{' '.join(repeats)}" if repeats else "")
            rows.append((block, furniture_id, label))
    return rows


def draw_pair(figure, scenes, scene_a, scene_b, title, columns=THUMBNAIL_COLUMNS):
    """
    Draw one pair into figure (cleared first): scene images on top, item
    thumbnails below.

    Args:
        figure: A matplotlib figure.
        scenes: Dict scene_id -> list of instances.
        scene_a, scene_b: The two scene ids.
        title: Figure title.
        columns: Thumbnails per row.

    Returns:
        None.
    """
    rows = item_blocks(scenes[scene_a], scenes[scene_b])
    scene_images, item_images = deepfurniture._load_display_images(
        [scene_a, scene_b], [furniture_id for _, furniture_id, _ in rows], deepfurniture.DATA_DIR
    )

    figure.clf()
    thumbnail_rows = max(1, -(-len(rows) // columns))
    grid = figure.add_gridspec(1 + thumbnail_rows, columns, height_ratios=[4.5] + [1] * thumbnail_rows)

    half = columns // 2
    for name, scene_id, span in (("A", scene_a, slice(0, half)), ("B", scene_b, slice(half, columns))):
        axes = figure.add_subplot(grid[0, span])
        if scene_id in scene_images:
            axes.imshow(scene_images[scene_id])
        axes.set_title(f"Scene {name} ({len(scenes[scene_id])} items)   {scene_id}", fontsize=9,
                       color=BLOCK_COLOURS[f"only {name}"])
        axes.set_axis_off()

    for index, (block, furniture_id, label) in enumerate(rows):
        axes = figure.add_subplot(grid[1 + index // columns, index % columns])
        if furniture_id in item_images:
            axes.imshow(item_images[furniture_id])
        axes.set_title(f"[{block}] {label}", fontsize=7, color=BLOCK_COLOURS[block])
        axes.set_axis_off()

    counts = Counter(block for block, _, _ in rows)
    figure.suptitle(
        f"{title}\n{counts['both']} shared (black), {counts['only A']} only in A (blue), "
        f"{counts['only B']} only in B (orange)",
        fontsize=10,
    )
    figure.canvas.draw_idle()


def main():
    """Run with the SETTINGS at the top of this file."""
    scenes = P.load_scenes()
    sample = P.load_or_draw_sample(scenes)
    # Scenes removed since the sample was drawn (e.g. new exact duplicates) are skipped.
    sample = [pair for pair in sample if pair["scene_a"] in scenes and pair["scene_b"] in scenes]
    done = P.read_reviews()
    todo = [pair for pair in sample if (pair["scene_a"], pair["scene_b"]) not in done]
    print(f"{len(sample)} pairs, {len(sample) - len(todo)} already labelled, {len(todo)} to go -> {P.REVIEWS_PATH}")
    if not todo:
        return

    legend = "   ".join(f"{key}: {label}" for key, label in P.LABELS.items()) + "   b: back   q: quit"
    state = {"index": 0}
    # matplotlib uses "s" (save) and "q" (quit) itself; turn those off.
    for name in ("keymap.save", "keymap.quit"):
        plt.rcParams[name] = []
    figure = plt.figure(figsize=(16, 11))

    def show():
        pair = todo[state["index"]]
        title = f"{state['index'] + 1}/{len(todo)}   {legend}"
        if SHOW_OVERLAP:
            title += f"\nitem overlap {pair['overlap']:.2f} (band {pair['band']})"
        draw_pair(figure, scenes, pair["scene_a"], pair["scene_b"], title)

    def on_key(event):
        if event.key == "q":
            plt.close(figure)
        elif event.key == "b" and state["index"] > 0:
            state["index"] -= 1
            show()
        elif event.key in P.LABELS:
            pair = todo[state["index"]]
            P.append_review(pair["scene_a"], pair["scene_b"], P.LABELS[event.key])
            print(f"{pair['scene_a']} / {pair['scene_b']}: {P.LABELS[event.key]}")
            state["index"] += 1
            if state["index"] == len(todo):
                print("All pairs labelled.")
                plt.close(figure)
            else:
                show()

    figure.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()


if __name__ == "__main__":
    main()
