"""
Review overlapping annotations of the same item by hand. The pairs labelled
duplicate are dropped from the data (write_duplicate_annotations.py).

Shows one pair at a time: the scene image with the two boxes (red = A,
cyan = B), and on the right the item's catalogue image and both boxes cut
out and enlarged. Press a key:
    1  duplicate: the same physical object annotated twice
    2  separate: two real copies of the item
    s  skip (can't tell)
    b  go back one pair and label it again
    q  quit (everything labelled so far is saved)

MODE "sample": PER_BAND random pairs from each box-IoU band in annotations.py
(seed 42), shuffled, to see how the categories behave
(analyse_annotation_reviews.py). The sample is saved the first time to
data/deepfurniture/near_duplicates/annotation_review_sample.csv.
MODE "all": every pair at or above its category's limit in
annotations.REVIEW_ALL_MIN_IOU (about 300), in a random order; pairs already
labelled in the sample are not asked again.

The IoU is hidden by default. Each key press is saved straight away to
annotation_reviews.csv in the same folder; running the file again continues
with the unlabelled pairs.

How to use: run this file (it opens a matplotlib window).
"""

import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from src.data_generation import download_DeepFurniture as deepfurniture  # noqa: E402
from src.data_generation.near_duplicates import annotations as A  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

MODE = "all"  # "sample" or "all" (see the top of the file)
SHOW_IOU = False  # show the box IoU in the title (off: no anchoring)
CROP_PADDING = 0.15  # extra margin around each cut-out, as a share of the box size

# ===========================================================================

COLOURS = {"A": "red", "B": "cyan"}


def crop(image, box, padding=CROP_PADDING):
    """
    Cut a box out of an image with some margin.

    Args:
        image: PIL image.
        box: [xMin, xMax, yMin, yMax] in pixels.
        padding: Margin as a share of the box width / height.

    Returns:
        PIL image.
    """
    x_min, x_max, y_min, y_max = box
    pad_x, pad_y = (x_max - x_min) * padding, (y_max - y_min) * padding
    return image.crop((
        max(0, x_min - pad_x), max(0, y_min - pad_y),
        min(image.width, x_max + pad_x), min(image.height, y_max + pad_y),
    ))


def draw_annotation_pair(figure, scenes, pair, title):
    """
    Draw one annotation pair into figure (cleared first).

    Args:
        figure: A matplotlib figure.
        scenes: Dict scene_id -> raw list of instances.
        pair: Dict with "scene_id", "index_a", "index_b", "furniture_id".
        title: Figure title.

    Returns:
        None.
    """
    instances = scenes[pair["scene_id"]]
    boxes = {"A": instances[pair["index_a"]]["box"], "B": instances[pair["index_b"]]["box"]}
    scene_images, item_images = deepfurniture._load_display_images(
        [pair["scene_id"]], [pair["furniture_id"]], deepfurniture.DATA_DIR
    )
    scene_image = scene_images.get(pair["scene_id"])

    figure.clf()
    grid = figure.add_gridspec(3, 4)
    axes = figure.add_subplot(grid[:, :3])
    if scene_image is not None:
        axes.imshow(scene_image)
    for name, (x_min, x_max, y_min, y_max) in boxes.items():
        axes.add_patch(patches.Rectangle((x_min, y_min), x_max - x_min, y_max - y_min, fill=False,
                                         edgecolor=COLOURS[name], linewidth=2,
                                         linestyle="-" if name == "A" else "--"))
    copies = sum(i["furniture_id"] == pair["furniture_id"] for i in instances)
    axes.set_title(f"{pair['scene_id']}   ({copies} annotations of this item in the scene)", fontsize=9)
    axes.set_axis_off()

    panels = [("catalogue image", item_images.get(pair["furniture_id"]), "black")]
    if scene_image is not None:
        panels += [(f"box {name}", crop(scene_image, box), COLOURS[name]) for name, box in boxes.items()]
    for row, (label, image, colour) in enumerate(panels):
        side = figure.add_subplot(grid[row, 3])
        if image is not None:
            side.imshow(image)
        side.set_title(label, fontsize=9, color="darkcyan" if colour == "cyan" else colour)
        side.set_axis_off()

    figure.suptitle(title, fontsize=10)
    figure.canvas.draw_idle()


def main():
    """Run with the SETTINGS at the top of this file."""
    scenes = A.load_raw_scenes()
    if MODE == "sample":
        sample = [pair for pair in A.load_or_draw_sample(scenes) if pair["scene_id"] in scenes]
    elif MODE == "all":
        sample = A.pairs_to_review_all(scenes)
    else:
        raise ValueError(f"MODE must be 'sample' or 'all', got {MODE!r}")
    done = A.read_reviews()
    todo = [pair for pair in sample if A.pair_key(pair) not in done]
    print(f"{len(sample)} pairs, {len(sample) - len(todo)} already labelled, {len(todo)} to go -> {A.REVIEWS_PATH}")
    if not todo:
        return

    legend = "   ".join(f"{key}: {label}" for key, label in A.LABELS.items()) + "   b: back   q: quit"
    state = {"index": 0}
    # matplotlib uses "s" (save) and "q" (quit) itself; turn those off.
    for name in ("keymap.save", "keymap.quit"):
        plt.rcParams[name] = []
    figure = plt.figure(figsize=(16, 9))

    def show():
        pair = todo[state["index"]]
        title = f"{state['index'] + 1}/{len(todo)}   {pair['category']}   {legend}"
        if SHOW_IOU:
            title += f"\nbox IoU {pair['iou']:.2f} (band {pair['band']})"
        draw_annotation_pair(figure, scenes, pair, title)

    def on_key(event):
        if event.key == "q":
            plt.close(figure)
        elif event.key == "b" and state["index"] > 0:
            state["index"] -= 1
            show()
        elif event.key in A.LABELS:
            pair = todo[state["index"]]
            A.append_review(pair, A.LABELS[event.key])
            print(f"{pair['scene_id']} {pair['index_a']}/{pair['index_b']} ({pair['category']}): {A.LABELS[event.key]}")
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
