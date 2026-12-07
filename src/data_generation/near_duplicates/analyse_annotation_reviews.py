"""
Analyse the hand labels from review_annotations.py: how the categories
behave per box-IoU band, used to choose annotations.REVIEW_ALL_MIN_IOU (the
pairs above it are all reviewed by hand). The threshold tables also show how
well a plain threshold would have worked, for the report.

Categories behave very differently: chairs around a table overlap a lot
without being duplicates, while two overlapping annotations of one lamp are
almost always the same lamp. So everything is reported per category group
(GROUPS: chairs, lamps, everything else) and the threshold can be set per
category.

Prints / plots:
  1. Labels per group and box-IoU band (table + plot, saved as PNG).
  2. Per group: estimated precision / recall of "box IoU >= t means
     duplicate" for every threshold t. The sample has the same number of
     pairs per band but not per group, so every reviewed pair is weighted by
     (pairs of its group in its band) / (reviewed pairs of its group in its
     band). Bands of a group without any reviewed pair can't be estimated;
     how many pairs that leaves out is printed. Recall is relative to the
     pairs with IoU >= the lowest band (0.3).
  3. Per group: annotations dropped and scenes changed for every threshold.
  4. The combined effect of CANDIDATE_MIN_IOU (per-category thresholds), incl.
     scenes that become exact duplicates of another scene (to be removed by
     rerunning delete_duplicate_scenes).
  5. Optionally, the reviewed pairs with one label, one window at a time.

How to use: label pairs with review_annotations.py, then run this file.
"""

import os
import sys
from collections import Counter, defaultdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.pyplot as plt  # noqa: E402

from src.data_generation import download_DeepFurniture as deepfurniture  # noqa: E402
from src.data_generation.near_duplicates import annotations as A  # noqa: E402
from src.data_generation.near_duplicates import pairs as P  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

# Categories analysed on their own; every other category goes into "other".
SEPARATE_CATEGORIES = ("Chair#Stool", "Lamp")

THRESHOLDS = [round(0.30 + 0.05 * i, 2) for i in range(15)]  # 0.30 .. 1.00

# Per-category thresholds whose combined effect section 4 shows (a number,
# or a dict per category with a "default").
CANDIDATE_MIN_IOU = {"Chair#Stool": 0.95, "Lamp": 0.4, "default": 0.7}

# Show the reviewed pairs with this label ("duplicate" or "separate"), one
# window at a time (close it to see the next); SHOW_GROUP limits it to one
# group (e.g. "Chair#Stool"), None shows all groups. SHOW_LABEL None: nothing.
SHOW_LABEL = None
SHOW_GROUP = None
SHOW_MAX = 10

# ===========================================================================

PLOT_PATH = os.path.join(P.OUTPUT_DIR, "annotation_labels_by_band.png")
LABEL_ORDER = ["duplicate", "separate"]
BAND_NAMES = [P.band_name(index, A.BANDS) for index in range(len(A.BANDS))]


def group_of(category):
    """The analysis group of a category: itself if in SEPARATE_CATEGORIES, else 'other'."""
    return category if category in SEPARATE_CATEGORIES else "other"


GROUPS = list(SEPARATE_CATEGORIES) + ["other"]


def labels_by_band(reviewed):
    """Section 1: per group, labels per band (table) and share of duplicates (plot)."""
    print("\n=== 1. Labels per group and box-IoU band (duplicate / separate) ===")
    counts = defaultdict(Counter)
    for row in reviewed:
        counts[(group_of(row["category"]), row["band"])][row["label"]] += 1

    print(f"{'group':<13}" + "".join(f"{band:>10}" for band in BAND_NAMES) + f"{'total':>10}")
    for group in GROUPS:
        cells = [f"{counts[(group, b)]['duplicate']}/{counts[(group, b)]['separate']}" for b in BAND_NAMES]
        total = sum((counts[(group, b)] for b in BAND_NAMES), Counter())
        print(f"{group:<13}" + "".join(f"{cell:>10}" for cell in cells)
              + f"{total['duplicate']:>6}/{total['separate']:<3}")

    figure, axes = plt.subplots(figsize=(8, 4.5))
    for group in GROUPS:
        xs, ys, sizes = [], [], []
        for index, band in enumerate(BAND_NAMES):
            n = sum(counts[(group, band)][label] for label in LABEL_ORDER)
            if n:
                xs.append(index)
                ys.append(counts[(group, band)]["duplicate"] / n)
                sizes.append(20 + 15 * n)
        axes.plot(xs, ys, marker=None, label=group)
        axes.scatter(xs, ys, s=sizes)
    axes.set_xticks(range(len(BAND_NAMES)), BAND_NAMES)
    axes.set_ylim(-0.05, 1.05)
    axes.set_xlabel("box IoU of two annotations of the same item")
    axes.set_ylabel("share labelled duplicate (dot size = pairs)")
    axes.set_title("Duplicate annotations per box-IoU band")
    axes.legend()
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    print(f"Saved the plot to {PLOT_PATH}")


def threshold_tables(reviewed, population):
    """
    Section 2: weighted precision / recall per threshold, per group.

    Args:
        reviewed: Reviewed pairs (dicts with "category", "band", "iou", "label").
        population: Counter (group, band) -> number of same-item pairs.

    Returns:
        None.
    """
    print("\n=== 2. Thresholds per group (weighted to the whole population of pairs) ===")
    for group in GROUPS:
        rows = [row for row in reviewed if group_of(row["category"]) == group]
        per_band = Counter(row["band"] for row in rows)
        weight = {band: population[(group, band)] / per_band[band] for band in per_band}
        uncovered = sum(population[(group, band)] for band in BAND_NAMES if not per_band[band])
        total_positive = sum(weight[row["band"]] for row in rows if row["label"] == "duplicate")
        population_size = sum(population[(group, band)] for band in BAND_NAMES)

        print(f"\n[{group}] {len(rows)} reviewed of {population_size} pairs with IoU >= {A.BANDS[0][0]}; "
              f"estimated duplicates: {total_positive:,.0f}"
              + (f"; {uncovered} pairs in bands without any review are left out" if uncovered else ""))
        if not rows:
            continue
        print(f"  {'t':>5} {'precision':>10} {'recall':>8} {'F1':>6} {'pairs >= t':>11}")
        best = None
        for threshold in THRESHOLDS:
            flagged = [row for row in rows if row["iou"] >= threshold]
            flagged_weight = sum(weight[row["band"]] for row in flagged)
            true_weight = sum(weight[row["band"]] for row in flagged if row["label"] == "duplicate")
            precision = true_weight / flagged_weight if flagged_weight else float("nan")
            recall = true_weight / total_positive if total_positive else float("nan")
            f1 = 2 * precision * recall / (precision + recall) if flagged_weight and true_weight else 0.0
            if best is None or f1 > best[1]:
                best = (threshold, f1)
            print(f"  {threshold:>5.2f} {precision:>10.0%} {recall:>8.0%} {f1:>6.2f} {flagged_weight:>11,.0f}")
        if best[1] > 0:
            print(f"  best F1 at t = {best[0]:.2f} (few pairs: read the table, not just this)")


def effect_per_group(scenes):
    """Section 3: per group, annotations dropped and scenes changed for each threshold."""
    print("\n=== 3. Effect on the data per group (annotations dropped / scenes changed) ===")
    print(f"  {'t':>5}" + "".join(f"{group:>20}" for group in GROUPS))
    for threshold in THRESHOLDS:
        cells = []
        for group in GROUPS:
            # Only this group's annotations can be dropped; the others get None.
            setting = {category: None for category in SEPARATE_CATEGORIES}
            if group == "other":
                setting["default"] = threshold
            else:
                setting[group] = threshold
            dropped = changed = 0
            for instances in scenes.values():
                cleaned = deepfurniture._drop_duplicate_annotations(instances, setting)
                dropped += len(instances) - len(cleaned)
                changed += len(cleaned) != len(instances)
            cells.append(f"{dropped} / {changed}")
        print(f"  {threshold:>5.2f}" + "".join(f"{cell:>20}" for cell in cells))


def combined_effect(scenes, min_iou):
    """Section 4: what the per-category thresholds in min_iou change together."""
    print(f"\n=== 4. Combined effect of CANDIDATE_MIN_IOU = {min_iou} ===")
    cleaned = {scene_id: deepfurniture._drop_duplicate_annotations(i, min_iou) for scene_id, i in scenes.items()}
    dropped = Counter()
    for scene_id, instances in scenes.items():
        dropped.update(i["category"] for i in instances)
        dropped.subtract(i["category"] for i in cleaned[scene_id])
    dropped = +dropped
    changed = sum(len(cleaned[s]) != len(scenes[s]) for s in scenes)
    _, before = deepfurniture._find_duplicate_groups(scenes, P.MIN_ITEMS)
    _, after = deepfurniture._find_duplicate_groups(cleaned, P.MIN_ITEMS)
    new_duplicates = sum(len(g) - 1 for g in after) - sum(len(g) - 1 for g in before)
    print(f"Annotations dropped: {sum(dropped.values())} "
          f"({', '.join(f'{c} {n}' for c, n in dropped.most_common())}); scenes changed: {changed}; "
          f"scenes that become exact duplicates: {new_duplicates}")


def show_examples(scenes, reviewed, label, group, max_pairs):
    """Section 5: the reviewed pairs with one label (and group), one window each."""
    from src.data_generation.near_duplicates.review_annotations import draw_annotation_pair

    rows = [row for row in reviewed
            if row["label"] == label and (group is None or group_of(row["category"]) == group)][:max_pairs]
    for number, row in enumerate(rows, start=1):
        figure = plt.figure(figsize=(16, 9))
        draw_annotation_pair(figure, scenes, row, f"{label} {number}/{len(rows)}   {row['category']}   "
                                                  f"box IoU {row['iou']:.2f}")
        plt.show()


def main():
    """Run with the SETTINGS at the top of this file."""
    scenes = A.load_raw_scenes()
    sample = A.load_or_draw_sample(scenes)
    reviews = A.read_reviews()
    reviewed = [{**pair, "label": reviews[A.pair_key(pair)]} for pair in sample
                if pair["scene_id"] in scenes and reviews.get(A.pair_key(pair)) in LABEL_ORDER]
    skipped = sum(label == "skip" for label in reviews.values())
    print(f"Reviewed pairs: {len(reviewed)} of {len(sample)} (skipped: {skipped})")

    if reviewed:
        labels_by_band(reviewed)
        population = Counter((group_of(pair["category"]), pair["band"])
                             for pair in A.find_annotation_pairs(scenes, A.BANDS[0][0]) if pair["band"])
        threshold_tables(reviewed, population)
    else:
        print("No reviews yet: run review_annotations.py first. Showing the effect on the data only.")

    effect_per_group(scenes)
    combined_effect(scenes, CANDIDATE_MIN_IOU)
    if SHOW_LABEL and reviewed:
        show_examples(scenes, reviewed, SHOW_LABEL, SHOW_GROUP, SHOW_MAX)
    plt.show()


if __name__ == "__main__":
    main()
