"""
Analyse the hand reviews from review_pairs.py, to choose the thresholds for
remove_near_duplicates.py (REMOVE_MIN_OVERLAP) and build_deepfurniture_rooms.py
(GROUP_MIN_OVERLAP).

Prints / plots:
  1. The id-key hypothesis (see pairs.id_key): how often similar pairs share
     the id key compared with random pairs, and how many scenes share a key.
     Needs no reviews.
  2. Labels per overlap band (table + stacked bar plot, saved as PNG).
  3. Estimated precision / recall of "overlap >= t" for every threshold t,
     for "same room" (remove) and "same room or open plan" (same split), with
     all items and without IGNORE_CATEGORIES. The sample has the same number
     of pairs per band while the population doesn't, so every reviewed pair
     is weighted by (pairs in its band) / (reviewed pairs in its band).
     Recall is relative to all pairs with overlap >= the lowest band (0.4).
  4. Per label: pair size, overlap, and how often the id key is shared.
  5. Optionally, the reviewed pairs with one label, one window at a time.

How to use: label pairs with review_pairs.py, then run this file.
"""

import os
import random
import sys
from collections import Counter, defaultdict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.pyplot as plt  # noqa: E402

from src.data_generation.near_duplicates import pairs as P  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

# Categories left out in the second overlap definition: rooms of one
# apartment probably share these, which could make different rooms look alike.
IGNORE_CATEGORIES = ("Door", "Curtain", "Lamp")

THRESHOLDS = [round(0.40 + 0.05 * i, 2) for i in range(13)]  # 0.40 .. 1.00

# Show the reviewed pairs with this label (e.g. "open_plan"), one window at a
# time (close it to see the next). None: show nothing.
SHOW_LABEL = None
SHOW_MAX = 10

RANDOM_PAIRS = 20_000  # random pairs for the id-key base rate
SEED = 42

# ===========================================================================

PLOT_PATH = os.path.join(P.OUTPUT_DIR, "review_labels_by_band.png")
LABEL_ORDER = [label for label in P.LABELS.values() if label != "skip"]


def check_id_key(scenes, all_pairs):
    """Section 1: the id-key hypothesis. Prints only."""
    print("\n=== 1. Id key (possibly designer / apartment) ===")
    keyed = [scene_id for scene_id in scenes if P.id_key(scene_id) is not None]
    print(f"Scenes with an id key: {len(keyed)} of {len(scenes)}")

    rng = random.Random(SEED)
    random_same = sum(P.id_key(a) == P.id_key(b) for a, b in (rng.sample(keyed, 2) for _ in range(RANDOM_PAIRS)))
    print(f"Random pairs sharing the key: {random_same / RANDOM_PAIRS:.2%}")

    by_band = defaultdict(list)
    for value, scene_a, scene_b in all_pairs:
        shared = P.same_id_key(scene_a, scene_b)
        if shared is not None:
            by_band[P.band_of(value)].append(shared)
    for index in range(len(P.BANDS)):
        values = by_band[index]
        if values:
            print(f"  similar pairs, overlap {P.band_name(index)}: {sum(values) / len(values):6.1%} share the key "
                  f"({len(values)} pairs)")

    sizes = sorted(Counter(P.id_key(scene_id) for scene_id in keyed).values())
    print(f"Distinct keys: {len(sizes)}; scenes per key: median {sizes[len(sizes) // 2]}, "
          f"90th percentile {sizes[int(0.9 * len(sizes))]}, max {sizes[-1]}; "
          f"keys with one scene: {sizes.count(1)}")
    print("(Few scenes per key fits 'apartment'; many fits 'designer'.)")


def labels_by_band(reviewed):
    """Section 2: table and stacked bar plot of labels per band."""
    print("\n=== 2. Labels per overlap band ===")
    counts = {band: Counter() for band in map(P.band_name, range(len(P.BANDS)))}
    for row in reviewed:
        counts[row["band"]][row["label"]] += 1

    print(f"{'band':<9}" + "".join(f"{label:>19}" for label in LABEL_ORDER) + f"{'n':>5}")
    for band, counter in counts.items():
        n = sum(counter[label] for label in LABEL_ORDER)
        cells = "".join(f"{counter[label]:>12} ({counter[label] / n:4.0%})" if n else f"{'-':>19}"
                        for label in LABEL_ORDER)
        print(f"{band:<9}{cells}{n:>5}")

    figure, axes = plt.subplots(figsize=(9, 5))
    bottom = [0.0] * len(counts)
    for label in LABEL_ORDER:
        shares = []
        for counter in counts.values():
            n = sum(counter[name] for name in LABEL_ORDER)
            shares.append(counter[label] / n if n else 0.0)
        axes.bar(list(counts), shares, bottom=bottom, label=label)
        bottom = [b + s for b, s in zip(bottom, shares)]
    axes.set_xlabel("item overlap (Jaccard of distinct items)")
    axes.set_ylabel("share of reviewed pairs")
    axes.set_title("Hand labels per overlap band")
    axes.legend(loc="upper left", fontsize=8)
    figure.tight_layout()
    figure.savefig(PLOT_PATH, dpi=150)
    print(f"Saved the plot to {PLOT_PATH}")


def threshold_table(reviewed, band_sizes, overlap_key, positives, name):
    """
    Section 3 for one overlap definition and one target: weighted precision /
    recall per threshold.

    Args:
        reviewed: Reviewed pairs (dicts with "band", "label" and overlap_key).
        band_sizes: Dict band name -> number of pairs in the population.
        overlap_key: Which overlap to threshold ("overlap" or "overlap_ignored").
        positives: Labels that count as positive.
        name: Printed heading.

    Returns:
        None.
    """
    per_band = Counter(row["band"] for row in reviewed)
    weight = {band: band_sizes[band] / per_band[band] for band in per_band}
    total_positive = sum(weight[row["band"]] for row in reviewed if row["label"] in positives)

    print(f"\n{name}")
    print(f"  estimated positive pairs (overlap >= {P.BANDS[0][0]}): {total_positive:,.0f}")
    print(f"  {'t':>5} {'precision':>10} {'recall':>8} {'F1':>6} {'pairs >= t':>11}")
    best = None
    for threshold in THRESHOLDS:
        flagged = [row for row in reviewed if row[overlap_key] >= threshold]
        flagged_weight = sum(weight[row["band"]] for row in flagged)
        true_weight = sum(weight[row["band"]] for row in flagged if row["label"] in positives)
        precision = true_weight / flagged_weight if flagged_weight else float("nan")
        recall = true_weight / total_positive if total_positive else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if flagged_weight and true_weight else 0.0
        if best is None or f1 > best[1]:
            best = (threshold, f1)
        print(f"  {threshold:>5.2f} {precision:>10.0%} {recall:>8.0%} {f1:>6.2f} {flagged_weight:>11,.0f}")
    print(f"  best F1 at t = {best[0]:.2f}")


def per_label_summary(reviewed):
    """Section 4: per label, pair size, overlap and id-key sharing."""
    print("\n=== 4. Per label ===")
    print(f"{'label':<18} {'n':>4} {'median items':>13} {'mean overlap':>13} {'mean w/o ignored':>17} {'same id key':>12}")
    for label in LABEL_ORDER:
        rows = [row for row in reviewed if row["label"] == label]
        if not rows:
            continue
        sizes = sorted(row["min_items"] for row in rows)
        keyed = [row["same_key"] for row in rows if row["same_key"] is not None]
        key_text = f"{sum(keyed) / len(keyed):.0%}" if keyed else "-"
        print(f"{label:<18} {len(rows):>4} {sizes[len(sizes) // 2]:>13} "
              f"{sum(r['overlap'] for r in rows) / len(rows):>13.2f} "
              f"{sum(r['overlap_ignored'] for r in rows) / len(rows):>17.2f} {key_text:>12}")


def show_examples(scenes, reviewed, label, max_pairs):
    """Section 5: the reviewed pairs with one label, one window each."""
    from src.data_generation.near_duplicates.review_pairs import draw_pair

    rows = [row for row in reviewed if row["label"] == label][:max_pairs]
    for number, row in enumerate(rows, start=1):
        figure = plt.figure(figsize=(16, 11))
        draw_pair(figure, scenes, row["scene_a"], row["scene_b"],
                  f"{label} {number}/{len(rows)}   overlap {row['overlap']:.2f}, "
                  f"without {', '.join(IGNORE_CATEGORIES)}: {row['overlap_ignored']:.2f}")
        plt.show()


def main():
    """Run with the SETTINGS at the top of this file."""
    scenes = P.load_scenes()
    all_pairs = P.find_pairs(scenes, P.BANDS[0][0])
    check_id_key(scenes, all_pairs)

    reviews = P.read_reviews()
    sample = P.load_or_draw_sample(scenes)
    reviewed = []
    ignored_scenes = P.without_categories(scenes, IGNORE_CATEGORIES)
    for pair in sample:
        label = reviews.get((pair["scene_a"], pair["scene_b"]))
        if label is None or label == "skip" or pair["scene_a"] not in scenes or pair["scene_b"] not in scenes:
            continue
        a, b = pair["scene_a"], pair["scene_b"]
        reviewed.append({
            **pair,
            "label": label,
            "overlap_ignored": P.overlap(ignored_scenes[a], ignored_scenes[b]),
            "min_items": min(len(scenes[a]), len(scenes[b])),
            "same_key": P.same_id_key(a, b),
        })
    skipped = sum(label == "skip" for label in reviews.values())
    print(f"\nReviewed pairs: {len(reviewed)} of {len(sample)} (skipped: {skipped})")
    if not reviewed:
        print("No reviews yet: run review_pairs.py first.")
        return

    labels_by_band(reviewed)

    print("\n=== 3. Thresholds (weighted to the whole population of pairs) ===")
    band_sizes = Counter(P.band_name(P.band_of(value)) for value, _, _ in all_pairs)
    ignored_text = f"without {', '.join(IGNORE_CATEGORIES)}"
    for target, positives in (("same room -> remove", P.SAME_ROOM), ("same room or open plan -> same split", P.SAME_SPLIT)):
        threshold_table(reviewed, band_sizes, "overlap", positives, f"[{target}] overlap of all items")
        threshold_table(reviewed, band_sizes, "overlap_ignored", positives, f"[{target}] overlap {ignored_text}")

    per_label_summary(reviewed)
    if SHOW_LABEL:
        show_examples(scenes, reviewed, SHOW_LABEL, SHOW_MAX)
    plt.show()


if __name__ == "__main__":
    main()
