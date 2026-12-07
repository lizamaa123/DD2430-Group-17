"""
PCA of the SBERT item embeddings, coloured by item attributes.

Shows whether items of different kinds (category, style, colour, ...)
form separate groups in the embedding space. For each attribute in
COLOR_BY it makes one figure:
- left: all items in the PCA plane, one colour per class (the biggest
  classes; the rest are grey "other"),
- right: one small panel per class, that class highlighted on top of all
  other items in grey. Overlapping classes are much easier to see here.

It also prints two separation numbers per attribute, measured in the full
384-d space (not only in the 2-d PCA plot, which can hide separation):
- kNN agreement: the share of each item's K_NEIGHBOURS nearest neighbours
  (cosine) that have the same class, next to the chance level (the share
  you would get with random neighbours).
- silhouette: cosine silhouette score on a random subsample. Near 0 means
  the classes overlap; clearly above 0 means they form groups.

How to use: set the SETTINGS below and run this file. Close a window to see
the next one, or set SAVE_FIGURES = True to save .png files to
data/analysis/pca/ instead.

Datasets:
- "df_caption", "df_short", "df_caption_only": DeepFurniture items,
  embeddings from image_to_text/build_texts.py. "df_caption_only" is the
  caption sentence alone, without the IKEA template around it.
- "ikea": IKEA catalogue, embeddings from data_generation/item_encoder.py
  (data/item_embeddings.pt). Only "ikea_category" exists for these.
- "df_short+ikea": both in one PCA (shared embedding space). Use
  "dataset" in COLOR_BY to see if the two datasets overlap.

Attributes (COLOR_BY):
- "df_category": DeepFurniture's own 11 categories.
- "ikea_category": the IKEA category (from the VLM for DF items).
- "df_style": DeepFurniture's style labels.
- "vlm_style": the styles the VLM gave.
- "colour", "material": the main colour / material in the VLM answer
  (the first known word, e.g. "white and light wood" -> "white").
- "dataset": which dataset an item is from (combined datasets only).
"""

import json
import os
import re
import sys

# Make the repo root importable, so this file can be run directly.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402


# ===========================================================================
# SETTINGS - change these before running
# ===========================================================================

DATASET = "df_caption_only"  # "df_caption", "df_caption_only", "df_short", "ikea" or "df_short+ikea"

# One figure per attribute (see the list at the top of this file).
COLOR_BY = ["df_category", "ikea_category", "df_style", "vlm_style", "colour", "material"]

# Only use items from these DeepFurniture categories (None = all). Useful to
# check e.g. if styles separate *within* one category, since across all
# items the category dominates the embedding.
CATEGORIES = None  # e.g. ["chair#stool"] or ["sofa", "bed"]

# Items can have several styles. "single": only items with exactly one
# style. "first": every item, coloured by its first style.
STYLE_MODE = "single"

# Which principal components to plot against each other (1 = first).
PC_PAIRS = [(1, 2)]  # e.g. [(1, 2), (3, 4)]

MAX_CLASSES = 8  # classes with their own colour in the overview; rest = "other"
MAX_PANELS = 12  # classes with their own small panel
MIN_CLASS_SIZE = 30  # smaller classes are folded into "other"

K_NEIGHBOURS = 10  # for the kNN agreement
SILHOUETTE_SAMPLE = 5000  # items used for the silhouette score
MAX_POINTS = None  # None = plot every item; or a number to subsample the plots

SAVE_FIGURES = False  # True: save .png files to data/analysis/pca/
SEED = 42

# ===========================================================================

DF_RUN = "full_Qwen3.5-2B_full_v2"
DF_DIR = os.path.join(REPO_ROOT, "data", "deepfurniture", "image_to_text")
DF_CAPTIONS_PATH = os.path.join(DF_DIR, "captions", f"{DF_RUN}.jsonl")
IKEA_CSV_PATH = os.path.join(REPO_ROOT, "data", "processed_ikea_data.csv")
IKEA_EMBEDDINGS_PATH = os.path.join(REPO_ROOT, "data", "item_embeddings.pt")
FIGURES_DIR = os.path.join(REPO_ROOT, "data", "analysis", "pca")

# Categorical colours, in fixed order (first class = first colour).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOUR = "#c2c2c2"
OTHER = "other"

STYLE_DISPLAY = {"electic": "eclectic", "European#American": "European/American"}

# Main colour / material: the first of these words in the VLM answer.
# Keys are the words searched for, values the class they count as.
COLOUR_WORDS = {
    "white": "white", "black": "black", "grey": "grey", "gray": "grey", "silver": "silver",
    "brown": "brown", "wood": "wood tone", "beige": "beige", "cream": "beige", "gold": "gold",
    "brass": "gold", "blue": "blue", "navy": "blue", "green": "green", "red": "red",
    "pink": "pink", "yellow": "yellow", "orange": "orange", "purple": "purple",
    "transparent": "transparent", "clear": "transparent",
}
MATERIAL_WORDS = {
    "wood": "wood", "wooden": "wood", "oak": "wood", "walnut": "wood", "bamboo": "wood",
    "metal": "metal", "steel": "metal", "iron": "metal", "brass": "metal", "chrome": "metal",
    "aluminium": "metal", "aluminum": "metal", "fabric": "fabric", "velvet": "fabric",
    "linen": "fabric", "cotton": "fabric", "upholster": "fabric", "glass": "glass",
    "leather": "leather", "plastic": "plastic", "acrylic": "plastic", "ceramic": "ceramic",
    "porcelain": "ceramic", "marble": "stone", "stone": "stone", "rattan": "rattan/wicker",
    "wicker": "rattan/wicker", "paper": "paper", "canvas": "paper",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def first_word_class(text, words):
    """
    The class of the word from `words` that comes first in `text`.

    Args:
        text: Free text from the VLM, e.g. "white and light wood".
        words: Dict {search word: class}.

    Returns:
        The class, or "" when no word is found.
    """
    text = str(text).lower()
    best, best_pos = "", len(text) + 1
    for word, label in words.items():
        match = re.search(r"\b" + re.escape(word), text)
        if match and match.start() < best_pos:
            best, best_pos = label, match.start()
    return best


def style_label(styles):
    """
    One style class for an item, following STYLE_MODE.

    Args:
        styles: "|"-separated style string (may be NaN).

    Returns:
        The style, or "" when the item has none (or several, in "single" mode).
    """
    styles = [s for s in str(styles).split("|") if s and s != "nan"] if pd.notna(styles) else []
    if not styles or (STYLE_MODE == "single" and len(styles) > 1):
        return ""
    return STYLE_DISPLAY.get(styles[0], styles[0])


def load_df(variant):
    """
    Load DeepFurniture items with their embeddings and attributes.

    Args:
        variant: "caption", "caption_only" or "short" (which embeddings file to use).

    Returns:
        (emb, table): float32 array (one normalized row per item) and a
        DataFrame with one column per attribute, in the same order.
    """
    emb_path = os.path.join(DF_DIR, f"item_embeddings_{variant}_{DF_RUN}.pt")
    if not os.path.exists(emb_path):
        raise FileNotFoundError(f"No embeddings at {emb_path}. Run image_to_text/build_texts.py first.")
    embeddings = torch.load(emb_path)

    table = pd.read_csv(os.path.join(DF_DIR, f"item_texts_{DF_RUN}.csv"))
    table["furniture_id"] = table["furniture_id"].astype(int)

    # Colour and material are only in the raw VLM answers.
    fields = {}
    with open(DF_CAPTIONS_PATH) as f:
        for line in f:
            row = json.loads(line)
            fields[int(row["furniture_id"])] = row.get("fields") or {}
    table["colour"] = [first_word_class(fields.get(i, {}).get("colour", ""), COLOUR_WORDS)
                       for i in table["furniture_id"]]
    table["material"] = [first_word_class(fields.get(i, {}).get("material", ""), MATERIAL_WORDS)
                         for i in table["furniture_id"]]
    table["df_style"] = table["df_styles"].map(style_label)
    table["vlm_style"] = table["vlm_styles"].map(style_label)
    table["dataset"] = f"DeepFurniture ({variant})"

    table = table[table["furniture_id"].isin(embeddings.keys())]
    if CATEGORIES is not None:
        table = table[table["df_category"].isin(CATEGORIES)]
    table = table.reset_index(drop=True)
    emb = torch.stack([embeddings[i].float() for i in table["furniture_id"]]).numpy()
    return emb, table


def load_ikea():
    """
    Load the IKEA catalogue items with their embeddings.

    Returns:
        (emb, table) like load_df; only "ikea_category" and "dataset" are filled.
    """
    if not os.path.exists(IKEA_EMBEDDINGS_PATH):
        raise FileNotFoundError(
            f"No embeddings at {IKEA_EMBEDDINGS_PATH}. Run src/data_generation/item_encoder.py first."
        )
    embeddings = torch.load(IKEA_EMBEDDINGS_PATH)
    table = pd.read_csv(IKEA_CSV_PATH)
    table["item_id"] = table["item_id"].astype(int)
    table = table[table["item_id"].isin(embeddings.keys())].reset_index(drop=True)
    emb = torch.stack([embeddings[i].float() for i in table["item_id"]]).numpy()
    out = pd.DataFrame({"ikea_category": table["category"], "dataset": "IKEA"})
    return emb, out


def load_dataset(name):
    """
    Load one dataset name from the SETTINGS (see the top of this file).

    Returns:
        (emb, table): normalized float32 embeddings and attribute table.
    """
    parts = []
    for part in name.split("+"):
        if part in ("df_caption", "df_caption_only", "df_short"):
            parts.append(load_df(part.split("_", 1)[1]))
        elif part == "ikea":
            parts.append(load_ikea())
        else:
            raise ValueError(f'Unknown dataset {part!r}; use "df_caption", "df_caption_only", "df_short" or "ikea"')
    emb = np.concatenate([p[0] for p in parts])
    table = pd.concat([p[1] for p in parts], ignore_index=True)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)  # should already be normalized
    return emb, table


# ---------------------------------------------------------------------------
# Classes and separation
# ---------------------------------------------------------------------------

def class_labels(table, attribute):
    """
    The class of every item for one attribute, small classes folded into "other".

    Args:
        table: Attribute table from load_dataset.
        attribute: Column name, e.g. "df_style".

    Returns:
        (labels, classes): array of class names ("" = no label, left out)
        and the kept classes, biggest first.
    """
    labels = table[attribute].fillna("").astype(str).to_numpy()
    counts = pd.Series(labels[labels != ""]).value_counts()
    classes = [c for c, n in counts.items() if n >= MIN_CLASS_SIZE and c != OTHER]
    labels = np.where((labels == "") | np.isin(labels, classes), labels, OTHER)
    return labels, classes


def knn_agreement(emb, labels):
    """
    Share of each item's K_NEIGHBOURS nearest neighbours (cosine) with the
    same class, and the same share for random neighbours.

    Args:
        emb: Normalized embeddings of the labelled items.
        labels: Their classes.

    Returns:
        (agreement, chance) as fractions.
    """
    x = torch.from_numpy(emb)
    _, codes = np.unique(labels, return_inverse=True)
    codes = torch.from_numpy(codes)
    same = 0
    for start in range(0, len(x), 2048):
        sims = x[start:start + 2048] @ x.T
        rows = torch.arange(sims.shape[0])
        sims[rows, rows + start] = -2  # never the item itself
        nn = sims.topk(K_NEIGHBOURS, dim=1).indices
        same += (codes[nn] == codes[start:start + 2048, None]).sum().item()
    agreement = same / (len(x) * K_NEIGHBOURS)
    shares = np.bincount(codes.numpy()) / len(codes)
    return agreement, float((shares ** 2).sum())


def separation(emb, labels, rng):
    """
    kNN agreement and silhouette score of the labelled items.

    Args:
        emb: All normalized embeddings.
        labels: Class per item ("" = no label, "other" also left out).
        rng: numpy random generator.

    Returns:
        Dict with "n", "knn", "chance" and "silhouette".
    """
    keep = (labels != "") & (labels != OTHER)
    x, y = emb[keep], labels[keep]
    if len(np.unique(y)) < 2:
        return None
    agreement, chance = knn_agreement(x, y)
    sample = rng.choice(len(x), size=min(SILHOUETTE_SAMPLE, len(x)), replace=False)
    sil = silhouette_score(x[sample], y[sample], metric="cosine")
    return {"n": len(x), "knn": agreement, "chance": chance, "silhouette": sil}


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_attribute(coords, var, labels, classes, attribute, pcs, stats, title):
    """
    One figure for one attribute: overview scatter + one panel per class.

    Args:
        coords: (n, n_components) PCA coordinates.
        var: Explained variance ratio per component.
        labels, classes: From class_labels.
        attribute: Attribute name (for titles).
        pcs: (a, b) components to plot, counted from 1.
        stats: Output of separation, or None.
        title: Dataset description for the title.
    """
    a, b = pcs[0] - 1, pcs[1] - 1
    x, y = coords[:, a], coords[:, b]
    labelled = labels != ""
    coloured = classes[:MAX_CLASSES]
    panels = classes[:MAX_PANELS]

    n_cols = 4
    n_rows = max(1, int(np.ceil(len(panels) / n_cols)))
    fig = plt.figure(figsize=(7 + 3 * n_cols, max(6.5, 2.9 * n_rows)), layout="constrained")
    grid = fig.add_gridspec(n_rows, n_cols + 3)
    ax = fig.add_subplot(grid[:, :3])

    # Overview: grey "other" first, then the classes from big to small, so
    # small classes are drawn on top and not hidden by the big ones.
    rest = labelled & ~np.isin(labels, coloured)
    ax.scatter(x[rest], y[rest], s=3, c=OTHER_COLOUR, alpha=0.4, linewidths=0, label=f"{OTHER} ({rest.sum()})")
    for k in range(len(coloured)):
        m = labels == coloured[k]
        ax.scatter(x[m], y[m], s=3, c=PALETTE[k], alpha=0.5, linewidths=0,
                   label=f"{coloured[k]} ({m.sum()})")
    handles, names = ax.get_legend_handles_labels()
    order = list(range(1, len(handles))) + [0]  # biggest class first, "other" last
    ax.legend([handles[i] for i in order], [names[i] for i in order], markerscale=4,
              fontsize=8, loc="best", frameon=False)
    ax.set_xlabel(f"PC{pcs[0]} ({var[a]:.1%} of variance)")
    ax.set_ylabel(f"PC{pcs[1]} ({var[b]:.1%} of variance)")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    subtitle = f"{labelled.sum()} labelled items"
    if stats is not None:
        subtitle += (f"   |   {K_NEIGHBOURS}-NN agreement {stats['knn']:.1%} (chance {stats['chance']:.1%})"
                     f"   |   silhouette {stats['silhouette']:.3f}")
    ax.set_title(subtitle, fontsize=9, loc="left")

    # Small multiples: each class highlighted on all items in grey.
    for k, cls in enumerate(panels):
        pax = fig.add_subplot(grid[k // n_cols, 3 + k % n_cols], sharex=ax, sharey=ax)
        m = labels == cls
        pax.scatter(x[labelled], y[labelled], s=1, c=OTHER_COLOUR, alpha=0.25, linewidths=0)
        pax.scatter(x[m], y[m], s=2, c=PALETTE[k] if k < len(PALETTE) else "#0b0b0b", alpha=0.6, linewidths=0)
        pax.set_title(f"{cls} ({m.sum()})", fontsize=9)
        pax.tick_params(labelbottom=False, labelleft=False, length=0)
        for side in pax.spines.values():
            side.set_color("#e7e7e7")

    fig.suptitle(f"PCA of {title}, coloured by {attribute}", fontsize=13)
    finish_figure(fig, f"pca_{DATASET.replace('+', '_')}_{attribute}_pc{pcs[0]}{pcs[1]}")


def plot_variance(var, title):
    """Bar chart of the explained variance of the first components."""
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    n = np.arange(1, len(var) + 1)
    ax.bar(n, var, color=PALETTE[0], width=0.7)
    ax.plot(n, np.cumsum(var), color="#0b0b0b", lw=2, label="cumulative")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of variance")
    ax.set_title(f"Explained variance, {title}", fontsize=11, loc="left")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    finish_figure(fig, f"pca_{DATASET.replace('+', '_')}_variance")


def finish_figure(fig, name):
    """Save the figure (SAVE_FIGURES) or show it."""
    if SAVE_FIGURES:
        os.makedirs(FIGURES_DIR, exist_ok=True)
        path = os.path.join(FIGURES_DIR, f"{name}.png")
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {path}")
    else:
        plt.show()


def main():
    rng = np.random.default_rng(SEED)
    emb, table = load_dataset(DATASET)
    title = DATASET + ("" if CATEGORIES is None else f" ({', '.join(CATEGORIES)})")
    print(f"{len(emb)} items from {title}")

    n_components = max(max(p) for p in PC_PAIRS)
    pca = PCA(n_components=max(n_components, 20), random_state=SEED)
    coords = pca.fit_transform(emb)
    var = pca.explained_variance_ratio_
    print(f"Explained variance PC1-PC{n_components}: "
          + ", ".join(f"{v:.1%}" for v in var[:n_components])
          + f"  (first 20 together: {var.sum():.1%})")
    plot_variance(var, title)

    plot_idx = np.arange(len(emb))
    if MAX_POINTS is not None and MAX_POINTS < len(emb):
        plot_idx = rng.choice(len(emb), size=MAX_POINTS, replace=False)

    print(f"\nSeparation in the full embedding space ({K_NEIGHBOURS}-NN agreement vs chance, silhouette):")
    for attribute in COLOR_BY:
        if attribute not in table.columns or table[attribute].isna().all():
            print(f"  {attribute:15s} not available for {DATASET}, skipped")
            continue
        labels, classes = class_labels(table, attribute)
        if not classes:
            print(f"  {attribute:15s} no class with at least {MIN_CLASS_SIZE} items, skipped")
            continue
        stats = separation(emb, labels, rng)
        if stats is not None:
            print(f"  {attribute:15s} {len(classes):2d} classes, {stats['n']:6d} items: "
                  f"kNN {stats['knn']:6.1%} (chance {stats['chance']:5.1%}), "
                  f"silhouette {stats['silhouette']:+.3f}")
        for pcs in PC_PAIRS:
            plot_attribute(coords[plot_idx], var, labels[plot_idx], classes, attribute, pcs, stats, title)


if __name__ == "__main__":
    main()
