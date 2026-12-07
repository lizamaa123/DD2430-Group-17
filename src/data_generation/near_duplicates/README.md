# Near-duplicate scenes

Exact duplicates (same items) are already removed everywhere
(`deepfurniture_excluded_scenes.txt`). This folder handles **near duplicates**:
scenes that share most of their items. They come in these kinds:

| label | what it is | action |
|---|---|---|
| `same_room_view` | the same room seen from another angle | remove one |
| `same_room_swapped` | the same room with a few items swapped | remove one (not realistic as two rooms) |
| `same_room_both` | another angle and a few items swapped | remove one |
| `open_plan` | different parts of one open space / adjoining rooms | keep both, same split |
| `different` | different rooms that happen to share items | nothing |

Similarity is the **item overlap** (Jaccard index of distinct item ids). A
hand review sets two thresholds: one for removing, one for grouping in the
split.

## Step 0: duplicate annotations

Some scenes annotate the same item twice at (almost) the same place. One
scene lists all its 9 items twice with identical boxes, which made it look
like a near duplicate of its exact twin. The extra annotations are labelled
by hand and listed in `src/data_generation/deepfurniture_duplicate_annotations.txt`
(tracked). Every scene loader in `download_DeepFurniture.py` and the room
builder drop them.

1. `review_annotations.py` with `MODE = "sample"` (done): 105 random pairs of
   same-item annotations, 15 per box-IoU band 0.3–0.4 … 0.9–1.0, labelled
   `duplicate` (one object annotated twice) or `separate` (two real copies).
   It shows the scene with both boxes, the catalogue image and both cut-outs.
2. `analyse_annotation_reviews.py`: everything per category group, because the
   groups behave differently. Chairs around a table overlap a lot without
   being duplicates: 57 of 59 were separate, up to IoU 0.89. Overlapping lamp
   annotations are almost always one lamp: 26 of 28 were duplicates, from IoU
   0.40. Other categories were duplicates from 0.70 and separate below 0.69.
3. `review_annotations.py` with `MODE = "all"`: every pair at or above
   `REVIEW_ALL_MIN_IOU` in `annotations.py`, reusing the sample labels. The
   limits started at lamp 0.2 and other 0.4, below the lowest duplicates in
   the sample. The full review found duplicates down to lamp 0.25 and other
   0.44, so both limits were lowered by 0.1 (to lamp 0.1, other 0.3) to check
   the boundary. Chairs stay at 0.65. **Assumption:** below the limits nothing
   is a duplicate. 45 reviewed chair pairs below 0.65 were all separate (about
   1,700 such pairs exist). The boundary check found 3 duplicates in 35
   pairs (a lamp at 0.17, decorations at 0.34 and 0.35). Unreviewed below the
   limits: 45 lamp pairs under 0.1 and 73 other pairs at 0.2–0.3, so probably
   a few missed duplicates out of about 137k annotations. A missed one only
   leaves an item's repeat count one too high.
   **Result:** 304 pairs reviewed, 133 annotations dropped (71 lamps) in 85
   scenes, and 11 scenes became exact duplicates.
4. `write_duplicate_annotations.py`: dry run, then write the list. For every
   pair labelled duplicate the later annotation is dropped.
5. Rerun `delete_duplicate_scenes` (dry run first) in `download_DeepFurniture.py`
   to remove scenes that became exact duplicates.

The near-duplicate review can be done before or after this. Sample pairs
whose scene is later removed are skipped.

## Steps

1. `review_pairs.py`: label pairs by hand, 25 random pairs per overlap band
   (seed 42, shuffled, overlap hidden). The sample is saved to
   `data/deepfurniture/near_duplicates/review_sample.csv` and the labels to
   `hand_reviews.csv`. You can resume.
   - The first 150 pairs covered 0.4–1.0. Almost half of the 0.4–0.5 pairs
     were the same room and none were open plan, so 0.2–0.3 and 0.3–0.4 were
     added (50 more pairs, appended to the sample).
2. `analyse_reviews.py`: labels per band (and a plot), the id-key check, and a
   per-label summary. For each rule "overlap ≥ t and ≥ s shared distinct
   items" it gives estimated precision and recall (weighted to the real
   number of pairs per band) and how many rooms random greedy would remove.
   The shared-items condition is there because small rooms reach a high
   overlap by sharing 2 items: 13 of the first 25 "different" pairs shared
   exactly 2, against 9 of 121 same-room pairs. It can also show all pairs
   with one label.
3. `remove_near_duplicates.py`: set `REMOVE_MIN_OVERLAP` and `MIN_SHARED`, dry run, then write
   `src/data_generation/deepfurniture_near_duplicate_scenes.txt` (tracked; one
   line per removed scene with its kept twin and the overlap).
   - **Random greedy:** scenes in random order (seed 42); a scene is kept
     unless it is a near duplicate of a scene already kept. Nothing about a
     room decides whether it is kept. It removes only about 4% more than
     keeping the "fewest near duplicates first" (e.g. 2,718 vs 2,609 at 0.7).
   - It prints removed vs kept rooms (size, room type, categories).
4. `../build_deepfurniture_rooms.py`: set `GROUP_MIN_OVERLAP` and
   `GROUP_MIN_SHARED` (each ≤ the removal value; with no open-plan pairs they
   can be equal). It writes
   - `deepfurniture_rooms.json`: all rooms, and
   - `deepfurniture_rooms_no_near_duplicates.json`: the same rooms and splits
     minus the removed ones,
   
   with a split that keeps every group of similar rooms on one side.

The near-duplicates list is **not** applied everywhere like the exact-duplicate
list. Only the room builder reads it, so both versions can be used.

## Result (2026-12-07)

- **Review:** 195 labelled pairs. 122 were the same room (54 another view, 49
  items swapped, 19 both), 73 were different, none open plan. Below overlap
  0.4 almost none were the same room: 0 of 25 at 0.2–0.3, 1 of 24 at 0.3–0.4.
- **Removal rule:** overlap ≥ 0.4 and ≥ 3 shared items. Estimated precision 86%
  and recall 85%. Random greedy removes 4,551 of 19,388 rooms; keeping the
  fewest-near-duplicates first would remove 4,418.
- **Grouping rule** (looser, so missed same-room pairs share a split): overlap
  ≥ 0.3 and ≥ 3 shared items. That gives 8,074 rooms in 2,756 groups, the
  largest 70.
- **Split:** 80/10/10, stratified by room type. Every room type's share is
  within 0.1 points across splits in the full file, and within about 0.6 in
  the file without near duplicates.
- **Files:** `deepfurniture_rooms.json` (19,388 rooms) and
  `deepfurniture_rooms_no_near_duplicates.json` (14,837 rooms, the same splits).
  690 items occur only in removed rooms.
- **Known gap:** same-room pairs that share only 2 items are neither removed
  nor grouped (9 of 122 reviewed same-room pairs). At overlap ≥ 0.4, 645 pairs
  that share ≤ 2 items cross splits; in the review most such pairs were
  different rooms.

## Findings so far (before the hand review)

- With the old plain random split, 941 of 2,718 near-duplicate twins (overlap
  ≥ 0.7) end up in a different split from their kept scene, so test rooms have
  near copies in train.
- **Id key:** the 9 characters before the `3P3..888` ending of `L3D...` ids
  (`pairs.id_key`) are shared by 0.55% of random pairs, but by 30% (overlap
  0.4–0.5) up to 78% (0.9–1.0) of similar pairs. There are 634 keys, with a
  median of 21 scenes and a maximum of 672 per key, so the key looks more like
  a designer or account than one apartment. This is a hypothesis;
  DeepFurniture does not document the id format.
- Rooms that have near duplicates are larger and more often bedrooms or living
  rooms (fewer hallways) than the average room. Among those, the random
  choice of which one to remove is close to neutral.
