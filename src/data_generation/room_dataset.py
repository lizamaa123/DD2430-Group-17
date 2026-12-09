import json
from collections import Counter
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from item_encoder import MODEL_NAME
from sentence_transformers import SentenceTransformer

from src.data_generation.item_encoder import load_item_catalog


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ROOMS_PATH = PROJECT_ROOT / "data" / "synthetic_rooms.json"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "synthetic_item_embeddings.pt"
ROOMS_PATH_DF = PROJECT_ROOT / "data" / "deepfurniture_rooms.json"
ROOMS_PATH_DF_NO_DUP = PROJECT_ROOT / "data" / "deepfurniture_rooms_no_near_duplicates.json"
EMBEDDINGS_PATH_DF_CAPTIONS = PROJECT_ROOT / "data" / "item_embeddings_caption_only_full_Qwen3.5-2B_full_v2.pt"
EMBEDDINGS_PATH_DF_SHORT = PROJECT_ROOT / "data" / "legacy" / "item_embeddings_short_full_Qwen3.5-2B_full_v2.pt"

EMBED_DIM = 384


def _resolve_df_csv(filename: str) -> Path:
    primary = PROJECT_ROOT / "data" / filename
    return primary if primary.exists() else PROJECT_ROOT / "data" / "legacy" / filename


def load_rooms_as_descriptions(split="test", labeled: bool = True, dataset:str = "synthetic"):
    """Load generated rooms as lists of canonical catalog descriptions."""
    
    if dataset == "df_short":
        rooms_path = ROOMS_PATH_DF
        csv_path = _resolve_df_csv("df_short.csv")
    elif dataset in ("df_full", "df", "deepfurniture", "df_captions"):
        rooms_path = ROOMS_PATH_DF
        csv_path = _resolve_df_csv("df_captions.csv")
    elif dataset in ("df_no_dup", "df_no_near_duplicates"):
        rooms_path = ROOMS_PATH_DF_NO_DUP
        csv_path = _resolve_df_csv("df_captions.csv")
    else:
        rooms_path = ROOMS_PATH
        csv_path = PROJECT_ROOT / "data" / "processed_ikea_data.csv"
    
    
    with open(rooms_path, "r") as f:
        rooms = json.load(f)

    item_ids, descriptions = load_item_catalog(data_path=csv_path)
    descriptions_by_id = dict(zip(item_ids, descriptions))
    selected_rooms = [room for room in rooms if room["split"] == split]

    missing_ids = {
        item_id
        for room in selected_rooms
        for item_id in room["item_ids"]
        if item_id not in descriptions_by_id
    }
    if missing_ids:
        raise KeyError(
            f"Generated rooms contain {len(missing_ids)} IDs absent from the catalog; "
            f"first missing ID: {next(iter(missing_ids))}"
        )

    if not labeled:
        return [
            [descriptions_by_id[item_id] for item_id in room["item_ids"]]
            for room in selected_rooms
        ]
    
    return [
        [room["room_type"].replace("_", " ")] + [descriptions_by_id[item_id] for item_id in room["item_ids"]]
        for room in selected_rooms
    ]
    



class RoomDataset(Dataset):

    def __init__(self, split="train", labeled: bool = True, dataset: str = "synthetic", sbert: SentenceTransformer = None):

        if dataset == "df_short":
            rooms_path = ROOMS_PATH_DF
            embeddings_path = EMBEDDINGS_PATH_DF_SHORT
        elif dataset in ("df_full", "df", "deepfurniture"):
            rooms_path = ROOMS_PATH_DF
            embeddings_path = EMBEDDINGS_PATH_DF_CAPTIONS
        elif dataset in ("df_no_dup", "df_no_near_duplicates"):
            rooms_path = ROOMS_PATH_DF_NO_DUP
            embeddings_path = EMBEDDINGS_PATH_DF_CAPTIONS
        elif dataset == "df_captions":
            rooms_path = PROJECT_ROOT / "data" / "legacy" / "deepfurniture_rooms_labeled.json"
            embeddings_path = PROJECT_ROOT / "data" / "legacy" / "item_embeddings_caption_full_Qwen3.5-2B_full_v2.pt"
        else:
            rooms_path = ROOMS_PATH
            embeddings_path = EMBEDDINGS_PATH

        # Load synthetic rooms
        with open(rooms_path, "r") as f:
            rooms = json.load(f)

        # Keep only train / val / test rooms
        self.rooms = [room for room in rooms if room["split"] == split]
        self.item_embeddings = torch.load(embeddings_path, weights_only=False)

        self.labeled = labeled
        if labeled:
            room_types = sorted(list({room["room_type"] for room in self.rooms}))
            type_texts = [rt.replace("_", " ") for rt in room_types]
            if sbert is None:
                sbert = SentenceTransformer(MODEL_NAME)
            embeddings = sbert.encode(
                    type_texts,
                    convert_to_tensor=True,
                    normalize_embeddings=True
                )
            self.room_type_embeddings = {room_type: emb.cpu() for emb, room_type in zip(embeddings, type_texts)}

    def reduce_catalog(
        self,
        num_items: int,
        id_mapping: dict[int, int] = None,
        reference_rooms: list[dict] = None,
    ) -> dict[int, int]:
        """Reduces the catalog to the `num_items` most popular items and replaces removed
        items in every room with their closest kept item in cosine embedding space.

        Args:
            num_items (int): Target number of unique items to keep in the catalog.
            id_mapping (dict, optional): Precomputed {old_item_id: kept_item_id} mapping
                (e.g., returned by `train_dataset.reduce_catalog(num_items)`) so val/test
                splits use the exact same reduced catalog and replacements.
            reference_rooms (list[dict], optional): Rooms used to count item popularity
                when `id_mapping` is None (defaults to `self.rooms`).

        Returns:
            dict[int, int]: The {original_item_id: kept_item_id} mapping applied.
        """
        if num_items < 1:
            raise ValueError("num_items must be at least 1")

        if id_mapping is None:
            all_ids = sorted(self.item_embeddings.keys())
            if num_items >= len(all_ids):
                return {iid: iid for iid in all_ids}

            source_rooms = reference_rooms if reference_rooms is not None else self.rooms
            counts = Counter(iid for room in source_rooms for iid in room["item_ids"])
            sorted_by_pop = sorted(all_ids, key=lambda iid: (-counts.get(iid, 0), iid))

            kept_ids = sorted_by_pop[:num_items]
            removed_ids = sorted_by_pop[num_items:]

            kept_mat = F.normalize(
                torch.stack([self.item_embeddings[iid] for iid in kept_ids]).float(),
                p=2,
                dim=-1,
            )
            rem_mat = F.normalize(
                torch.stack([self.item_embeddings[iid] for iid in removed_ids]).float(),
                p=2,
                dim=-1,
            )

            # Chunked similarity search to keep peak memory small on large catalogs
            best_kept_indices = []
            chunk_size = 2048
            for start in range(0, rem_mat.size(0), chunk_size):
                sims = torch.matmul(rem_mat[start : start + chunk_size], kept_mat.T)
                best_kept_indices.append(torch.argmax(sims, dim=-1).tolist())

            id_mapping = {iid: iid for iid in kept_ids}
            for rem_id, best_idx in zip(
                removed_ids, [idx for chunk in best_kept_indices for idx in chunk]
            ):
                id_mapping[rem_id] = kept_ids[best_idx]

        kept_set = set(id_mapping.values())
        self.rooms = [
            {**room, "item_ids": [id_mapping.get(iid, iid) for iid in room["item_ids"]]}
            for room in self.rooms
        ]
        self.item_embeddings = {
            iid: emb for iid, emb in self.item_embeddings.items() if iid in kept_set
        }
        return id_mapping

    def __len__(self):
        return len(self.rooms)

    def __getitem__(self, idx):

        room = self.rooms[idx]

        item_ids = room["item_ids"]

        # Convert each furniture ID into its 384-D embedding
        embeddings = torch.stack([self.item_embeddings[item_id] for item_id in item_ids])

        item = {
            "embeddings": embeddings,
            "item_ids": torch.tensor(
                item_ids,
                dtype=torch.long
            ),
            "room_type": room["room_type"]
        }
        if self.labeled:
            item["room_type_embedding"] = self.room_type_embeddings[room["room_type"].replace("_", " ")]
        
        return item

"""As all rooms do not contain the same amount of furniture, pytorch will not be able to stack diffrent enumarated rooms into one vector eg [3,384],[5,384],[4,384]
This tells us room 1 contain 3 items and we havethe size of each vector 384.
"""
def collate_rooms(batch, labeled=False):

    batch_size = len(batch)

    # Find the largest room in this batch
    max_room_size = max(example["embeddings"].shape[0] for example in batch)
    if labeled:
        max_room_size += 1

    # Tensor for all room embeddings
    x = torch.zeros(batch_size, max_room_size, EMBED_DIM)

    # False = padding
    # True = actual furniture
    valid_mask = torch.zeros(batch_size, max_room_size, dtype=torch.bool)

    item_ids = torch.full((batch_size, max_room_size), fill_value=-1, dtype=torch.long)

    room_types = []

    for i, example in enumerate(batch):

        embeddings = example["embeddings"]
        ids = example["item_ids"]

        room_len = embeddings.shape[0]

        # Add actual furniture
        if labeled:
            x[i, 0] = example["room_type_embedding"]
            x[i, 1:room_len+1] = embeddings
            valid_mask[i, :room_len+1] = True
            item_ids[i, 1:room_len+1] = ids
        else:
            x[i, :room_len] = embeddings
            valid_mask[i, :room_len] = True
            item_ids[i, :room_len] = ids

        room_types.append(example["room_type"])

    return {
        "x": x,
        "valid_mask": valid_mask,
        "item_ids": item_ids,
        "room_types": room_types,
    }

if __name__ == "__main__":

    dataset = RoomDataset(split="train")

    print("Number of rooms:", len(dataset))

    room = dataset[0]

    print("\nSingle room:")
    print("Embeddings shape:", room["embeddings"].shape)
    print("Item IDs:", room["item_ids"])
    print("Room type:", room["room_type"])

    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=collate_rooms,
    )

    batch = next(iter(loader))

    print("\nBatch:")
    print("X shape:", batch["x"].shape)
    print("Valid mask shape:", batch["valid_mask"].shape)
    print("Item IDs shape:", batch["item_ids"].shape)

    print("\nFirst room valid mask:")
    print(batch["valid_mask"][0])

    print("\nFirst room item IDs:")
    print(batch["item_ids"][0])
