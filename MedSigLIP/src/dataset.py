from __future__ import annotations 

import io 
import torch

from pathlib import Path
from PIL import Image 
from typing import Dict, Sequence, Optional, Any
from datasets import Dataset, DatasetDict, load_dataset
from torch.utils.data import Dataset as TorchDataset


"""
Load images from parquet files 
"""
IMAGE_COLUMN = "image"
LABEL_COLUMN = "labels"

#Labels include in the NIH Chest dataset. There are 14 total labels. 
NIH_LABEL_NAMES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
    "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia",
]

def make_multihot_labels(label_names):
    #Convert finding names into a 14-element multi-label vector.
    if isinstance(label_names, str):
        label_names = [label_names]

    labels = torch.zeros(len(NIH_LABEL_NAMES), dtype=torch.float32)

    for name in label_names:
        if name == "No Finding":
            continue
        if name not in NIH_LABEL_NAMES:
            raise ValueError(f"Unknown NIH label: {name}")

        label_index = NIH_LABEL_NAMES.index(name)
        labels[label_index] = 1.0

    return labels


def _find_shards(root: Path, prefix: str) -> list[str]:
    """Recursively, find all parquet files in directory(basically shards of one big image file).
    The The images are stored in parquet files in my directory in the form of 
    train/test-*-of-*.parquet. This function finds all the parquet files in the directory 
    and returns a list of their paths. 
    """

    return sorted(str(path) for path in root.rglob("*.parquet") if path.name.lower().startswith(prefix.lower() + "-"))


def load_parquet_dataset(data_dir : str = "data")->DatasetDict: 
    
    """
    Load a dataset from parquet files in the specified directory.

    Args:
        data_dir (str): The directory containing the parquet files.

    Returns:
        DatasetDict: A dictionary containing the training and testing datasets.
    """
    # Load training dataset
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root.resolve()}")

    train_files = _find_shards(root, "train")
    test_files = _find_shards(root, "test")

    if not train_files:
        raise FileNotFoundError(
            f"No train-*.parquet files found under {root.resolve()}"
        )
    if not test_files:
        raise FileNotFoundError(
            f"No test-*.parquet files found under {root.resolve()}"
        )

    print(f"Found {len(train_files)} training shard(s).")
    print(f"Found {len(test_files)} testing shard(s).")

    return load_dataset(
        "parquet",
        data_files={"train": train_files, "test": test_files},
    )

def split_training_data(
    data: DatasetDict,
    validation_size: float = 0.1,
    patient_column: str = "patient_id",
    seed: int = 42,
) -> DatasetDict:    
    """Split training data while preserving the test set.
    This is for validation reasons. 
    When patient_id is available, patients—not individual images—are split.
    """

    train_data = data["train"]
    if patient_column in train_data.column_names:
        patient_ids = sorted(set(train_data[patient_column]))
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(len(patient_ids), generator=generator).tolist()
        validation_ids = set(
            patient_ids[i] for i in order[:max(1, int(len(patient_ids) * validation_size))]
        )
        validation_data = train_data.filter(
            lambda row: row[patient_column] in validation_ids
        )
        new_train_data = train_data.filter(
            lambda row: row[patient_column] not in validation_ids
        )
    else:
        print(
            f"WARNING: '{patient_column}' was not found. "
            "Using a row-level split may allow patient leakage."
        )
        split = train_data.train_test_split(test_size=validation_size, seed=seed)
        new_train_data, validation_data = split["train"], split["test"]

    return DatasetDict({
        "train": new_train_data,
        "validation": validation_data,
        "test": data["test"],
    })


def decode_image(value: Any) -> Image.Image:
    """Convert bytes, paths, dictionaries, or PIL images to RGB PIL images."""

    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(io.BytesIO(value["bytes"])).convert("RGB")
        if value.get("path") is not None:
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, (bytes, bytearray)):
        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    raise TypeError(f"Unsupported image representation: {type(value)}")


class ChestXrayDataset(TorchDataset):
    """PyTorch adapter that loads one image and image-level label at a time."""

    def __init__(
        self,
        hf_dataset: Dataset,
        transform=None,
        image_column: str = IMAGE_COLUMN,
        label_column: str = LABEL_COLUMN,
        label_columns: Optional[Sequence[str]] = None,
    ):
        self.dataset = hf_dataset
        self.transform = transform
        self.image_column = image_column
        self.label_column = label_column
        self.label_columns = list(label_columns) if label_columns else None

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.dataset[index]

        image = decode_image(row[self.image_column])

        if "label_names" in row and row["label_names"] is not None:
            labels = make_multihot_labels(row["label_names"])

        elif self.label_columns is not None:
            labels = torch.tensor(
            [float(row[name]) for name in self.label_columns],
            dtype=torch.float32,
        )

        else:
            labels = torch.tensor(
            row[self.label_column],
            dtype=torch.float32,
        ).flatten()

        if labels.numel() != len(NIH_LABEL_NAMES):
            raise ValueError("The labels of NIH database is predetermine at 14 labels.")

        if self.transform is not None:
            image = self.transform(image)

        return {
        "image": image,
        "labels": labels,
        "index": index,
    }
