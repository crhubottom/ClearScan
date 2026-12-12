from __future__ import annotations

import os
import time
from pathlib import Path
from multiprocessing import freeze_support

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


#To run this you must download and extract the entire 45gb NIH xray dataset to the datasets folder







PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "NIH"
IMAGE_DIR = DATASET_DIR / "images_002"
LABELS_PATH = DATASET_DIR / "Data_Entry_2017.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Training settings.
BATCH_SIZE = 64
NUM_WORKERS = 1
NUM_EPOCHS = 25
THRESHOLD = 0.5


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "datasets" / "fullNIH"


LABELS_PATH_OPTIONS = [
    DATASET_DIR / "Data_Entry_2017.csv",
    DATASET_DIR / "archive" / "Data_Entry_2017.csv",
]

LABELS_PATH = next(
    (path for path in LABELS_PATH_OPTIONS if path.exists()),
    None
)

if LABELS_PATH is None:
    raise FileNotFoundError(
        f"Could not find Data_Entry_2017.csv inside {DATASET_DIR}"
    )

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

class NIHChestXrayDataset(Dataset):
    # Store image information and the transformations used by the DataLoader.
    def __init__(self, dataframe, class_names, label_to_index, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.class_names = class_names
        self.label_to_index = label_to_index
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        # Load one image and convert it to three color channels.
        row = self.dataframe.iloc[index]

        with Image.open(row["image_path"]) as image_file:
            image = image_file.convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Create a multi-label target vector for this image.
        target = torch.zeros(
            len(self.class_names),
            dtype=torch.float32
        )

        for label in row["Finding Labels"].split("|"):
            if label in self.label_to_index:
                target[self.label_to_index[label]] = 1.0

        return image, target


def load_data():
    # Read the metadata and find all image files in the dataset folders.
    df_data = pd.read_csv(LABELS_PATH)

    image_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".tif",
        ".tiff"
    }

    # Search recursively through every image folder:
    # images_001, images_002, ..., images_012
    image_files = sorted(
        path
        for path in DATASET_DIR.rglob("*")
        if (
            path.is_file()
            and path.suffix.lower() in image_extensions
        )
    )

    if not image_files:
        raise FileNotFoundError(
            f"No image files were found inside {DATASET_DIR}"
        )

    df_images = pd.DataFrame({
        "image_path": [str(path) for path in image_files],
        "Image Index": [path.name for path in image_files]
    })

    # Prevent duplicate rows if the same image exists in multiple folders
    df_images = df_images.drop_duplicates(
        subset=["Image Index"]
    ).reset_index(drop=True)

    df_matched = df_images.merge(
        df_data,
        on="Image Index",
        how="left"
    )

    matched_count = df_matched["Finding Labels"].notna().sum()
    unmatched_count = df_matched["Finding Labels"].isna().sum()

    print("Image folders searched:", DATASET_DIR)
    print("Images found:", len(df_images))
    print("Matched images:", matched_count)
    print("Unmatched images:", unmatched_count)

    # Keep only images with valid metadata
    df_model = df_matched.dropna(
        subset=["Finding Labels", "Patient ID"]
    ).copy()

    class_names = sorted({
        label
        for labels in df_model["Finding Labels"]
        for label in labels.split("|")
    })

    label_to_index = {
        label: index
        for index, label in enumerate(class_names)
    }

    # Split by patient so images from one patient cannot appear in multiple sets.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_indices, temp_indices = next(
        splitter.split(
            df_model,
            groups=df_model["Patient ID"]
        )
    )

    df_train = df_model.iloc[train_indices].reset_index(drop=True)
    df_temp = df_model.iloc[temp_indices].reset_index(drop=True)

    splitter_temp = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_indices, test_indices = next(
        splitter_temp.split(
            df_temp,
            groups=df_temp["Patient ID"]
        )
    )

    df_val = df_temp.iloc[val_indices].reset_index(drop=True)
    df_test = df_temp.iloc[test_indices].reset_index(drop=True)

    print("Classes:", class_names)
    print("Number of classes:", len(class_names))
    print("Training images:", len(df_train))
    print("Validation images:", len(df_val))
    print("Testing images:", len(df_test))

    return (
        df_train,
        df_val,
        df_test,
        class_names,
        label_to_index
    )


def create_dataloaders(
    df_train,
    df_val,
    df_test,
    class_names,
    label_to_index,
    device
):
    # Training uses random augmentation; validation and testing use fixed transforms.
    data_transforms = {
        "train": transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(
                224,
                scale=(0.85, 1.0)
            ),
            transforms.RandomRotation(5),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ]),
        "val": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])
    }

    image_datasets = {
        "train": NIHChestXrayDataset(
            df_train,
            class_names,
            label_to_index,
            data_transforms["train"]
        ),
        "val": NIHChestXrayDataset(
            df_val,
            class_names,
            label_to_index,
            data_transforms["val"]
        ),
        "test": NIHChestXrayDataset(
            df_test,
            class_names,
            label_to_index,
            data_transforms["val"]
        )
    }

    use_cuda = device.type == "cuda"

    # DataLoaders provide images in batches during training and evaluation.
    dataloaders = {
        "train": DataLoader(
            image_datasets["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=use_cuda,
            persistent_workers=False
        ),
        "val": DataLoader(
            image_datasets["val"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=use_cuda,
            persistent_workers=False
        ),
        "test": DataLoader(
            image_datasets["test"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=use_cuda,
            persistent_workers=False
        )
    }

    dataset_sizes = {
        split: len(image_datasets[split])
        for split in image_datasets
    }

    return image_datasets, dataloaders, dataset_sizes


def calculate_pos_weight(df_train, class_names, label_to_index, device):
    """Calculate a larger loss weight for rare positive labels."""
    targets = np.zeros(
        (len(df_train), len(class_names)),
        dtype=np.float32
    )

    for row_index, labels in enumerate(df_train["Finding Labels"]):
        for label in labels.split("|"):
            if label in label_to_index:
                targets[row_index, label_to_index[label]] = 1.0

    positive_counts = targets.sum(axis=0)
    negative_counts = len(targets) - positive_counts
    weights = negative_counts / np.maximum(positive_counts, 1.0)

    print("Training positives by class:")
    for class_name, count in zip(class_names, positive_counts):
        print(f"  {class_name}: {int(count)}")

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )


def train_model(
    model,
    criterion,
    optimizer,
    scheduler,
    dataloaders,
    dataset_sizes,
    class_names,
    device,
    output_path,
    num_epochs=25,
    threshold=0.5
):
    # Train the model and keep the checkpoint with the best validation F1 score.
    since = time.time()
    best_val_f1 = -1.0

    torch.save(model.state_dict(), output_path)

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 30)

        for phase in ["train", "val"]:
            # Training updates weights; validation only measures performance.
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            samples_seen = 0
            all_predictions = []
            all_targets = []
            num_batches = len(dataloaders[phase])

            for batch_idx, (inputs, labels) in enumerate(
                dataloaders[phase],
                start=1
            ):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).float()

                optimizer.zero_grad(set_to_none=True)

                with torch.set_grad_enabled(phase == "train"):
                    # ResNet returns one logit for each possible condition.
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)

                    if phase == "train":
                        # Compute gradients and update the model parameters.
                        loss.backward()
                        optimizer.step()

                # Convert logits to probabilities and apply the classification threshold.
                probabilities = torch.sigmoid(outputs)
                predictions = (probabilities >= threshold).int()

                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                samples_seen += batch_size

                all_predictions.append(
                    predictions.detach().cpu().numpy()
                )
                all_targets.append(
                    labels.detach().cpu().numpy()
                )

                if (
                    batch_idx % 10 == 0
                    or batch_idx == 1
                    or batch_idx == num_batches
                ):
                    average_loss = running_loss / samples_seen

                    if torch.cuda.is_available():
                        gpu_memory = (
                            torch.cuda.memory_allocated()
                            / 1024**3
                        )
                        gpu_text = (
                            f" | GPU memory: {gpu_memory:.2f} GB"
                        )
                    else:
                        gpu_text = ""

                    print(
                        f"{phase} batch {batch_idx}/{num_batches} "
                        f"({100 * batch_idx / num_batches:.1f}%) "
                        f"loss: {average_loss:.4f}{gpu_text}",
                        flush=True
                    )

            if phase == "train" and scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]

            all_predictions = np.concatenate(
                all_predictions,
                axis=0
            )
            all_targets = np.concatenate(
                all_targets,
                axis=0
            )

            macro_f1 = f1_score(
                all_targets,
                all_predictions,
                average="macro",
                zero_division=0
            )
            micro_f1 = f1_score(
                all_targets,
                all_predictions,
                average="micro",
                zero_division=0
            )
            per_class_f1 = f1_score(
                all_targets,
                all_predictions,
                average=None,
                zero_division=0
            )

            if phase == "val":
                print("Per-class validation F1:")
                for class_name, score in zip(class_names, per_class_f1):
                    print(f"  {class_name}: {score:.4f}")

            print(
                f"{phase} complete | "
                f"Loss: {epoch_loss:.4f} | "
                f"Macro F1: {macro_f1:.4f} | "
                f"Micro F1: {micro_f1:.4f}"
            )

            if phase == "val" and macro_f1 > best_val_f1:
                best_val_f1 = macro_f1
                torch.save(model.state_dict(), output_path)
                print(
                    f"New best model saved: "
                    f"validation Macro F1 = {best_val_f1:.4f}"
                )

    elapsed = time.time() - since
    print(
        f"\nTraining complete in "
        f"{elapsed // 60:.0f}m {elapsed % 60:.0f}s"
    )
    print(f"Best validation Macro F1: {best_val_f1:.4f}")

    model.load_state_dict(
        torch.load(
            output_path,
            map_location=device,
            weights_only=True
        )
    )

    return model


def visualize_model(model, dataloaders, class_names, device, num_images=6):
    # Display validation images with their predicted and actual labels.
    was_training = model.training
    model.eval()

    rows = (num_images + 1) // 2
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(12, rows * 5)
    )
    axes = np.atleast_1d(axes).flatten()
    images_so_far = 0

    with torch.no_grad():
        for inputs, labels in dataloaders["val"]:
            inputs = inputs.to(device)
            outputs = model(inputs)
            predictions = torch.sigmoid(outputs) >= 0.5

            for j in range(inputs.size(0)):
                if images_so_far >= num_images:
                    break

                image = inputs[j].cpu().numpy().transpose((1, 2, 0))
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                image = np.clip(std * image + mean, 0, 1)

                predicted_labels = [
                    class_names[k]
                    for k, value in enumerate(predictions[j])
                    if value
                ]
                actual_labels = [
                    class_names[k]
                    for k, value in enumerate(labels[j])
                    if value
                ]

                axes[images_so_far].imshow(image)
                axes[images_so_far].axis("off")
                axes[images_so_far].set_title(
                    "Predicted: "
                    + (", ".join(predicted_labels) or "None")
                    + "\nActual: "
                    + (", ".join(actual_labels) or "None"),
                    fontsize=9
                )
                images_so_far += 1

            if images_so_far >= num_images:
                break

    for axis in axes[images_so_far:]:
        axis.axis("off")

    plt.tight_layout()
    plt.show()
    model.train(mode=was_training)


def main():
    # Select the GPU when available; otherwise use the CPU.
    cudnn.benchmark = True

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    (
        df_train,
        df_val,
        df_test,
        class_names,
        label_to_index
    ) = load_data()

    _, dataloaders, dataset_sizes = create_dataloaders(
        df_train,
        df_val,
        df_test,
        class_names,
        label_to_index,
        device
    )

    images, labels = next(iter(dataloaders["train"]))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("First image labels:", labels[0])

    # Load a ResNet-18 pretrained on ImageNet.
    model_ft = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

    # Replace the final layer so it predicts all NIH conditions.
    num_ftrs = model_ft.fc.in_features
    model_ft.fc = nn.Linear(
        num_ftrs,
        len(class_names)
    )
    model_ft = model_ft.to(device)

    pos_weight = calculate_pos_weight(
        df_train,
        class_names,
        label_to_index,
        device
    )

    # BCEWithLogitsLoss works because an image may have multiple labels.
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )
    optimizer_ft = optim.SGD(
        model_ft.parameters(),
        lr=0.001,
        momentum=0.9
    )
    # Reduce the learning rate every seven epochs.
    exp_lr_scheduler = lr_scheduler.StepLR(
        optimizer_ft,
        step_size=7,
        gamma=0.1
    )

    output_path = MODEL_DIR / "best_resnet18_nih.pt"

    model_ft = train_model(
        model_ft,
        criterion,
        optimizer_ft,
        exp_lr_scheduler,
        dataloaders,
        dataset_sizes,
        class_names,
        device,
        output_path,
        num_epochs=NUM_EPOCHS,
        threshold=THRESHOLD
    )

    visualize_model(
        model_ft,
        dataloaders,
        class_names,
        device
    )


if __name__ == "__main__":
    freeze_support()
    main()
