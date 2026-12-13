from __future__ import annotations

from .dataset import (
    NIH_LABEL_NAMES,
    load_parquet_dataset,
    split_training_data,
)

import numpy as np
import torch
import argparse
import json

from pathlib import Path 
from transformers import AutoModel 
from typing import Literal 
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader



"""Train, validate, test, and evaluate a supervised MedSigLIP classifier.

This is supervised fine-tuning, not zero-shot inference. The model uses the
MedSigLIP vision encoder and adds a 14-label NIH classification head.

Example:

    python3 -m src.model --data-dir data --model-path-models/medsiglip-448  --mode global or tiles or global_plus_overlay --epochs 3 --learning-rate 0.0001 --fine-tune


"""

from .dataprocessing import ManualMedSigLIPPreprocessor, collate_images
from .dataset import (
    ChestXrayDataset,
    IMAGE_COLUMN,
    LABEL_COLUMN,
    load_parquet_dataset,
    split_training_data,
)

#this is really just for me , I had Chat write this func. I wanted to see if there was a way 
#for me to test Apple Silicon GPUs using Apple's Metal Performance Shaders framework. 
def choose_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")



def compute_pos_weight(train_data):
    """Calculate one positive-class weight for each NIH finding."""

    num_labels = len(NIH_LABEL_NAMES)
    positive_counts = torch.zeros(num_labels)

    for row in train_data:
        for name in row["label_names"]:
            if name in NIH_LABEL_NAMES:
                index = NIH_LABEL_NAMES.index(name)
                positive_counts[index] += 1

    total_examples = len(train_data)
    negative_counts = total_examples - positive_counts

    # Avoid division by zero and prevent extreme weights
    pos_weight = negative_counts / positive_counts.clamp(min=1)
    pos_weight = pos_weight.clamp(max=20.0)

    return pos_weight

class MedSigLIPClassifier(nn.Module):
    """MedSigLIP vision encoder with optional learned attention/MIL pooling."""

    def __init__(
        self,
        model_path: str,
        num_labels: int = 14,
        freeze_encoder: bool = True,
        aggregation: Literal["attention", "mean", "global_plus_max"] = "attention",
        max_views: int = 10,
        local_files_only: bool = True,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=local_files_only,
        )
        self.aggregation = aggregation
        self.max_views = max_views
        #self.freeze encoder = freeze_encoder i want to freeze the encoder so that it doesn't get updated during training.
        self.freeze_encoder = freeze_encoder

        hidden_size = self.encoder.config.vision_config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)

        # A learned position tells attention which tile location it is seeing.
        self.view_position = nn.Parameter(torch.zeros(max_views, hidden_size))
        nn.init.normal_(self.view_position, std=0.02)

        attention_hidden = max(32, hidden_size // 4)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, attention_hidden),
            nn.Tanh(),
            nn.Linear(attention_hidden, 1),
        )

        if freeze_encoder:
            for parameter in self.encoder.parameters():
                parameter.requires_grad = False

    def encode_views(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        
        """

        if pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(1)
        
        batch_size, view_count, channels, height, width = pixel_values.shape

        if view_count > self.max_views:
            raise ValueError(
                f"Received {view_count} views; "
                f"max_views is {self.max_views}"
        )

        flat_pixels = pixel_values.reshape(
            batch_size * view_count,
            channels,
            height,
            width,
        )

        if self.freeze_encoder:
            with torch.inference_mode():
                vision_output = self.encoder.vision_model(
                pixel_values=flat_pixels
            )
        else:
            vision_output = self.encoder.vision_model(
            pixel_values=flat_pixels
        )

        embeddings = vision_output.pooler_output

        return embeddings.reshape(batch_size, view_count, -1)

    def aggregate_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        view_count = embeddings.shape[1]
        embeddings = embeddings + self.view_position[:view_count].unsqueeze(0)

        if self.aggregation == "attention":
            attention_logits = self.attention(embeddings)
            attention_weights = torch.softmax(attention_logits, dim=1)
            return (attention_weights * embeddings).sum(dim=1)

        if self.aggregation == "mean":
            return embeddings.mean(dim=1)

        # Global view is index 0; local tiles are indexes 1 onward.
        if view_count == 1:
            return embeddings[:, 0, :]
        return torch.cat(
            [embeddings[:, 0, :], embeddings[:, 1:, :].max(dim=1).values],
            dim=1,
        )[:, : embeddings.shape[-1]]

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.encode_views(pixel_values)

        if self.aggregation == "global_plus_max" and embeddings.shape[1] > 1:
            # Apply the classifier to each view, then combine logits.
            view_logits = self.classifier(embeddings)
            global_logits = view_logits[:, 0, :]
            local_logits = view_logits[:, 1:, :]
            return 0.5 * global_logits + 0.5 * local_logits.max(dim=1).values

        pooled = self.aggregate_embeddings(embeddings)
        return self.classifier(pooled)

def multilabel_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    return nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels.float(),
        pos_weight=pos_weight,
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: None,
    pos_weight: None,
) -> tuple[float, np.ndarray, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_probabilities = []
    all_labels = []

    for batch in loader:
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(pixel_values)
            loss = multilabel_loss(logits, labels, pos_weight)

        if training:
            loss.backward()
            optimizer.step()

        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        all_probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    probabilities = np.concatenate(all_probabilities, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return total_loss / len(loader.dataset), probabilities, labels

def calculate_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Calculate robust multi-label metrics even if a class lacks positives."""

    predictions = (probabilities >= threshold).astype(int)
    aucs = []
    average_precisions = []

    for class_index in range(labels.shape[1]):
        if len(np.unique(labels[:, class_index])) > 1:
            aucs.append(roc_auc_score(labels[:, class_index], probabilities[:, class_index]))
            average_precisions.append(
                average_precision_score(labels[:, class_index], probabilities[:, class_index])
            )

    return {
        "macro_auroc": float(np.mean(aucs)) if aucs else None,
        "macro_pr_auc": float(np.mean(average_precisions)) if average_precisions else None,
        "macro_f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, predictions, average="micro", zero_division=0)),
        "classes_used_for_auc": len(aucs),
    }

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight=None,
) -> dict:
    loss, probabilities, labels = run_epoch(
        model, loader, device, optimizer=None, pos_weight=pos_weight
    )
    metrics = calculate_metrics(probabilities, labels)
    metrics["loss"] = float(loss)
    return metrics


def build_loaders(args, data):
    processor = ManualMedSigLIPPreprocessor(
        mode=args.mode,
        tile_size=448,
        tiles_per_dimension=3,
    )

    train_dataset = ChestXrayDataset(data["train"], transform=processor)
    validation_dataset = ChestXrayDataset(data["validation"], transform=processor)
    test_dataset = ChestXrayDataset(data["test"], transform=processor)

    common = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "collate_fn": collate_images,
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(validation_dataset, shuffle=False, **common),
        DataLoader(test_dataset, shuffle=False, **common),
    )


def main() -> None:
   
   #from the command line, we can pass arguements , look below for them 
   
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", default="checkpoints/medsiglip_best.pt")
    parser.add_argument("--mode", choices=["global", "tiles", "global_plus_overlay"], default="global")
    parser.add_argument("--aggregation", choices=["attention", "mean", "global_plus_max"], default="attention")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune", action="store_true")
    args = parser.parse_args()

    device = choose_device()
    print(f"Using device: {device}")

    data = load_parquet_dataset(args.data_dir)
    data = split_training_data(data)

# /i have to limit the amount of images scanned for practicality, other training takes too long.  
    # Temporary development limits
    train_limit = 3500
    validation_limit = 700
    test_limit = 700

    

    data["train"] = (
    data["train"]
    .shuffle(seed=42)
    .select(range(min(train_limit, len(data["train"]))))
)

    data["validation"] = (
    data["validation"]
    .shuffle(seed=43)
    .select(range(min(validation_limit, len(data["validation"]))))
)

    data["test"] = (
    data["test"]
    .shuffle(seed=44)
    .select(range(min(test_limit, len(data["test"]))))
)   

    pos_weight = compute_pos_weight(data["train"]).to(device)
    
    train_loader, validation_loader, test_loader = build_loaders(args, data)

    model = MedSigLIPClassifier(
        model_path=args.model_path,
        freeze_encoder=not args.fine_tune,
        aggregation=args.aggregation,
        local_files_only=True,
    ).to(device)

    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate)
   

    best_score = -float("inf")
    best_metrics = None
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(
            model,
            train_loader,
            device,
            optimizer=optimizer,
            pos_weight=pos_weight,
        )

        validation_metrics = evaluate_model(
            model,
            validation_loader,
            device,
        )
        
        score = (
            validation_metrics["macro_auroc"]
            if validation_metrics["macro_auroc"] is not None
            else -validation_metrics["loss"]
        )

        print(
        f"Epoch {epoch}: "
        f"train_loss={train_loss:.4f}, "
        f"val_loss={validation_metrics['loss']:.4f}, "
        f"val_macro_auroc={validation_metrics['macro_auroc']}"
        )

        if score > best_score:
            best_score = score
            best_metrics = validation_metrics
            torch.save(model.state_dict(), args.output)

    model.load_state_dict(torch.load(args.output, map_location=device))
    test_metrics = evaluate_model(model, test_loader, device)
    print("Best validation metrics:", best_metrics)
    print("Final test metrics:", test_metrics)

    results_path = Path(args.output).with_suffix(".metrics.json")
    results_path.write_text(json.dumps({
        "validation": best_metrics,
        "test": test_metrics,
        "device": str(device),
        "mode": args.mode,
        "aggregation": args.aggregation,
        "fine_tuned": args.fine_tune,
    }, indent=2))
    print(f"Saved metrics to {results_path}")


if __name__ == "__main__":
    main()
