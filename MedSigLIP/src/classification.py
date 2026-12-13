"""Run a trained MedSigLIP classifier on an inputed chest X-ray."""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from .dataprocessing import ManualMedSigLIPPreprocessor
from .dataset import NIH_LABEL_NAMES
from .feedback import layered_feedback
from .runmodel import MedSigLIPClassifier, choose_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify one local chest X-ray using a trained checkpoint."
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--mode",
        choices=["global", "tiles", "global_plus_overlay"],
        default="global",
    )
    parser.add_argument(
        "--aggregation",
        choices=["attention", "mean", "global_plus_max"],
        default="attention",
    )
    parser.add_argument("--tiles-per-dimension", type=int, default=3)
    args = parser.parse_args()

    device = choose_device()
    print(f"Using device: {device}")

    image = Image.open(args.image).convert("RGB")

    processor = ManualMedSigLIPPreprocessor(
        mode=args.mode,
        tile_size=448,
        tiles_per_dimension=args.tiles_per_dimension,
    )
    pixel_values = processor(image).unsqueeze(0).to(device)

    model = MedSigLIPClassifier(
        model_path=args.model_path,
        num_labels=len(NIH_LABEL_NAMES),
        freeze_encoder=True,
        aggregation=args.aggregation,
        local_files_only=True,
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Current training code saves model.state_dict() directly. This also
    # supports a future checkpoint saved inside a model_state_dict dictionary.
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    with torch.no_grad():
        logits = model(pixel_values)
        probabilities = torch.sigmoid(logits)[0].cpu().tolist()

    print(layered_feedback(probabilities))


if __name__ == "__main__":
    main()
