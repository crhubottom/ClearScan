"""Run a trained MedSigLIP classifier on one local X-ray.
This is where you should be able to run the model on a local image and 
it should return 

    
"""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from .dataprocessing import ManualMedSigLIPPreprocessor
from .feedback import DEFAULT_LABEL_NAMES, layered_feedback
from .runmodel import MedSigLIPClassifier, choose_device


def main() -> None:
    parser = argparse.ArgumentParser()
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
    args = parser.parse_args()

    device = choose_device()
    print(f"Using device: {device}")

    image = Image.open(args.image).convert("RGB")
    processor = ManualMedSigLIPPreprocessor(mode=args.mode)
    pixel_values = processor(image).unsqueeze(0).to(device)

    model = MedSigLIPClassifier(
        model_path=args.model_path,
        num_labels=len(DEFAULT_LABEL_NAMES),
        freeze_encoder=True,
        aggregation=args.aggregation,
        local_files_only=True,
    ).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    with torch.no_grad():
        logits = model(pixel_values)
        probabilities = torch.sigmoid(logits)[0].cpu().tolist()

    print(layered_feedback(probabilities))


if __name__ == "__main__":
    main()
