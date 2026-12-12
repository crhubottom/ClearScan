from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

#this file is used to test the model once training is complete

MODEL_PATH = Path("../Final_Models/best_resnet18_nih.pt")
IMAGE_PATH = Path("test_xray.jpg")

CLASS_NAMES = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "No Finding",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

THRESHOLD = 0.5

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Recreate the same model architecture
model = models.resnet18(weights=None)
model.fc = nn.Linear(
    model.fc.in_features,
    len(CLASS_NAMES)
)

# Load the trained weights
model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model = model.to(device)
model.eval()

# Use the same preprocessing as validation/testing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

# Load and preprocess the X-ray
image = Image.open(IMAGE_PATH).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(device)

# Make prediction
with torch.no_grad():
    logits = model(image_tensor)
    probabilities = torch.sigmoid(logits)[0]

print(f"\nPredictions for: {IMAGE_PATH}")
print("-" * 40)

predicted_any = False

for class_name, probability in zip(CLASS_NAMES, probabilities):
    probability_percent = probability.item() * 100

    if probability >= THRESHOLD:
        print(f"{class_name}: {probability_percent:.2f}%")
        predicted_any = True

if not predicted_any:
    print("No conditions exceeded the prediction threshold.")

print("\nAll probabilities:")
for class_name, probability in zip(CLASS_NAMES, probabilities):
    print(f"{class_name}: {probability.item() * 100:.2f}%")