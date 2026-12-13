[README.md](https://github.com/user-attachments/files/36276095/README.md)
# MedSigLIP NIH Chest X-Ray Classification

## Overview

This project performs supervised multi-label chest X-ray classification using
the vision encoder from Google's MedSigLIP-448 model. It predicts the 14 NIH
chest X-ray findings:

`Atelectasis`, `Cardiomegaly`, `Effusion`, `Infiltration`, `Mass`, `Nodule`,
`Pneumonia`, `Pneumothorax`, `Consolidation`, `Edema`, `Emphysema`, `Fibrosis`,
`Pleural_Thickening`, and `Hernia`.

This is not zero-shot classification. The project adds a trainable
classification head to MedSigLIP's pretrained vision encoder. The text printed
after prediction is deterministic, template-based feedback from the numerical
model scores. It is not generated medical reasoning and is not a diagnosis.

## Required layout

Run commands from the project directory:

```text
MegSigLIP/
├── data/
│   ├── train-...-of-....parquet
│   └── test-...-of-....parquet
├── model_files/
│   ├── config.json
│   ├── preprocessor_config.json
│   ├── tokenizer_config.json
│   ├── special_tokens_map.json
│   └── model.safetensors
|   └── spiece.model
|   └── tokenizer.json          
├── src/
│   ├── dataset.py
│   ├── dataprocessing.py
│   ├── feedback.py
│   ├── runmodel.py
│   └── classification.py
├── requirements.txt
└── README.md
```

## Download required files

Download the NIH chest X-ray dataset from its Hugging Face dataset page and
place every `train-*.parquet` and `test-*.parquet` shard in `data/`.

Download MedSigLIP-448 from:

<https://huggingface.co/google/medsiglip-448>

Place its files in `model_files/`. The JSON configuration files alone are not
enough: the actual model weights, normally named `model.safetensors`, must be
present. Hugging Face may require accepting Google's Health AI Developer
Foundations terms before downloading the model.

## Installation

From the project directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On macOS, the code uses Apple's MPS backend when available. The message saying
that distributed redirects are unsupported on macOS is a PyTorch warning and
does not by itself indicate a failure.

## Data loading and splitting

`dataset.py` recursively finds Parquet files beginning with `train-` or
`test-`, then loads them with the Hugging Face `datasets` library.

When `patient_id` is available, the training data is split by patient rather
than by individual image. This helps prevent images from the same patient from
appearing in both training and validation. The official test split remains
separate.

The dataset adapter reads the image from the `image` column. It uses
`label_names` to construct a 14-element multi-label target vector and falls
back to `labels` when necessary.

## Image preprocessing and views

MedSigLIP-448 expects 448×448 RGB image tensors. `dataprocessing.py`:

1. Converts images to RGB.
2. Resizes images with bicubic resampling.
3. Converts pixel values from 0–255 to 0–1.
4. Normalizes using mean `0.5` and standard deviation `0.5`, approximately
   producing values in `[-1, 1]`.
5. Converts the image from height-width-channel format to PyTorch
   channel-height-width format.

### View modes

`global` resizes the complete 1024×1024 X-ray to one 448×448 image. This keeps
global anatomical context but may make small lesions less visible.

`tiles` creates nine local 448×448 crops using a 3×3 grid. The crops come from
the original image, so they preserve more local detail than shrinking the
entire image.

`global_plus_overlay` is named for the combined global-and-local view strategy.
It does **not** blend or literally overlay pixels. It returns:

```text
1 global resized image + 9 local tiles = 10 views per X-ray
```

With a 1024×1024 image and 448×448 tiles, the tile starts are approximately
`[0, 288, 576]` in each dimension, creating overlapping crops. This reduces
the chance that a finding is cut off at a tile boundary while retaining local
detail.

The model processes these views and combines their embeddings using the chosen
aggregation method. Therefore, `--batch-size 1` still means ten images are
processed for one X-ray when using `global_plus_overlay`.

## Aggregation and fine-tuning

The available aggregation methods are:

- `attention`: learns which views are most useful.
- `mean`: gives every view equal weight.
- `global_plus_max`: combines the global prediction with the strongest local
  prediction.

By default, the pretrained MedSigLIP encoder is frozen. The classification
head, attention layer, and view-position parameters can still train. This is
the recommended starting point on a personal Mac.

Using `--fine-tune` updates the entire MedSigLIP encoder as well. This requires
substantially more memory and usually requires a smaller learning rate.

## Training

The current code uses development limits of approximately:

```python
train_limit = 1000
validation_limit = 100
test_limit = 100
```

These limits make experiments faster. For final reporting, remove the test
subset limit and evaluate on the complete official test set. Do not use the
test set to tune model settings or thresholds.

Run a one-epoch global experiment:

```bash
python3 -u -m src.runmodel --data-dir data --model-path model_files --mode global --aggregation attention --epochs 1 --batch-size 1 --learning-rate 0.0003
```

Run frozen global training for three epochs:

```bash
python3 -u -m src.runmodel --data-dir data --model-path model_files --mode global --aggregation attention --epochs 3 --batch-size 1 --learning-rate 0.0003 --output checkpoints/global_frozen.pt
```

Run global-plus-tiles training:

```bash
python3 -u -m src.runmodel --data-dir data --model-path model_files --mode global_plus_overlay --aggregation attention --epochs 1 --batch-size 1 --learning-rate 0.0003 --output checkpoints/global_tiles_frozen.pt
```

Run global fine-tuning with a smaller learning rate:

```bash
python3 -u -m src.runmodel --data-dir data --model-path model_files --mode global --aggregation attention --epochs 1 --batch-size 1 --fine-tune --learning-rate 0.00001 --output checkpoints/global_finetuned.pt
```

For a frozen encoder and a new classification head, a starting learning rate
around `3e-4` to `1e-3` is reasonable. For full encoder fine-tuning, begin
around `1e-5` or smaller. Compare settings using validation metrics.

## Loss and class imbalance

The training code calculates a positive-class weight for each finding using
training labels. Weighted binary cross-entropy gives greater importance to
rare positive findings. Because training loss is weighted, it should not be
compared directly with an unweighted validation loss.

## Evaluation

The model reports macro AUROC, macro PR-AUC, macro-F1, micro-F1, and loss.
AUROC and PR-AUC are especially useful for this imbalanced multi-label task.

After the best checkpoint is loaded, the code tunes one classification
threshold per disease using validation predictions. Those thresholds are then
applied to the test predictions. The test labels are not used to tune the
thresholds.

The final test set should be used only for final reporting. A small test limit
is acceptable during development, but it should not be the final reported
result.

## Checkpoints and metrics

The default checkpoint is:

```text
checkpoints/medsiglip_best.pt
```

The checkpoint is created when validation performance improves. The run also
writes a metrics file beside it:

```text
checkpoints/medsiglip_best.metrics.json
```

This file records validation metrics, test metrics, thresholds, device, view
mode, aggregation method, and whether fine-tuning was enabled.

## Classify one local X-ray

After training creates a checkpoint, run:

```bash
python3 -u -m src.classification --image path/to/xray.png --model-path model_files --checkpoint checkpoints/global_frozen.pt --mode global --aggregation attention
```

The mode and aggregation method must match the configuration used to train the
checkpoint. For a global-plus-tiles checkpoint:

```bash
python3 -u -m src.classification --image path/to/xray.png --model-path model_files --checkpoint checkpoints/global_tiles_frozen.pt --mode global_plus_overlay --aggregation attention --tiles-per-dimension 3
```

## Troubleshooting

Run commands from the project directory and use module execution:

```bash
python3 -u -m src.runmodel ...
```

Do not run `src/runmodel.py` directly when the code uses relative imports such
as `from .dataset import ...`.

If MPS runs out of memory, use `global` mode, keep batch size at 1, freeze the
encoder, or reduce the number of local views. The macOS redirect warning is not
itself a model failure.

## Limitations

The global 448×448 view can lose small-lesion detail. Tiles help preserve local
detail but increase runtime and memory use. NIH labels may be noisy and are
highly imbalanced. MedSigLIP's pretraining provides a strong starting point,
but this task still requires independent validation on the target dataset.

This project is for research and education. Its outputs are not clinical
diagnoses and should not be used for treatment or patient-management decisions.
