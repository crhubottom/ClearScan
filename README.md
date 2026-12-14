Read skill `python-fact-grounded-coding`
Completed with input: {"skill":"python-fact-grounded-coding"}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/README.md"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/requirements.txt"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/README.md"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/requirements.txt"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/src/classification.py"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/src/runmodel.py"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/ResNet/train.py"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/ResNet/tester.py"
}

I’m auditing the implemented components and data assumptions so the README distinguishes working code from placeholders and reports honest reproducibility constraints.

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/src/dataset.py"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/src/dataprocessing.py"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/src/feedback.py"
}

Find files matching `**/*`

Find files matching `**/*`

Find files matching `**/*`

Find files matching `*`

Search for `(accuracy|auc|AUROC|precision|recall|f1|checkpoint|model|TODO|placeholder)`

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/.gitignore"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/model_files/README.md"
}

Read , lines 1 to 12
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/datasets/chest-xray-17-diseases/xray_chest.csv",
  "view_range": [
    1,
    12
  ]
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/data/test.txt"
}

Read 
Completed with input: {
  "path": "/Users/tuetran/Documents/San Diego State University/SDSU_Courses/FALL26_Classes/SDSUFA26_CS549_CS450/CS450 Group Project/ClearScan/MedSigLIP/model_files/test.txt"
}

Search for `(model.safetensors|weights|download|placeholder|todo|missing|size)`

I assessed the repository, but this session is read-only, so I did not overwrite `ClearScan/README.md`.

# ClearScan

ClearScan is a research prototype for supervised, multi-label chest X-ray classification. It currently contains:

- A ResNet-18 NIH ChestXray14 baseline
- A MedSigLIP supervised-classification experiment
- EDA notebooks
- A small, separate 17-class chest-X-ray dataset
- A trained ResNet-18 checkpoint

> **Safety notice:** ClearScan is an academic research project, not a medical device or clinical diagnostic system. Its outputs must not be used for diagnosis, treatment, or patient-management decisions.

## Repository Status

| Component | Status |
|---|---|
| ResNet-18 training | Implemented |
| Trained ResNet-18 checkpoint | Available in `Final_Models/` |
| ResNet-18 inference | Implemented with known reproducibility requirements |
| MedSigLIP training | Implemented |
| MedSigLIP inference | Implemented |
| MedSigLIP encoder weights | Not included; must be downloaded |
| MedSigLIP data shards | Not included |
| Patient-centered feedback | Template-based, not LLM-generated |
| Tests and CI | Not present |
| Clinical validation | Not performed |
| License | Not specified |

## Project Layout

```text
ClearScan/
├── EDA/
│   └── nih-chest-xrays-EDA.ipynb
├── Final_Models/
│   └── best_resnet18_nih.pt
├── MedSigLIP/
│   ├── data/
│   ├── model_files/
│   ├── src/
│   ├── requirements.txt
│   └── README.md
├── ResNet/
│   ├── ResNetCNN.ipynb
│   ├── train.py
│   └── tester.py
├── datasets/
│   └── chest-xray-17-diseases/
├── requirements.txt
├── .gitignore
└── README.md
```

## Implemented Experiments

### 1. ResNet-18

`ResNet/train.py` performs:

- NIH ChestXray14 multi-label classification
- Patient-level train/validation/test splitting
- BCE loss with positive-class weights
- Transfer learning with pretrained ResNet-18
- Validation-based checkpoint selection using macro-F1
- Fixed 0.5 classification threshold
- Random augmentation and ImageNet normalization

The script expects the NIH data under `datasets/fullNIH/` with:

- `Data_Entry_2017.csv`
- `images_001/` through `images_012/`, or all images recursively beneath `datasets/fullNIH/`

The existing checkpoint is `Final_Models/best_resnet18_nih.pt`.

### 2. MedSigLIP

`MedSigLIP/src/runmodel.py` uses Google MedSigLIP-448 as a frozen or fine-tuned vision encoder with:

- A 14-output supervised classification head
- Three image-view modes
- Attention, mean, or global-plus-max aggregation
- Weighted binary cross-entropy
- Patient-level validation splitting when `patient_id` is available
- Validation-tuned per-class thresholds
- Macro-AUROC, macro-PR-AUC, macro-F1, micro-F1, and loss

Supported NIH findings are:

```text
Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule,
Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis,
Pleural_Thickening, Hernia
```

## Environment

Python 3.10 or newer is recommended.

Create separate environments for the two implementations.

### MedSigLIP environment

```bash
cd "ClearScan/MedSigLIP"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### ResNet environment

```bash
cd "ClearScan"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The root `requirements.txt` is an older mixed dependency list. The MedSigLIP environment should use `MedSigLIP/requirements.txt`.

## Reproducing MedSigLIP Experiments

### 1. Obtain external data

Download the NIH Chest X-Ray Hugging Face Parquet dataset and place all `train-*.parquet` and `test-*.parquet` shards in:

```text
MedSigLIP/data/
```

### 2. Obtain MedSigLIP weights

Download [google/medsiglip-448](https://huggingface.co/google/medsiglip-448) and place the model files in:

```text
MedSigLIP/model_files/
```

The following encoder weight file is required:

```text
MedSigLIP/model_files/model.safetensors
```

The JSON and tokenizer files already present are not sufficient to load encoder weights.

Google's model terms may require authentication and acceptance of license terms.

### 3. Run training

From `ClearScan/MedSigLIP/`:

```bash
python3 -u -m src.runmodel \
  --data-dir data \
  --model-path model_files \
  --mode global \
  --aggregation attention \
  --epochs 3 \
  --batch-size 1 \
  --learning-rate 0.0003 \
  --output checkpoints/global_frozen.pt
```

Global plus overlapping tiles:

```bash
python3 -u -m src.runmodel \
  --data-dir data \
  --model-path model_files \
  --mode global_plus_overlay \
  --aggregation attention \
  --epochs 3 \
  --batch-size 1 \
  --learning-rate 0.0003 \
  --output checkpoints/global_tiles_frozen.pt
```

Full encoder fine-tuning:

```bash
python3 -u -m src.runmodel \
  --data-dir data \
  --model-path model_files \
  --mode global \
  --aggregation attention \
  --epochs 1 \
  --batch-size 1 \
  --fine-tune \
  --learning-rate 0.00001 \
  --output checkpoints/global_finetuned.pt
```

The code selects a checkpoint using validation macro-AUROC when available. After selecting the checkpoint, it tunes thresholds using validation predictions and reports untouched test results.

Development currently limits training to 500,000 rows and validation to 5,000 rows. For final reporting, remove or revise these limits and use the complete official test set.

### 4. Run single-image classification

```bash
python3 -u -m src.classification \
  --image path/to/xray.jpg \
  --model-path model_files \
  --checkpoint checkpoints/global_frozen.pt \
  --mode global \
  --aggregation attention
```

The checkpoint's mode and aggregation must match the training run.

## Reproducing the ResNet Experiment

Place the NIH dataset in `ClearScan/datasets/fullNIH/`, then run:

```bash
cd "ClearScan/ResNet"
python3 train.py
```

The script:

- Uses CUDA when available
- Falls back to CPU
- Trains for 25 epochs
- Saves the best validation-F1 checkpoint to `../models/best_resnet18_nih.pt`
- Produces a checkpoint that should match `../Final_Models/best_resnet18_nih.pt`

The intended training data layout is:

```text
ClearScan/datasets/fullNIH/
├── Data_Entry_2017.csv
├── images_001/
├── images_002/
└── images_012/
```

A CUDA-capable system is recommended because the data size and batch size may make CPU-only training impractical.

## ResNet Inference

The inference script assumes it is run from `ResNet/`:

```bash
cd "ClearScan/ResNet"
python3 tester.py
```

A file named `test_xray.jpg` must exist in `ResNet/`. The script loads:

```text
../Final_Models/best_resnet18_nih.pt
```

## Dataset Notes

### NIH ChestXray14

The NIH-derived experiments classify 14 findings and are intended for patient-level evaluation.

Known issues:

- NIH labels may contain noisy or uncertain findings
- The 14 labels are highly imbalanced
- “No Finding” is not an NIH finding in the MedSigLIP model
- Dataset terms govern redistribution and use
- External data is not included in this repository

### Chest X-Ray 17-Diseases Dataset

`datasets/chest-xray-17-diseases/` contains approximately 97 JPG and 97 DICOM files plus `xray_chest.csv`.

It is not wired into any implemented training pipeline. It has a different set of diagnoses and cannot be treated as an NIH-compatible dataset without additional preprocessing and validation.

## Reproducibility Details

### ResNet-18

- Patient-level split uses `Patient ID`
- Random seed: 42
- Batch size: 64
- Epochs: 25
- Learning rate: 0.001 SGD with momentum 0.9
- LR schedule: 10× reduction every seven epochs
- Threshold: 0.5
- Checkpoint selection: highest validation macro-F1
- The test split is created but is not evaluated in `train.py`

### MedSigLIP

- Patient-level split uses `patient_id` when available
- Training/validation seeds: 42/43
- Batch size: configurable, default 1
- Views: 448×448 RGB
- Tile mode: overlapping 3×3 crops
- Normalization: mean 0.5, standard deviation 0.5
- Threshold tuning: validation only
- MPS, CUDA, and CPU device selection is implemented
- Apple MPS use is experimental and memory-limited

## Limitations

- No final held-out test metrics are stored in the repository.
- The MedSigLIP data and pretrained encoder weights are absent.
- The 17-disease dataset is not integrated into the research pipeline.
- The ResNet test split is not currently evaluated or reported.
- Fixed ResNet class-name ordering may diverge from a saved checkpoint if the dataset label set changes.
- `tester.py` requires a relative image path and does not expose a CLI.
- MedSigLIP classification feedback uses fixed 0.70/0.40 thresholds rather than checkpoint-tuned thresholds.
- Feedback is deterministic template text, not medical reasoning or LLM-generated explanation.
- No calibration, confidence intervals, subgroup analysis, or external validation are provided.
- No demographic metadata or fairness evaluation is included.
- No clinical expert review or prospective study has been performed.
- No tests or continuous-integration configuration are present.
- Hardware and library versions are not pinned, so exact numerical reproduction is not guaranteed.

## Responsible Use

Do not deploy ClearScan in clinical or patient-facing environments. Before any clinical consideration, future work requires:

- Independent dataset validation
- Patient-level leakage checks
- Per-class sensitivity, specificity, AUROC, PR-AUC, F1, calibration, and confidence intervals
- Radiologist-reviewed false positives and false negatives
- Subgroup and fairness analysis
- External-site testing
- Dataset and model licensing review
- Prospective human factors and safety evaluation
- A reproducible software and dependency lock

## License

No project license is specified. Dataset and pretrained-model terms must be reviewed separately before redistribution or use.

## Quick Start Checklist

1. Choose either the ResNet or MedSigLIP workflow.
2. Install the matching requirements.
3. Download and place external data.
4. Download MedSigLIP weights if using MedSigLIP.
5. Run training from the documented working directory.
6. Save commands, environment versions, dataset hashes, checkpoints, and metrics.
7. Report development and final-test results separately.