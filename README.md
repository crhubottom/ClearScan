# ClearScan

## Chest X-Ray Abnormality Classification and Patient-Centered Reporting

ClearScan is a research-oriented healthcare AI project that explores how chest X-ray abnormality classification can be paired with patient-centered explanations. The project focuses on supporting radiology workflows while translating model findings into clearer, plain-language information for non-expert audiences.

> **Research prototype disclaimer:** ClearScan is being developed for an academic course project and is not a medical device, diagnostic system, or substitute for a qualified radiologist or physician. Model outputs are experimental and must not be used to make medical decisions.

## Domain

- **Industry:** Healthcare
- **Sub-domain:** Radiology and medical imaging AI
- **Primary imaging task:** Chest X-ray abnormality classification
- **Human-centered focus:** Patient-centered communication of radiology findings

## Problem Statement

Radiology involves interpreting medical images to help diagnose and manage disease. In high-volume clinical environments, errors can occur during image acquisition, technical processing, interpretation, and communication. One important interpretation challenge is a perceptual miss: failing to notice an abnormality that is present in an image.

At the same time, radiology reports are commonly written for clinical professionals. Technical terminology can be difficult for patients to understand, which may contribute to confusion, anxiety, and difficulty understanding what the report means or what questions to ask their care team.

ClearScan investigates whether an AI-assisted workflow can address two connected challenges:

1. Supporting abnormality classification in chest X-ray images.
2. Producing clearer, patient-centered explanations of model findings without replacing professional interpretation.

## Customer Pain Points

### Radiologists

- Fatigue and high reading volume
- Potential perceptual misses and overlooked findings
- Need for reliable decision-support information
- Medico-legal risk associated with diagnostic decisions

### Hospitals and clinics

- Cost of diagnostic errors
- Delayed treatment caused by missed or uncertain findings
- Additional imaging and follow-up procedures
- Need for safe, auditable, and clinically responsible AI systems

### Patients

- Difficulty understanding radiology terminology
- Confusion about what an imaging finding means
- Anxiety caused by unclear or overly technical reports
- Limited ability to connect findings with questions for a clinician

## Project Goal

The goal of ClearScan is to design and evaluate a prototype pipeline that:

1. Processes chest X-ray images.
2. Classifies selected abnormalities using deep learning.
3. Compares alternative model architectures.
4. Checks model outputs for unsupported or inconsistent findings.
5. Converts selected findings into plain-language explanations.
6. Evaluates both predictive performance and communication quality.

The system is intended to support research into medical image classification and human-centered healthcare technology. It is not intended to autonomously diagnose patients.

## Project Scope

### In scope

- Chest X-ray images
- Selected thoracic abnormalities supported by the chosen dataset
- Convolutional neural network baselines, such as ResNet or EfficientNet
- A selected vision transformer or vision-language model for comparison
- Model evaluation using classification metrics
- Error analysis and examination of false positives and false negatives
- Patient-centered explanation prototypes
- Safety-oriented checks for unsupported findings
- Documentation of limitations, bias, and possible clinical risks

### Out of scope

- Autonomous diagnosis or treatment recommendations
- Direct clinical deployment
- Replacing radiologists or physicians
- Use with real patient care decisions
- Broad CT and MRI classification in the first project iteration
- Medical advice generated without professional review

## Proposed System Workflow

```mermaid
flowchart LR
    A[Chest X-ray] --> B[Preprocessing]
    B --> C[Abnormality classifier]
    C --> D[Prediction and confidence]
    D --> E[Safety and evidence check]
    E --> F[Patient-centered explanation]
```

The research workflow separates image classification from explanation generation. This allows the team to evaluate whether the explanation accurately reflects the model output instead of treating fluent language as evidence of clinical correctness.

## Research Questions

1. How does a CNN baseline compare with a selected transformer-based or vision-language model for chest X-ray abnormality classification?
2. Which evaluation metrics best describe model performance under class imbalance?
3. How often do model-generated findings lack sufficient support from the input image or classifier output?
4. Does adding patient-centered language improve clarity without changing the meaning of the predicted finding?
5. What trade-offs occur between predictive performance, interpretability, and communication quality?
6. How do dataset imbalance, label uncertainty, and demographic representation affect the reliability of the results?

## Research Gap and Proposed Approach

| Research gap | Proposed approach | Why it fits |
|---|---|---|
| Newer vision-language models may not consistently outperform established CNNs on medical images. | Compare a CNN baseline, such as EfficientNet or ResNet, with a selected transformer-based or vision-language model. | The comparison tests whether model novelty produces a meaningful improvement instead of assuming that a newer architecture is better. |
| Medical AI systems can produce unsupported or hallucinated findings. | Add an evidence and counter-evidence verification step that checks generated findings against classifier outputs and image-grounded evidence. | This directly addresses reliability and safety rather than evaluating language fluency alone. |
| Patients may not understand technical radiology reports. | Generate a plain-language explanation from the validated finding and evaluate its clarity and semantic consistency. | This connects model development with the patient-centered communication problem. |
| The value of additional text or patient context may be unclear. | Compare an image-only condition with an image-plus-text condition when appropriate and ethically justified. | This tests whether additional context improves usefulness or introduces bias and unsupported assumptions. |
| Dataset labels, preprocessing, and optimization choices vary across studies. | Document preprocessing, harmonize the experimental pipeline, and compare models using the same evaluation protocol. | Consistent procedures make model comparisons more reproducible and interpretable. |

## Candidate Data Sources

The team will confirm the final dataset after reviewing licensing, label quality, class distribution, and computational feasibility. Candidate sources may include:

- NIH ChestX-ray14
- CheXpert

Before training, the team will document:

- Image and label availability
- Abnormality categories
- Missing and uncertain labels
- Class imbalance
- Patient-level train, validation, and test separation
- Potential data leakage
- Dataset licensing and responsible-use requirements

## Model Development Plan

### Baseline model

The initial model will use transfer learning with a CNN architecture such as:

- ResNet
- EfficientNet

The baseline establishes a reproducible reference point for later comparisons.

### Comparison model

The team will evaluate a selected transformer-based or vision-language model if its computational requirements, available weights, and licensing are appropriate for the project.

### Explanation layer

The explanation layer will not be treated as an independent diagnostic authority. It will receive validated model findings and produce a constrained explanation that:

- Uses plain language
- Preserves uncertainty
- Avoids definitive diagnosis claims
- Does not invent findings absent from the model output or evidence
- Encourages discussion with a qualified healthcare professional

## Evaluation Plan

### Classification metrics

Because medical datasets can be imbalanced, accuracy will not be used as the only measure.

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions; most informative when class distributions and error costs are reasonably balanced |
| Precision | Measures how many predicted positives are correct; useful when false positives are costly |
| Recall / sensitivity | Measures how many actual positives are detected; important when missed abnormalities are costly |
| Specificity | Measures how many actual negatives are correctly identified |
| F1 score | Balances precision and recall |
| AUROC or AUPRC | Evaluates ranking performance across thresholds; AUPRC can be especially informative for rare positive classes |
| Confusion matrix | Shows the types and counts of classification errors |

Evaluation should be reported per abnormality when possible, along with macro- or weighted-average results and confidence intervals or repeated-run variation when feasible.

### Explanation and safety evaluation

The patient-centered report prototype will be evaluated for:

- Clarity for a non-expert reader
- Consistency with the classifier output
- Preservation of uncertainty
- Unsupported claims or hallucinations
- Omission of important qualifiers
- Appropriate referral to professional interpretation
- Readability and accessibility

Model performance and explanation quality will be reported separately. A readable explanation is not necessarily a correct explanation.

## Milestones and Deliverables

| Phase | Timeline | Milestones | Deliverables |
|---|---|---|---|
| 1. Scope and proposal | September–October | Select the chest X-ray task, define users and pain points, identify candidate datasets and models, assign roles | Two-page proposal, team workflow, communication plan |
| 2. Literature review and research gap | October–mid-October | Review chest X-ray classification and patient-centered radiology research; synthesize findings; define research questions | Literature summaries, research-gap statement, finalized research questions |
| 3. Data and feasibility | Mid-October–late October | Acquire and inspect the dataset; perform exploratory analysis; examine labels, imbalance, leakage, and preprocessing feasibility; establish a baseline | Dataset documentation, exploratory analysis, feasibility report, initial baseline |
| 4. Model development and evaluation | Late October–late November | Train or adapt models; run controlled experiments; compare architectures; analyze errors; prototype the explanation layer | Trained model checkpoints, evaluation results, experiment log, explanation prototype |
| 5. Integration and final research output | Late November–December | Integrate the classifier and reporting pipeline; analyze limitations; synthesize findings; prepare the final presentation and paper | End-to-end prototype, final report, presentation, reproducibility materials, possible publication-ready extension |

## Reproducibility and Responsible AI Practices

The project will maintain:

- Version-controlled code and documentation
- Fixed or recorded random seeds where practical
- Clearly separated training, validation, and test data
- Experiment logs and configuration files
- Dataset and model provenance
- Reported preprocessing decisions
- Error analysis by class and relevant subgroup when metadata is available and appropriate
- Explicit documentation of limitations and failure cases

The team will avoid presenting experimental outputs as medical advice. Any patient-facing example will be labeled as a research prototype and will direct users to qualified healthcare professionals for interpretation.

## Suggested Repository Structure

```text
ClearScan/
├── README.md
├── data/
│   ├── raw/              # Not committed; follow dataset terms
│   └── processed/        # Not committed unless permitted
├── notebooks/
│   ├── exploratory_analysis.ipynb
│   └── baseline_experiments.ipynb
├── src/
│   ├── data/             # Loading and preprocessing
│   ├── models/           # CNN and comparison models
│   ├── evaluation/       # Metrics and error analysis
│   └── explanations/     # Patient-centered reporting prototype
├── configs/              # Experiment settings
├── reports/              # Figures, tables, and written reports
├── requirements.txt
└── .gitignore
```

## Team Workflow

The project should use small, reviewable contributions:

1. Create an issue for each task.
2. Use a separate branch for implementation.
3. Record dataset, preprocessing, model, and evaluation decisions.
4. Open a pull request with results and limitations.
5. Review code and experimental claims before merging.
6. Keep the README and experiment log synchronized with project changes.

## Expected Contributions

By the end of the project, the team expects to deliver:

- A documented chest X-ray classification pipeline
- At least one reproducible baseline model
- A comparison of selected model approaches
- Class-aware evaluation and error analysis
- A constrained patient-centered explanation prototype
- A discussion of hallucination, bias, uncertainty, and safety risks
- A final research report connecting technical results with human-centered healthcare needs

## Status

**Current stage:** Project scoping and literature review

The final dataset, abnormality labels, comparison model, and explanation-evaluation protocol will be confirmed during the data-feasibility phase.

## License and Data Use

The project code license and dataset-specific terms will be documented after the team confirms the selected data sources and model components. Dataset files should not be committed to the repository unless their terms explicitly permit redistribution.
