"""Convert multi-label model probabilities into layered text feedback.

This is deterministic template-based feedback. It does not claim that the
model generated a medical explanation or a diagnosis.
"""

from __future__ import annotations

from typing import Sequence


DEFAULT_LABEL_NAMES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration",
    "Mass", "Nodule", "Pneumonia", "Pneumothorax", "Consolidation",
    "Edema", "Emphysema", "Fibrosis", "Pleural thickening", "Hernia",
]


def layered_feedback(
    probabilities: Sequence[float],
    label_names: Sequence[str] = DEFAULT_LABEL_NAMES,
    high_threshold: float = 0.70,
    possible_threshold: float = 0.40,
) -> str:
    """Return high-level, possible-finding, and caution layers."""

    if len(probabilities) != len(label_names):
        raise ValueError("There must be one probability for each label name.")

    findings = sorted(
        zip(label_names, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    high = [(name, float(score)) for name, score in findings if score >= high_threshold]
    possible = [
        (name, float(score))
        for name, score in findings
        if possible_threshold <= score < high_threshold
    ]

    lines = ["MODEL CLASSIFICATION FEEDBACK", ""]

    if high:
        lines.append("Higher-scoring findings:")
        for name, score in high:
            lines.append(f"- {name}: {score:.1%}")
    else:
        lines.append("No finding exceeded the high-score threshold.")

    if possible:
        lines.append("")
        lines.append("Possible findings requiring review:")
        for name, score in possible:
            lines.append(f"- {name}: {score:.1%}")

    top_name, top_score = findings[0]
    lines.extend([
        "",
        f"Highest model score: {top_name} ({top_score:.1%})",
        "",
        "Interpretation note:",
        "These are model probabilities from the evaluated classification task.",
        "They are not a medical diagnosis and do not replace expert review.",
    ])

    return "\n".join(lines)
