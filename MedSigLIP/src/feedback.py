"""Convert multi-label model probabilities into layered text feedback.

This is deterministic template-based feedback. It does not claim that the
model generated a medical explanation or a diagnosis. There are fix ranges for feedback of 
possible diagnosis but does not replace a doctor. Later I can write it to where each label has it's own
treshold but for now : high_threshold: float = 0.70, possible_threshold: float = 0.40 determines findings. 
"""

from __future__ import annotations
from typing import Sequence
from .dataset import NIH_LABEL_NAMES


def layered_feedback(
    probabilities: Sequence[float],
    label_names: Sequence[str] = NIH_LABEL_NAMES,
    high_probabilty_of_adnormality: float = 0.70,
    possible_probabilty_of_adnormality: float = 0.40,
) -> str:
    """Return high-level, possible-finding, and caution layers."""

    if len(probabilities) != len(label_names):
        raise ValueError("There must be one probability for each label name.")

    findings = sorted(
        zip(label_names, probabilities),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    high = [(name, float(score)) for name, score in findings if score >= high_probabilty_of_adnormality]
    possible = [
        (name, float(score))
        for name, score in findings
        if possible_probabilty_of_adnormality <= score < high_probabilty_of_adnormality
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

