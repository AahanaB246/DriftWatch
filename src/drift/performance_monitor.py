import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)


def evaluate_model_performance(
    actual_labels,
    predicted_probabilities,
    threshold=0.8
):
    """
    Evaluate fraud detection model performance.

    Returns classification metrics and confusion matrix.
    """

    actual_labels = np.asarray(actual_labels)
    predicted_probabilities = np.asarray(
        predicted_probabilities,
        dtype=float
    )

    if len(actual_labels) == 0:
        raise ValueError("Actual labels cannot be empty.")

    if len(actual_labels) != len(predicted_probabilities):
        raise ValueError(
            "Labels and probabilities must have equal lengths."
        )

    if not np.isin(actual_labels, [0, 1]).all():
        raise ValueError("Actual labels must contain only 0 and 1.")

    if not np.isfinite(predicted_probabilities).all():
        raise ValueError("Probabilities must be finite.")

    if not np.all(
        (predicted_probabilities >= 0) &
        (predicted_probabilities <= 1)
    ):
        raise ValueError("Probabilities must be between 0 and 1.")

    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    predicted_labels = (
        predicted_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        actual_labels,
        predicted_labels
    )

    precision = precision_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    recall = recall_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    f1 = f1_score(
        actual_labels,
        predicted_labels,
        zero_division=0
    )

    # PR-AUC requires both classes to be present.
    if len(np.unique(actual_labels)) == 2:
        pr_auc = average_precision_score(
            actual_labels,
            predicted_probabilities
        )
    else:
        pr_auc = None

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1]
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "pr_auc": (
            float(pr_auc) if pr_auc is not None else None
        ),
        "confusion_matrix": matrix.tolist(),
        "threshold": float(threshold)
    }
