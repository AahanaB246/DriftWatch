import numpy as np

from statsmodels.stats.proportion import (
    proportions_ztest,
    proportion_confint
)


def detect_label_drift(
    reference_labels,
    current_labels,
    significance_level=0.05
):
    """
    Detect label drift by comparing fraud rates
    between reference and current datasets.

    Uses:
    - Two-proportion Z-test
    - Wilson confidence intervals
    """

    reference_labels = np.asarray(reference_labels)
    current_labels = np.asarray(current_labels)

    # Remove missing observations
    reference_labels = reference_labels[
        ~np.isnan(reference_labels.astype(float))
    ]

    current_labels = current_labels[
        ~np.isnan(current_labels.astype(float))
    ]

    if len(reference_labels) == 0 or len(current_labels) == 0:
        raise ValueError("Both datasets must contain valid labels.")

    if not 0 < significance_level < 1:
        raise ValueError(
            "Significance level must be between 0 and 1."
        )

    if not np.isin(reference_labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if not np.isin(current_labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    # Count fraud transactions
    reference_fraud = int(np.sum(reference_labels))
    current_fraud = int(np.sum(current_labels))

    # Total transactions
    reference_total = len(reference_labels)
    current_total = len(current_labels)

    # Calculate fraud rates
    reference_rate = reference_fraud / reference_total
    current_rate = current_fraud / current_total

    # Two-proportion Z-test
    z_statistic, p_value = proportions_ztest(
        count=[reference_fraud, current_fraud],
        nobs=[reference_total, current_total]
    )

    # Wilson confidence intervals
    reference_ci = proportion_confint(
        reference_fraud,
        reference_total,
        alpha=significance_level,
        method="wilson"
    )

    current_ci = proportion_confint(
        current_fraud,
        current_total,
        alpha=significance_level,
        method="wilson"
    )

    drift_detected = p_value < significance_level

    return {
        "reference_total": int(reference_total),
        "current_total": int(current_total),

        "reference_fraud": reference_fraud,
        "current_fraud": current_fraud,

        "reference_fraud_rate": float(reference_rate),
        "current_fraud_rate": float(current_rate),

        "fraud_rate_difference": float(
            current_rate - reference_rate
        ),

        "z_statistic": float(z_statistic),
        "p_value": float(p_value),

        "reference_confidence_interval": [
            float(reference_ci[0]),
            float(reference_ci[1])
        ],

        "current_confidence_interval": [
            float(current_ci[0]),
            float(current_ci[1])
        ],

        "drift_detected": bool(drift_detected)
    }
