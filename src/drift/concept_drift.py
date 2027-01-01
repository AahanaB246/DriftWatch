import numpy as np
import pandas as pd

from statsmodels.stats.proportion import proportions_ztest


def detect_conditional_fraud_drift(
    reference_df,
    current_df,
    feature_name,
    target_column="isFraud",
    significance_level=0.05
):
    """
    Compare conditional fraud rates across categories.

    Uses two-proportion Z-tests for each category.
    Applies Benjamini-Hochberg correction to
    account for multiple comparisons.
    """

    from statsmodels.stats.multitest import multipletests

    required_columns = [feature_name, target_column]

    for column in required_columns:
        if column not in reference_df.columns:
            raise ValueError(
                f"{column} missing from reference dataset."
            )

        if column not in current_df.columns:
            raise ValueError(
                f"{column} missing from current dataset."
            )

    if not 0 < significance_level < 1:
        raise ValueError(
            "Significance level must be between 0 and 1."
        )

    reference = reference_df[required_columns].copy()
    current = current_df[required_columns].copy()

    reference = reference.dropna(subset=required_columns)
    current = current.dropna(subset=required_columns)

    categories = sorted(
        set(reference[feature_name].unique()) |
        set(current[feature_name].unique()),
        key=str
    )

    results = []

    for category in categories:

        reference_group = reference[
            reference[feature_name] == category
        ]

        current_group = current[
            current[feature_name] == category
        ]

        reference_total = len(reference_group)
        current_total = len(current_group)

        # Skip categories missing from either period
        if reference_total == 0 or current_total == 0:
            continue

        reference_fraud = int(
            reference_group[target_column].sum()
        )

        current_fraud = int(
            current_group[target_column].sum()
        )

        reference_rate = reference_fraud / reference_total
        current_rate = current_fraud / current_total

        z_statistic, p_value = proportions_ztest(
            count=[
                reference_fraud,
                current_fraud
            ],
            nobs=[
                reference_total,
                current_total
            ]
        )

        results.append({
            "category": category,
            "reference_total": reference_total,
            "current_total": current_total,
            "reference_fraud_rate": reference_rate,
            "current_fraud_rate": current_rate,
            "fraud_rate_difference": (
                current_rate - reference_rate
            ),
            "z_statistic": float(z_statistic),
            "p_value": float(p_value)
        })

    if not results:
        return []

    # Multiple testing correction
    p_values = [
        result["p_value"]
        for result in results
    ]

    rejected, adjusted_p_values, _, _ = multipletests(
        p_values,
        alpha=significance_level,
        method="fdr_bh"
    )

    for result, adjusted_p, is_rejected in zip(
        results,
        adjusted_p_values,
        rejected
    ):
        result["adjusted_p_value"] = float(adjusted_p)
        result["drift_detected"] = bool(is_rejected)

    return results
