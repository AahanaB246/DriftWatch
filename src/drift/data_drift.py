import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, wasserstein_distance
from scipy.stats import chi2_contingency
from statsmodels.stats.multitest import multipletests


def detect_numerical_drift(
    reference_data,
    current_data,
    feature_name,
    significance_level=0.05
):
    """
    Detect numerical data drift using the
    Kolmogorov-Smirnov test and Wasserstein distance.

    Parameters
    ----------
    reference_data : array-like
        Feature values from the reference period.

    current_data : array-like
        Feature values from the current period.

    feature_name : str
        Name of the feature being monitored.

    significance_level : float
        Statistical significance threshold.

    Returns
    -------
    dict
        Statistical drift detection results.
    """

    # Convert inputs into NumPy arrays
    reference_data = np.asarray(reference_data, dtype=float)
    current_data = np.asarray(current_data, dtype=float)

    # Remove missing and infinite values
    reference_data = reference_data[
        np.isfinite(reference_data)
    ]

    current_data = current_data[
        np.isfinite(current_data)
    ]

    # Validate input data
    if len(reference_data) == 0 or len(current_data) == 0:
        raise ValueError(
            "Reference and current data must contain "
            "at least one valid numerical observation."
        )

    if not 0 < significance_level < 1:
        raise ValueError(
            "Significance level must be between 0 and 1."
        )

    # Perform Kolmogorov-Smirnov test
    ks_statistic, p_value = ks_2samp(
        reference_data,
        current_data
    )

    # Calculate Wasserstein distance
    wasserstein = wasserstein_distance(
        reference_data,
        current_data
    )

    # Determine statistical drift
    drift_detected = p_value < significance_level

    # Prepare results
    results = {
        "feature": feature_name,
        "reference_count": len(reference_data),
        "current_count": len(current_data),
        "ks_statistic": float(ks_statistic),
        "p_value": float(p_value),
        "wasserstein_distance": float(wasserstein),
        "drift_detected": bool(drift_detected)
    }

    return results


def calculate_psi(
    reference_data,
    current_data,
    feature_name,
    bins=10,
    epsilon=1e-6
):
    """
    Calculate Population Stability Index (PSI)
    for a numerical feature.

    Buckets are created using reference-period
    quantiles and applied to both populations.

    Parameters
    ----------
    reference_data : array-like
        Feature values from the reference period.

    current_data : array-like
        Feature values from the current period.

    feature_name : str
        Name of the feature.

    bins : int
        Number of quantile buckets.

    epsilon : float
        Small smoothing value to prevent zero proportions.

    Returns
    -------
    dict
        PSI score and bucket distribution information.
    """

    # Convert inputs to numerical NumPy arrays
    reference_data = np.asarray(
        reference_data, dtype=float
    )

    current_data = np.asarray(
        current_data, dtype=float
    )

    # Remove missing and infinite values
    reference_data = reference_data[
        np.isfinite(reference_data)
    ]

    current_data = current_data[
        np.isfinite(current_data)
    ]

    # Validate inputs
    if len(reference_data) == 0 or len(current_data) == 0:
        raise ValueError(
            "Both datasets must contain valid observations."
        )

    if bins < 2:
        raise ValueError("Number of bins must be at least 2.")

    if epsilon <= 0:
        raise ValueError("Epsilon must be greater than zero.")

    # Generate quantile-based bucket boundaries
    quantiles = np.linspace(0, 1, bins + 1)

    bin_edges = np.unique(
        np.quantile(reference_data, quantiles)
    )

    # Add infinite boundaries so current observations
    # outside the reference range are also included
    bin_edges = np.concatenate((
        [-np.inf],
        bin_edges[1:-1],
        [np.inf]
    ))

    # Calculate observations in each bucket
    reference_counts, _ = np.histogram(
        reference_data,
        bins=bin_edges
    )

    current_counts, _ = np.histogram(
        current_data,
        bins=bin_edges
    )

    # Apply smoothing to avoid zero proportions
    reference_proportions = (
        reference_counts + epsilon
    ) / (
        reference_counts.sum() + epsilon * len(reference_counts)
    )

    current_proportions = (
        current_counts + epsilon
    ) / (
        current_counts.sum() + epsilon * len(current_counts)
    )

    # Calculate PSI
    psi_values = (
        current_proportions - reference_proportions
    ) * np.log(
        current_proportions / reference_proportions
    )

    psi_score = np.sum(psi_values)

    # Interpret PSI
    if psi_score < 0.10:
        interpretation = "Stable"
    elif psi_score < 0.25:
        interpretation = "Moderate Drift"
    else:
        interpretation = "Significant Drift"

    return {
        "feature": feature_name,
        "psi_score": float(psi_score),
        "interpretation": interpretation,
        "number_of_bins": len(reference_counts),
        "reference_proportions": reference_proportions.tolist(),
        "current_proportions": current_proportions.tolist()
    }


def detect_categorical_drift(
    reference_data,
    current_data,
    feature_name,
    significance_level=0.05
):
    """
    Detect categorical drift using the Chi-Square test
    and calculate Cramér's V to measure effect size.
    """

    reference_data = np.asarray(reference_data, dtype=object)
    current_data = np.asarray(current_data, dtype=object)

    reference_data = np.where(
        pd.isna(reference_data), "Missing", reference_data
    )

    current_data = np.where(
        pd.isna(current_data), "Missing", current_data
    )

    if not 0 < significance_level < 1:
        raise ValueError("Significance level must be between 0 and 1.")

    categories = np.union1d(
        np.unique(reference_data),
        np.unique(current_data)
    )

    if len(categories) < 2:
        raise ValueError(
            "At least two categories are required."
        )

    reference_counts = np.array([
        np.sum(reference_data == category)
        for category in categories
    ])

    current_counts = np.array([
        np.sum(current_data == category)
        for category in categories
    ])

    contingency_table = np.vstack([
        reference_counts,
        current_counts
    ])

    chi2_statistic, p_value, _, _ = chi2_contingency(
        contingency_table
    )

    total = contingency_table.sum()

    cramers_v = np.sqrt(
        chi2_statistic / (
            total * min(contingency_table.shape[0] - 1,
                        contingency_table.shape[1] - 1)
        )
    )

    return {
        "feature": feature_name,
        "chi2_statistic": float(chi2_statistic),
        "p_value": float(p_value),
        "cramers_v": float(cramers_v),
        "drift_detected": bool(p_value < significance_level),
        "categories": categories.tolist(),
        "reference_counts": reference_counts.tolist(),
        "current_counts": current_counts.tolist()
    }


def calculate_categorical_psi(
    reference_data,
    current_data,
    feature_name,
    epsilon=1e-6
):
    """
    Calculate PSI for a categorical feature.
    """

    reference_data = np.asarray(reference_data, dtype=object)
    current_data = np.asarray(current_data, dtype=object)

    reference_data = np.where(
        pd.isna(reference_data), "Missing", reference_data
    )

    current_data = np.where(
        pd.isna(current_data), "Missing", current_data
    )

    if len(reference_data) == 0 or len(current_data) == 0:
        raise ValueError("Both datasets must contain observations.")

    if epsilon <= 0:
        raise ValueError("Epsilon must be greater than zero.")

    categories = np.union1d(
        np.unique(reference_data),
        np.unique(current_data)
    )

    reference_counts = np.array([
        np.sum(reference_data == category)
        for category in categories
    ])

    current_counts = np.array([
        np.sum(current_data == category)
        for category in categories
    ])

    reference_proportions = (
        reference_counts + epsilon
    ) / (
        len(reference_data) + epsilon * len(categories)
    )

    current_proportions = (
        current_counts + epsilon
    ) / (
        len(current_data) + epsilon * len(categories)
    )

    psi_values = (
        current_proportions - reference_proportions
    ) * np.log(
        current_proportions / reference_proportions
    )

    psi_score = np.sum(psi_values)

    if psi_score < 0.10:
        interpretation = "Stable"
    elif psi_score < 0.25:
        interpretation = "Moderate Drift"
    else:
        interpretation = "High Drift"

    return {
        "feature": feature_name,
        "psi_score": float(psi_score),
        "interpretation": interpretation,
        "categories": categories.tolist(),
        "reference_proportions": reference_proportions.tolist(),
        "current_proportions": current_proportions.tolist()
    }


def apply_multiple_testing_correction(
    drift_results,
    significance_level=0.05
):
    """
    Apply Benjamini-Hochberg correction to
    multiple drift detection p-values.
    """

    if not drift_results:
        raise ValueError("Drift results cannot be empty.")

    if not 0 < significance_level < 1:
        raise ValueError(
            "Significance level must be between 0 and 1."
        )

    p_values = [
        result["p_value"]
        for result in drift_results
    ]

    if not np.all(np.isfinite(p_values)):
        raise ValueError("P-values must be finite.")

    if not np.all(
        (np.array(p_values) >= 0) &
        (np.array(p_values) <= 1)
    ):
        raise ValueError("P-values must be between 0 and 1.")

    rejected, adjusted_p_values, _, _ = multipletests(
        p_values,
        alpha=significance_level,
        method="fdr_bh"
    )

    corrected_results = []

    for result, adjusted_p, is_rejected in zip(
        drift_results,
        adjusted_p_values,
        rejected
    ):
        updated_result = result.copy()

        updated_result["adjusted_p_value"] = float(
            adjusted_p
        )

        updated_result["drift_detected_after_correction"] = bool(
            is_rejected
        )

        corrected_results.append(updated_result)

    return corrected_results
