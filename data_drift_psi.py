import logging
import numpy as np
import pandas as pd

# Setup a clean logging format to mimic an enterprise model validation pipeline
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [MRM_VALIDATION] - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10, epsilon: float = 1e-4) -> float:
    """
    Calculates the Population Stability Index between baseline and target populations.
    Handles empty buckets safely via epsilon floor assignment.
    """
    # Defensive validations for data sanity
    if len(expected) == 0 or len(actual) == 0:
        
        raise ValueError("Input populations cannot be empty arrays.")
        
    # Drop NaNs inline to mirror real-world credit datasets with missing fields
    expected_clean = expected[~np.isnan(expected)]
    actual_clean = actual[~np.isnan(actual)]
    
    if len(expected_clean) != len(expected) or len(actual_clean) != len(actual):
        logger.warning(f"Dropped missing values: {len(expected) - len(expected_clean)} from expected, {len(actual) - len(actual_clean)} from actual.")

    # Quantile binning determined strictly on the reference/baseline distribution
    percentiles = np.linspace(0, 100, num_buckets + 1)
    bucket_edges = np.percentile(expected_clean, percentiles)
    
    # Handle edge case where distributions have identical repeated quantiles (e.g., heavily zero-inflated vectors)
    if len(np.unique(bucket_edges)) < len(bucket_edges):
        logger.warning("Duplicate quantiles detected. Adding uniform jitter to bucket boundaries to prevent overlap.")
        bucket_edges += np.sort(np.random.uniform(0, 1e-7, len(bucket_edges)))

    # Adjust exterior boundaries slightly to trap boundary floats safely
    bucket_edges[0] -= 1e-5
    bucket_edges[-1] += 1e-5
    
    # Discretize distributions across the assigned reference buckets
    expected_counts, _ = np.histogram(expected_clean, bins=bucket_edges)
    actual_counts, _ = np.histogram(actual_clean, bins=bucket_edges)
    
    # Convert absolute counts to relative empirical weights
    expected_ratios = expected_counts / len(expected_clean)
    actual_ratios = actual_counts / len(actual_clean)
    
    # Floor assignment to handle zero-count buckets safely without ruining symmetric KL-divergence logic
    expected_ratios = np.where(expected_ratios == 0, epsilon, expected_ratios)
    actual_ratios = np.where(actual_ratios == 0, epsilon, actual_ratios)
    
    # Recalculate relative scale post-flooring adjustment to guarantee probability sum to 1.0
    expected_ratios /= np.sum(expected_ratios)
    actual_ratios /= np.sum(actual_ratios)
    
    # Execute symmetric divergence check
    psi_vector = (actual_ratios - expected_ratios) * np.log(actual_ratios / expected_ratios)
    psi_stat = float(np.sum(psi_vector))
    
    return psi_stat

if __name__ == "__main__":
    logger.info("Initializing baseline and tracking validation tests...")
    
    # Human touch: Use skewed, realistic data profiles (Log-Normal mimicking Debt-to-Income distributions)
    # Introducing systematic NaNs and zeroes to mimic production pipeline imperfections
    np.random.seed(101)
    
    base_dti = np.random.lognormal(mean=1.2, sigma=0.4, size=1500)
    base_dti[np.random.choice(1500, 15, replace=False)] = np.nan # Simulate real-world entry omissions
    
    # Test Case 1: Post-underwriting drift check (Slight parameter mutation)
    stable_prod_dti = np.random.lognormal(mean=1.22, sigma=0.41, size=1200)
    
    # Test Case 2: Severe macroeconomic degradation (Structural shift in credit risk profile)
    drifted_prod_dti = np.random.lognormal(mean=1.45, sigma=0.55, size=1200)
    
    try:
        psi_stable = calculate_psi(base_dti, stable_prod_dti)
        logger.info(f"Baseline vs Stable Production PSI: {psi_stable:.5f}")
        
        psi_drifted = calculate_psi(base_dti, drifted_prod_dti)
        logger.info(f"Baseline vs Drifted Production PSI: {psi_drifted:.5f}")
        
    except Exception as e:
        logger.error(f"Validation framework processing failed: {str(e)}")
