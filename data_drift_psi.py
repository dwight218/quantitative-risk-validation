import numpy as np
import pandas as pd

def calculate_psi(expected: np.ndarray, actual: np.ndarray, num_buckets: int = 10) -> float:
    r"""
    Calculates the Population Stability Index (PSI) between a baseline dataset (expected)
    and a production dataset (actual). Used to quantify shifts in multinomial distributions
    and monitor model risk degradation.
    
    Formula: PSI = \sum ( (Actual% - Expected%) * ln(Actual% / Expected%) )
    """
    # Establish quantile boundaries strictly from the baseline (training) population
    percentiles = np.linspace(0, 100, num_buckets + 1)
    buckets = np.percentile(expected, percentiles)
    
    # Isolate boundary edge cases to prevent float indexing truncation
    buckets[0] -= 1e-5
    buckets[-1] += 1e-5
    
    # Generate empirical frequency distributions across historical cut-offs
    expected_counts, _ = np.histogram(expected, bins=buckets)
    actual_counts, _ = np.histogram(actual, bins=buckets)
    
    # Normalize frequencies to isolate relative distribution shifts from sample size variations
    expected_pcts = expected_counts / len(expected)
    actual_pcts = actual_counts / len(actual)
    
    # Strategic Data Handling: Clip boundaries to handle zero-count bins mathematically 
    # without breaking the natural logarithm bounds
    expected_pcts = np.clip(expected_pcts, a_min=0.0001, a_max=None)
    actual_pcts = np.clip(actual_pcts, a_min=0.0001, a_max=None)
    
    # Compute relative Kullback-Leibler symmetric divergence vector (The PSI Math)
    psi_values = (actual_pcts - expected_pcts) * np.log(actual_pcts / expected_pcts)
    total_psi = np.sum(psi_values)
    
    return float(total_psi)

if __name__ == "__main__":
    np.random.seed(42)
    # Simulate historical baseline feature distribution (e.g., Debt-to-Income ratios at underwriting)
    training_population = np.random.normal(loc=0.0, scale=1.0, size=1000)
    
    # Scenario A: Homoscedastic environment (Stable population drift check)
    stable_production = np.random.normal(loc=0.02, scale=1.02, size=1000)
    
    # Scenario B: Structural break / Macroeconomic shift (Significant data drift check)
    drifting_production = np.random.normal(loc=0.35, scale=1.15, size=1000)
    
    psi_stable = calculate_psi(training_population, stable_production)
    psi_drift = calculate_psi(training_population, drifting_production)
    
    print(f"[MRM Audit] Stable Population PSI: {psi_stable:.4f} (Threshold < 0.10: Data Stable)")
    print(f"[MRM Audit] Drifting Population PSI: {psi_drift:.4f} (Threshold > 0.25: Recalibration Mandatory)")
