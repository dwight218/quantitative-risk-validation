import numpy as np
import scipy.stats as stats

def evaluate_binomial_traffic_light(actual_defaults: np.ndarray, predicted_pd: float, confidence_level: float = 0.95) -> dict:
    """
    Executes a One-Tailed Binomial Test for Credit Risk Model Validation.
    Evaluates whether empirical default events significantly exceed the 
    calibrated Probability of Default (PD) parameter at a specific alpha level.
    
    H0: True Default Rate <= Predicted PD
    H1: True Default Rate > Predicted PD (Underestimation of Portfolio Risk)
    """
    sample_size = len(actual_defaults)
    total_observed_defaults = int(np.sum(actual_defaults))
    mathematical_expectation = sample_size * predicted_pd
    
    # Calculate exact p-value using the discrete binomial cumulative distribution function (CDF)
    p_value = 1.0 - stats.binom.cdf(total_observed_defaults - 1, sample_size, predicted_pd)
    
    alpha_threshold = 1.0 - confidence_level
    validation_status = "PASS: Model Well-Calibrated" if p_value > alpha_threshold else "FAIL: Structural Underestimation of Risk"
    
    return {
        "Cohort N": sample_size,
        "Observed Defaults (k)": total_observed_defaults,
        "Expected Defaults (E)": round(mathematical_expectation, 2),
        "Asymptotic P-Value": round(p_value, 5),
        "MRM Audit Conclusion": validation_status
    }

if __name__ == "__main__":
    # Scenario: Credit rating bucket with a calibrated regulatory baseline PD of 2.5%
    regulatory_pd_benchmark = 0.025
    
    # Generation A: Portfolio behaving within expected baseline limits
    compliant_cohort = np.random.binomial(1, 0.022, 1000)
    
    # Generation B: Credit deterioration phase (Out of Calibration / High Risk)
    stressed_cohort = np.random.binomial(1, 0.042, 1000)
    
    print("[Validation Engine] Auditing Compliant Cohort:")
    print(evaluate_binomial_traffic_light(compliant_cohort, regulatory_pd_benchmark))
    
    print("\n[Validation Engine] Auditing Stressed/Deteriorated Cohort:")
    print(evaluate_binomial_traffic_light(stressed_cohort, regulatory_pd_benchmark))
