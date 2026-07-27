import logging
import numpy as np
import pandas as pd
import scipy.stats as stats

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [IRB_BACKTEST] - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_binomial_calibration_test(df: pd.DataFrame, default_col: str, pd_col: str, alpha: float = 0.05) -> pd.Series:
    """
    Executes an exact One-Tailed Binomial Test to validate credit model calibration.
    Handles individual obligor-level PD vectors to check for systemic underestimation of risk
    under Basel IRB monitoring guidelines.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty. Cannot execute calibration backtest.")
        
    # Drop rows missing critical credit validation inputs
    clean_df = df[[default_col, pd_col]].dropna()
    n_obligors = len(clean_df)

    
    if n_obligors < len(df):
        logger.warning(f"Dropped {len(df) - n_obligors} records due to missing default or PD flags.")

    # Calculate empirical realizations
    observed_defaults = int(clean_df[default_col].sum())
    empirical_default_rate = observed_defaults / n_obligors
    
    # Calculate portfolio-level expected defaults by summing individual obligor PDs
    expected_defaults = float(clean_df[pd_col].sum())
    portfolio_weighted_pd = expected_defaults / n_obligors
    
    # Use exact discrete binomial cumulative distribution function (CDF) 
    # H0: Model is well-calibrated (True Default Rate <= Calibrated PD)
    # H1: Model underestimates risk (True Default Rate > Calibrated PD)
    # P(X >= k) = 1 - P(X <= k - 1)
    if observed_defaults == 0:
        p_value = 1.0
    else:
        p_value = 1.0 - stats.binom.cdf(observed_defaults - 1, n_obligors, portfolio_weighted_pd)
        
    # Basel Traffic Light styling categorization
    if p_value < alpha:
        status = "REJECT (Red Zone: Significant Underestimation of Risk)"
    elif p_value < 0.15:
        status = "TRIGGER AMENDMENT (Amber Zone: High Default Realization)"
    else:
        status = "ACCEPT (Green Zone: Calibration Within Tolerances)"
        
    # Package into a structured Series for clean pipeline compilation
    
    results = pd.Series({
        "Obligor_Count_N": n_obligors,
        "Observed_Defaults_k": observed_defaults,
        "Empirical_Default_Rate": round(empirical_default_rate, 4),
        "Expected_Defaults_E": round(expected_defaults, 2),
        "Portfolio_Weighted_PD": round(portfolio_weighted_pd, 4),
        "Exact_Binomial_P_Value": round(p_value, 6),
        "Basel_Traffic_Status": status
    })
    
    return results

if __name__ == "__main__":
    logger.info("Generating credit rating cohort data to run validation audits...")
    np.random.seed(202)
    
    # Human Touch: Generate a realistic credit portfolio dataframe with varying ratings
    size = 1200
    mock_portfolio = pd.DataFrame({
        "obligor_id": np.arange(1000, 1000 + size),
        # Rating Band A: Low risk obligors (PD ranges from 0.5% to 1.5%)
        "calibrated_pd": np.random.uniform(0.005, 0.015, size)
    })
    
    # Scenario 1: Stable Credit Cycle (Realized defaults align closely with predictions)
    # Obligors default based on their actual predicted probabilities
    mock_portfolio["actual_defaults_stable"] = np.random.binomial(1, mock_portfolio["calibrated_pd"])
    
    # Scenario 2: Macroeconomic Downturn (Realized defaults jump significantly past expectations)
    # Systemic stress pushes actual default probabilities up by 3x across the board
    stressed_true_pd = np.clip(mock_portfolio["calibrated_pd"] * 3.0, 0, 1)
    mock_portfolio["actual_defaults_stressed"] = np.random.binomial(1, stressed_true_pd)
    
    # Run backtests
    print("\n=== AUDITING RATING COHORT: STABLE ECONOMIC CYCLE ===")
    stable_results = run_binomial_calibration_test(mock_portfolio, "actual_defaults_stable", "calibrated_pd")
    print(stable_results.to_string())
    
    print("\n=== AUDITING RATING COHORT: STRUCTURAL MACRO DOWNTURN ===")
    stressed_results = run_binomial_calibration_test(mock_portfolio, "actual_defaults_stressed", "calibrated_pd")
    print(stressed_results.to_string())