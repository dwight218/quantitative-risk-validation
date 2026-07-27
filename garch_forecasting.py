import logging
import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [QUANT_VOL_MODEL] - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_garch_pipeline(symbol: str = "^GSPC", start_date: str = "2020-01-01", end_date: str = "2026-01-01"):
    """
    Fits a constant-mean GARCH(1,1) model using Student's t-distribution to capture fat tails.
    Runs explicit diagnostic checks on standardized residuals to validate model fit.
    """
    logger.info(f"Downloading historical pricing data for series: {symbol}")
    raw_df = yf.download(symbol, start=start_date, end=end_date, progress=False)
    
    if raw_df.empty:
        raise ValueError(f"No price data retrieved for ticker symbol: {symbol}")
        
    # Unpack MultiIndex columns if yfinance formats them that way
    if isinstance(raw_df.columns, pd.MultiIndex):
        prices = raw_df['Close'][symbol].dropna()
    else:
        prices = raw_df['Close'].dropna()
        
    # Standard log returns conversion scaled by 100 for optimizer stability
    returns = 100 * np.log(prices / prices.shift(1)).dropna()
    
    # Model specification: Constant Mean + GARCH(1,1) + Student's t errors
    garch_spec = arch_model(returns, mean='Constant', vol='Garch', p=1, q=1, dist='studentst')
    
    try:
        # Increase max iterations to prevent typical convergence failures on choppy data
        fit_results = garch_spec.fit(disp='off', options={'maxiter': 250})
    except Exception as ex:
        logger.error(f"GARCH optimization routine failed to converge: {str(ex)}")
        return None
        
    print(fit_results.summary())
    
    # --- MODEL CRITIQUE & VALIDATION DIAGNOSTICS ---
    # Retrieve standardized residuals: e_t = r_t / sigma_t
    std_resid = fit_results.resid / fit_results.conditional_volatility
    std_resid = std_resid.dropna()
    
    # Check for remaining auto-correlation in squared standardized residuals (Ljung-Box)
    # If the model is valid, the p-values for squared residuals should be > 0.05 (no remaining ARCH effects)
    lb_test = acorr_ljungbox(std_resid**2, lags=[10], return_df=True)
    p_val = lb_test['lb_pvalue'].values[0]
    
    logger.info(f"Diagnostic Check: Ljung-Box Q-test (lag 10) p-value on squared residuals: {p_val:.5f}")
    if p_val < 0.05:
        logger.warning("Validation Warning: Significant conditional heteroskedasticity remains in residuals. Consider an asymmetric model like EGARCH.")
    else:
        logger.info("Validation Pass: No significant conditional heteroskedasticity detected in residuals.")
        
    # Generate variance projections
    forecast_horizon = fit_results.forecast(horizon=5)
    last_row_variance = forecast_horizon.variance.iloc[-1]
    
    # Scale up variance to annualized volatility metric assuming 252 trading days
    annual_vol_series = np.sqrt(last_row_variance * 252)
    
    print("\n--- 5-Day Forward Horizon Annualized Volatility Projections (%) ---")
    print(annual_vol_series.to_string())
    
    return fit_results

if __name__ == "__main__":
    # Test on S&P 500 tracking frame
    model_fit = run_garch_pipeline("^GSPC")