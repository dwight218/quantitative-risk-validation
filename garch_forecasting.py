import yfinance as yf
import numpy as np
import pandas as pd
from arch import arch_model

def execute_volatility_forecast(ticker: str = "^GSPC"):
    """
    Extracts live market indices, computes continuously compounded log returns, 
    and fits a conditional heteroskedasticity GARCH(1,1) model to track volatility clustering.
    Uses a Student's t-distribution to map empirical fat-tailed asset behavior.
    """
    # Fetch historical daily data. Modern yfinance applies auto-adjusting directly to 'Close'.
    raw_data = yf.download(ticker, start="2020-01-01", end="2026-01-01", progress=False)
    
    # Dynamic Column Resolution: Handle MultiIndex structures or map straight to 'Close'
    if isinstance(raw_data.columns, pd.MultiIndex):
        close_series = raw_data['Close'][ticker]
    else:
        close_series = raw_data['Close']
        
    # Clear any potential missing values from the data vendor feed
    close_series = close_series.dropna()
    
    # Compute percentage log returns to stabilize variance stationarity 
    log_returns = 100 * np.log(close_series / close_series.shift(1)).dropna()
    
    # Structural Specification: Constant Mean Engine with GARCH(1,1) Variance Dynamics
    # Distribution constraint: Student's t-distribution to capture tail-risk kurtosis
    model = arch_model(log_returns, vol='Garch', p=1, q=1, dist='StudentsT')
    model_results = model.fit(disp='off')
    
    print(model_results.summary())
    
    # Project 5-Day Out-of-Sample Conditional Variance Horizons
    variance_forecasts = model_results.forecast(horizon=5)
    annualized_vol_forecast = np.sqrt(variance_forecasts.variance.iloc[-1] * 252)
    
    print("\n--- [Market Risk Validation] 5-Day Projected Annualized Volatility (%) ---")
    print(annualized_vol_forecast)

if __name__ == "__main__":
    # Executing model tracking on the S&P 500 Index framework
    execute_volatility_forecast("^GSPC")
