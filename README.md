# Quantitative Risk Architecture & Model Validation Frameworks

An independent validation framework designed to monitor data pipeline stability, time-series conditional volatility, and credit risk calibration parameters under Basel IRB compliance standards.

## Production Framework Overview

Rather than relying on idealized statistical assumptions, these engines are built to handle the data contamination, optimization challenges, and structural breaks common to production banking infrastructure.

### 1. Model Drift Monitoring Engine (`data_drift_psi.py`)
*   **Methodology:** Computes Population Stability Index (PSI) using relative symmetric Kullback-Leibler divergence vectors over continuous feature distributions.
*   **Production Safeguards:** Incorporates automated lognormal screening filters to isolate data omissions, handles zero-count buckets safely via epsilon floor assignment, and injects uniform boundary jitter to prevent matrix overlap on heavily zero-inflated arrays.
*   **Operational Benchmarks:** 
    *   PSI < 0.10: Stable Profile (Green Alert)
    *   0.10 <= PSI <= 0.25: Feature Degradation Tracking (Amber Alert)
    *   PSI > 0.25: Structural Population Break / Recalibration Mandatory (Red Alert)

### 2. Time-Series Volatility Forecaster (`garch_forecasting.py`)
*   **Methodology:** Fits a Constant Mean GARCH(1,1) volatility framework utilizing standard Maximum Likelihood Estimation.
*   **Distribution Spec:** Configured with a Student's t-distribution to model conditional variance clustering and the heavy tail kurtosis native to empirical financial returns.
*   **Model Critique & Diagnostics:** Runs explicit post-estimation Ljung-Box Q-tests on squared standardized residuals to verify that conditional heteroskedasticity is fully filtered. Employs a 250-iteration optimizer ceiling to prevent convergence failures on highly volatile assets.

### 3. Credit Risk Calibration Auditor (`model_validation_backtest.py`)
*   **Methodology:** Executes an exact discrete One-Tailed Binomial Hypothesis Test utilizing cumulative distribution function (CDF) analysis.
*   **Hypothesis Loop:** Tests if empirical realizations significantly exceed calibrated expectations.
*   **Vectorization:** Processes individual, changing obligor-level predicted Probability of Default (PD) arrays rather than flat portfolio averages. Outputs a structured, table-ready Pandas data frame aligned with European Basel Traffic Light regulatory standards.

---

## Workspace Setup & Execution

### Prerequisites
* Python 3.9+
* Libraries: `numpy`, `pandas`, `scipy`, `arch`, `yfinance`, `statsmodels`

```bash
pip install numpy pandas scipy arch yfinance statsmodels
```

### Local Execution & Testing
Run any engine via your terminal environment to observe live pipeline logs and validation summaries:
```bash
python data_drift_psi.py
python garch_forecasting.py
python model_validation_backtest.py