# Quantitative Risk Architecture & Model Validation Frameworks

A production-grade code portfolio of independent statistical research, simulation pipelines, and validation engines tailored for banking risk environments (Basel III/IV Internal Ratings-Based models).

## Framework Overview

This repository acts as an independent validation framework designed to monitor model degradation, time-series conditional volatility, and credit risk calibration parameters.

### 1. Model Drift Monitoring Engine (`data_drift_psi.py`)
*   **Statistical Methodology:** Implements the **Population Stability Index (PSI)** using a relative symmetric Kullback-Leibler divergence vector over continuous distributions.
*   **Use Case:** Tracks feature distribution shifts between model development baselines (e.g., underwriting metrics) and real-time production inference environments.
*   **Operational Thresholds:** 
    *   $\text{PSI} < 0.10$: Stable Distribution (No Action Required)
    *   $0.10 \le \text{PSI} \le 0.25$: Moderate Shift (Review Feature Integrity)
    *   $\text{PSI} > 0.25$: Structural Break (Mandatory Model Recalibration)

### 2. Time-Series Volatility Forecaster (`garch_forecasting.py`)
*   **Statistical Methodology:** Fits an **Autoregressive Conditional Heteroskedasticity GARCH(1,1)** framework using a Constant Mean engine.
*   **Probability Distribution:** Configured with a **Student's t-distribution** to explicitly capture the heavy tails (leptokurticity) and asset volatility clustering native to empirical financial returns.
*   **Use Case:** Generates out-of-sample conditional variance projections to quantify market risk profiles and Portfolio Value-at-Risk (VaR) horizons.

### 3. Credit Risk Calibration Auditor (`model_validation_backtest.py`)
*   **Statistical Methodology:** Executes a **One-Tailed Binomial Hypothesis Test** utilizing discrete cumulative distribution function (CDF) analysis.
*   **Hypothesis Formulation:**
    *   $H_0: \text{True Portfolio Default Rate} \le \text{Calibrated Probability of Default (PD)}$
    *   $H_1: \text{True Portfolio Default Rate} > \text{Calibrated Probability of Default (PD)}$ *(Underestimation of Risk)*
*   **Use Case:** Validates retail/wholesale rating bucket calibrations against empirical default realizations to meet regulatory backtesting compliance standards.

---

## Technical Prerequisites & Setup

Ensure you have Python 3.9+ installed. Install the necessary quantitative dependencies via terminal:

```bash
pip install numpy pandas scipy arch yfinance
```

### Execution
To audit the validation environments locally, run any script directly from your terminal:
```bash
python data_drift_psi.py
python garch_forecasting.py
python model_validation_backtest.py
```
