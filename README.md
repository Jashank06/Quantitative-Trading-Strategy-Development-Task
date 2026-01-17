# Quantitative Trading Strategy Development System

A complete quantitative trading system for NIFTY 50 featuring data acquisition, feature engineering with options Greeks, Hidden Markov Model regime detection, EMA-based trading strategy, and machine learning enhancement.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Results Summary](#results-summary)
- [Technologies Used](#technologies-used)

## 🎯 Overview

This project implements a comprehensive quantitative trading system that:
1. Fetches and processes NIFTY 50 spot, futures, and options data
2. Engineers technical indicators and options Greeks
3. Detects market regimes using Hidden Markov Models
4. Implements a 5/15 EMA crossover strategy with regime filtering
5. Enhances strategy using XGBoost and LSTM machine learning models
6. Analyzes high-performance trades using statistical methods

**Assignment**: ML Engineer + Quantitative Researcher (Fresher Level)  
**Duration**: 5 Days (14-18 January 2025)

## ✨ Features

### Data Pipeline
- **NIFTY 50 Spot**: 5-minute OHLCV data for 1 year
- **NIFTY Futures**: Current month contract with rollover handling
- **NIFTY Options**: ATM±2 strikes (Call & Put) with IV, Greeks, OI, Volume

### Feature Engineering
- **Technical Indicators**: EMA (5, 15), ATR
- **Options Greeks**: Delta, Gamma, Theta, Vega, Rho (Black-Scholes)
- **Derived Features**: 
  - Average IV, IV Spread
  - PCR (OI-based, Volume-based)
  - Futures Basis
  - Delta Neutral Ratio, Gamma Exposure
  - Time-based features and lags

### Market Regime Detection
- Hidden Markov Model with 3 states:
  - **+1**: Uptrend
  - **0**: Sideways
  - **-1**: Downtrend
- Regime visualization and transition analysis

### Trading Strategy
- **5/15 EMA Crossover** with regime filtering
- LONG only in uptrend (+1), SHORT only in downtrend (-1)
- Comprehensive backtesting with performance metrics

### Machine Learning Enhancement
- **Model A**: XGBoost with time-series cross-validation
- **Model B**: LSTM with sequence modeling
- Binary classification for trade profitability prediction
- ML-filtered strategy implementation

### High-Performance Analysis
- Outlier trade detection (Z-score > 3)
- Statistical pattern recognition
- Feature importance analysis

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip

### Setup

```bash
cd "Quantitative Trading Strategy Development Task"

python -m venv venv
source venv/bin/activate  


pip install -r requirements.txt

python -m ipykernel install --user --name=quant-trading
```

## 📁 Project Structure

```
Quantitative Trading Strategy Development Task/
├── data/                          # All CSV data files
│   ├── nifty_spot_5min.csv
│   ├── nifty_futures_5min.csv
│   ├── nifty_options_5min.csv
│   ├── nifty_merged_5min.csv
│   └── nifty_features_5min.csv
│
├── notebooks/                     # Jupyter notebooks
│   ├── 01_data_acquisition.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_regime_detection.ipynb
│   ├── 05_baseline_strategy.ipynb
│   ├── 06_ml_models.ipynb
│   └── 07_outlier_analysis.ipynb
│
├── src/                          # Python modules
│   ├── __init__.py
│   ├── data_utils.py            # Data fetching
│   ├── data_cleaning.py         # Data cleaning
│   ├── greeks.py                # Black-Scholes Greeks
│   ├── features.py              # Feature engineering
│   ├── regime.py                # HMM regime detection
│   ├── strategy.py              # Trading strategy
│   ├── backtest.py              # Performance metrics
│   └── ml_models.py             # XGBoost & LSTM
│
├── models/                       # Saved ML models
│   ├── xgboost_model.json
│   └── lstm_model.h5
│
├── results/                      # Result files
│   ├── data_cleaning_report.txt
│   ├── baseline_performance.csv
│   ├── ml_performance.csv
│   └── outlier_analysis.csv
│
├── plots/                        # Visualizations
│   ├── regime_overlay.png
│   ├── transition_matrix.png
│   ├── equity_curve.png
│   └── feature_importance.png
│
├── requirements.txt              # Dependencies
└── README.md                     # This file
```

## 💻 Usage

### Running the Complete Pipeline

Execute the notebooks in order:

```bash
# Navigate to project directory
cd "/path/to/Quantitative Trading Strategy Development Task"

# Start Jupyter
jupyter notebook
```

Then run notebooks sequentially:

1. **01_data_acquisition.ipynb**: Fetch NIFTY data
2. **02_data_cleaning.ipynb**: Clean and merge datasets
3. **03_feature_engineering.ipynb**: Calculate Greeks and features
4. **04_regime_detection.ipynb**: Train HMM and detect regimes
5. **05_baseline_strategy.ipynb**: Backtest EMA strategy
6. **06_ml_models.ipynb**: Train XGBoost and LSTM models
7. **07_outlier_analysis.ipynb**: Analyze high-performance trades

### Using Individual Modules

```python
# Example: Fetch data
from src.data_utils import NIFTYDataFetcher
from datetime import datetime, timedelta

end_date = datetime.now()
start_date = end_date - timedelta(days=365)

fetcher = NIFTYDataFetcher(
    start_date=start_date.strftime('%Y-%m-%d'),
    end_date=end_date.strftime('%Y-%m-%d')
)

spot_df = fetcher.fetch_nifty_spot()
```

```python
# Example: Calculate Greeks
from src.greeks import BlackScholesGreeks

bs = BlackScholesGreeks(risk_free_rate=0.065)
greeks = bs.calculate_all_greeks(
    spot=19500,
    strike=19500,
    time_to_expiry=10/365,
    volatility=0.15,
    option_type='CE'
)
```

```python
# Example: Run backtest
from src.strategy import EMAStrategy
from src.backtest import PerformanceMetrics

strategy = EMAStrategy(use_regime_filter=True)
df_with_positions, trades = strategy.backtest(df)

metrics = PerformanceMetrics(trades)
metrics.print_summary()
```

## 📊 Results Summary

*(This section will be populated after running all notebooks)*

### Baseline Strategy Performance
- **Total Trades**: TBD
- **Win Rate**: TBD%
- **Total Return**: TBD%
- **Sharpe Ratio**: TBD
- **Max Drawdown**: TBD%

### ML-Enhanced Performance
- **XGBoost**:
  - Accuracy: TBD
  - Sharpe Improvement: TBD
- **LSTM**:
  - Accuracy: TBD
  - Sharpe Improvement: TBD

### Key Insights
1. TBD
2. TBD
3. TBD

## 🛠 Technologies Used

### Data Processing
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **yfinance**: Market data fetching

### Options Pricing
- **py_vollib**: Options Greeks calculation
- **scipy**: Statistical functions

### Visualization
- **matplotlib**: Core plotting
- **seaborn**: Statistical visualizations
- **plotly**: Interactive charts

### Machine Learning
- **XGBoost**: Gradient boosting
- **TensorFlow/Keras**: Deep learning
- **scikit-learn**: ML utilities
- **hmmlearn**: Hidden Markov Models

### Development
- **Jupyter**: Interactive notebooks
- **Git**: Version control

## 📈 Performance Metrics Calculated

1. **Return Metrics**: Total Return, Win Rate, Profit Factor
2. **Risk Metrics**: Sharpe Ratio, Sortino Ratio, Calmar Ratio
3. **Drawdown**: Maximum Drawdown (absolute and %)
4. **Trade Stats**: Average duration, Best/Worst trades

## 🔍 Key Components Explained

### Black-Scholes Greeks
Implemented from scratch using the Black-Scholes option pricing model with:
- Risk-free rate: 6.5% (India)
- Volatility: Implied Volatility from options chain
- Time to expiry: Calculated from monthly expiry (last Thursday)

### HMM Regime Detection
Uses options-based features to classify market into:
- **Uptrend**: High positive returns, specific IV characteristics
- **Sideways**: Low volatility, range-bound
- **Downtrend**: Negative returns, elevated IV

### Strategy Logic
```
LONG Entry: 5 EMA > 15 EMA AND Regime = +1
LONG Exit: 5 EMA < 15 EMA

SHORT Entry: 5 EMA < 15 EMA AND Regime = -1
SHORT Exit: 5 EMA > 15 EMA

No trades in Regime 0 (Sideways)
```

## 📝 Notes

1. **Data Source**: This implementation uses yfinance for demonstration. For production use with actual NIFTY data, integrate with:
   - Zerodha Kite Connect API
   - ICICI Breeze API
   - NSE Historical Data

2. **Options Data**: Currently using simulated options data with realistic characteristics. Replace with actual options chain data for production.

3. **Backtesting Assumptions**:
   - No slippage or transaction costs
   - Perfect execution at next candle open
   - No position sizing (fixed lot)

## 👥 Author

**Your Name**  
Email: your.email@example.com  
Submission Date: 18 January 2025

## 📄 License

This project is created as part of a technical assignment.

## 🙏 Acknowledgments

- Assignment provided by Klypto
- NIFTY 50 data from NSE
- Black-Scholes model for options pricing

---

**Note**: This is a quantitative research project for educational and demonstration purposes. Past performance does not guarantee future results. Always do your own research before trading.
