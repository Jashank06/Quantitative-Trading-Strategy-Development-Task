# Quick Start Guide

## Get Started in 3 Steps

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline
```bash
python3 run_pipeline.py
```

This will automatically execute all 7 notebooks in sequence and generate:
- Data files in `data/`
- Performance metrics in `results/`
- Visualizations in `plots/`
- Trained models in `models/`

### 3. View Results
```bash
jupyter notebook
```

Then open any notebook to see detailed analysis.

## Manual Execution

If you prefer to run notebooks individually:

```bash
jupyter notebook
```

Then execute notebooks in this order:
1. `01_data_acquisition.ipynb` - Fetch data
2. `02_data_cleaning.ipynb` - Clean and merge
3. `03_feature_engineering.ipynb` - Calculate features
4. `04_regime_detection.ipynb` - Detect regimes
5. `05_baseline_strategy.ipynb` - Backtest strategy
6. `06_ml_models.ipynb` - Train ML models
7. `07_outlier_analysis.ipynb` - Analyze top trades

## Troubleshooting

### ModuleNotFoundError
```bash
pip install -r requirements.txt
```

### Jupyter not found
```bash
pip install jupyter notebook
```

### Python version issues
Requires Python 3.8+. Check with:
```bash
python3 --version
```

## Expected Runtime

- Data Acquisition: ~2-5 minutes
- Data Cleaning: ~1-2 minutes
- Feature Engineering: ~2-3 minutes
- Regime Detection: ~3-5 minutes
- Baseline Strategy: ~1-2 minutes
- ML Models: ~5-10 minutes (varies by hardware)
- Outlier Analysis: ~1-2 minutes

**Total**: ~15-30 minutes for complete pipeline

## Next Steps After Execution

1. **Review Performance Metrics**
   - Open `results/baseline_performance.csv`
   - Check Sharpe ratio, win rate, drawdown

2. **Examine Visualizations**
   - Equity curves in `plots/`
   - Regime overlays
   - Feature importance

3. **Iterate and Improve**
   - Modify strategy parameters in `src/strategy.py`
   - Try different features
   - Experiment with ML model hyperparameters

4. **Deploy or Present**
   - Create presentation from results
   - Document findings
   - Share on GitHub
