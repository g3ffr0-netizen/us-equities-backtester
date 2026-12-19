# US Equities Backtester

Interactive US Equities / ETF swing-trading backtesting engine built with Streamlit, Plotly, NumPy, Pandas, and `yfinance` (Parquet cached).

*Default universe:* `SPY`, `QQQ`, `IWM`, `XLE`, `XLK`, `XLF`, `TLT`, `GLD` (plus `SHY` cash proxy).

## Strategies
- **RSI-2 Mean Reversion** (bull-regime SMA-200 filter)
- **Momentum Trend (50/200 SMA)**
- **Hybrid Momentum + RSI-2**
- **Top-K Relative Strength**
- **Walk-Forward Validation Engine** (out-of-sample folds)

## Local Run & Tests
```powershell
pip install -r requirements.txt
streamlit run app.py
pytest -v
```

## Streamlit Cloud Deployment
- **Repository:** `g3ffr0-netizen/us-equities-backtester`
- **Branch:** `main`
- **Main file path:** `app.py`
