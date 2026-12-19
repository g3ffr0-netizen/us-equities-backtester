from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtester import (
    BacktestConfig,
    BacktestEngine,
    DataManager,
    DEFAULT_UNIVERSE,
    HybridMomentumRSI2Strategy,
    MomentumTrendStrategy,
    RSI2MeanReversionStrategy,
    TopKRelativeStrengthStrategy,
    WalkForwardEngine,
    compute_rsi,
    compute_sma,
    load_cash_returns,
)

st.set_page_config(page_title="US Swing-Trading Backtester", layout="wide")
st.title("US Equities Swing-Trading Backtesting Engine")


@st.cache_data(show_spinner="Loading market data from Parquet / yfinance...")
def load_cached_universe(tickers: tuple[str, ...], start: str) -> dict:
    dm = DataManager()
    load_list = sorted(set(tickers) | {"SPY"})
    return dm.load_universe(load_list, start=start)


@st.cache_data(show_spinner="Loading SHY cash proxy...")
def load_cash(start: str):
    return load_cash_returns(DataManager(), start=start)


with st.sidebar:
    st.header("Configuration")
    strategy_choice = st.selectbox(
        "Strategy",
        [
            "RSI-2 Mean Reversion",
            "Momentum Trend (50/200 SMA)",
            "Hybrid Momentum + RSI-2",
            "Top-K Relative Strength Momentum",
        ],
    )
    selected_tickers = st.multiselect(
        "ETF Universe",
        options=DEFAULT_UNIVERSE,
        default=DEFAULT_UNIVERSE,
    )
    start_date = st.text_input("Start Date", value="2005-01-01")
    use_walk_forward = st.checkbox("Walk-Forward Validation (3Y Train / 1Y OOS)", value=True)

    st.subheader("Strategy Parameters")
    if strategy_choice == "RSI-2 Mean Reversion":
        rsi_entry = st.slider("RSI-2 Entry Threshold", min_value=2, max_value=30, value=10, step=1)
        rsi_exit = st.slider("RSI-2 Exit Threshold", min_value=50, max_value=95, value=70, step=1)
        strategy = RSI2MeanReversionStrategy(rsi_entry=float(rsi_entry), rsi_exit=float(rsi_exit))
    elif strategy_choice == "Hybrid Momentum + RSI-2":
        rsi_entry = st.slider("RSI-2 Entry Threshold", min_value=2, max_value=30, value=10, step=1)
        rsi_exit = st.slider("RSI-2 Exit Threshold", min_value=50, max_value=95, value=70, step=1)
        strategy = HybridMomentumRSI2Strategy(rsi_entry=float(rsi_entry), rsi_exit=float(rsi_exit))
    elif strategy_choice == "Top-K Relative Strength Momentum":
        top_k = st.slider("Top K ETFs", min_value=1, max_value=5, value=3, step=1)
        lookback = st.slider("Momentum Lookback (days)", min_value=63, max_value=252, value=126, step=1)
        rebal = st.selectbox("Rebalance Frequency", ["Monthly (ME)", "Weekly (W-FRI)"])
        strategy = TopKRelativeStrengthStrategy(
            top_k=top_k,
            lookback_days=lookback,
            rebalance_freq="ME" if rebal.startswith("Monthly") else "W-FRI",
        )
    else:
        fast_w = st.slider("Fast SMA Window", min_value=10, max_value=100, value=50, step=5)
        slow_w = st.slider("Slow SMA Window", min_value=100, max_value=300, value=200, step=10)
        strategy = MomentumTrendStrategy(fast_window=fast_w, slow_window=slow_w)

    st.subheader("Risk & Execution")
    sizing_mode = st.selectbox("Sizing Mode", ["equal_weight_active", "fractional_kelly"])
    kelly_frac = st.slider("Kelly Fraction", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
    max_cap = st.slider("Max Position Cap", min_value=0.05, max_value=1.0, value=0.25, step=0.05)
    cost_bps = st.slider("Total Cost (Slippage + Comm bps)", min_value=0, max_value=50, value=10, step=1)


if not selected_tickers:
    st.warning("Please select at least one ticker in the sidebar.")
    st.stop()

all_data = load_cached_universe(tuple(selected_tickers), start_date)
universe_data = {tk: all_data[tk] for tk in selected_tickers}
spy_df = all_data["SPY"]

config = BacktestConfig(
    initial_capital=100_000.0,
    slippage_bps=cost_bps / 2.0,
    commission_bps=cost_bps / 2.0,
    kelly_fraction=kelly_frac,
    max_position_cap=max_cap,
    sizing_mode=sizing_mode,
)
cash_returns = load_cash(start_date)

tab_bt, tab_scan = st.tabs(["Backtest & Walk-Forward", "Live Daily Signal Scanner"])

# ---------------------------------------------------------------------------
# Tab 1: Backtest & Walk-Forward
# ---------------------------------------------------------------------------
with tab_bt:
    if use_walk_forward:
        result = WalkForwardEngine(strategy=strategy, config=config, train_years=3, test_years=1).run(
            universe_data, cash_returns=cash_returns
        )
    else:
        result = BacktestEngine(strategy=strategy, config=config).run(
            universe_data, cash_returns=cash_returns
        )

    # Align SPY Buy & Hold to the exact strategy evaluation dates
    spy_aligned = spy_df["Close"].reindex(result.equity_curve.index).ffill()
    spy_equity = config.initial_capital * (spy_aligned / spy_aligned.iloc[0])

    m = result.metrics
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("CAGR", f"{m['CAGR']:.2%}")
    c2.metric("Sharpe Ratio", f"{m['Sharpe Ratio']:.2f}")
    c3.metric("Sortino Ratio", f"{m['Sortino Ratio']:.2f}")
    c4.metric("Max Drawdown", f"{m['Max Drawdown']:.2%}")
    c5.metric("Win Rate", f"{m['Win Rate']:.2%}")
    c6.metric("Trade Count", f"{m['Trade Count']}")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result.equity_curve.index,
            y=result.equity_curve.values,
            name=strategy.name,
            line=dict(width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=spy_equity.index,
            y=spy_equity.values,
            name="SPY Buy & Hold",
            line=dict(width=1.8, dash="dot"),
        )
    )
    fig.update_layout(
        title="Portfolio Equity Curve vs. SPY Buy & Hold ($100k Initial)",
        xaxis_title="Date",
        yaxis_title="Equity ($)",
        hovermode="x unified",
        template="plotly_dark",
        height=500,
    )
    st.plotly_chart(fig, width="stretch")

    dd = (result.equity_curve / result.equity_curve.cummax()) - 1.0
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(x=dd.index, y=dd.values * 100.0, fill="tozeroy", name="Drawdown (%)"))
    fig_dd.update_layout(
        title="Strategy Drawdown (%)",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        template="plotly_dark",
        height=300,
    )
    st.plotly_chart(fig_dd, width="stretch")

    if result.fold_metrics is not None and not result.fold_metrics.empty:
        st.subheader("Walk-Forward Out-of-Sample Fold Breakdown")
        st.dataframe(result.fold_metrics, width="stretch")
        st.download_button(
            "Download Fold Breakdown (CSV)",
            data=result.fold_metrics.to_csv(index=False).encode("utf-8"),
            file_name="walk_forward_folds.csv",
            mime="text/csv",
        )

    export_df = pd.concat(
        [
            result.equity_curve.rename("Equity"),
            result.daily_returns.rename("Daily Return"),
            result.positions.add_prefix("Weight_"),
        ],
        axis=1,
    )
    export_df.index.name = "Date"
    st.download_button(
        "Download Equity Curve & Weights (CSV)",
        data=export_df.to_csv().encode("utf-8"),
        file_name="equity_curve_and_weights.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------------------------
# Tab 2: Live Daily Signal Scanner
# ---------------------------------------------------------------------------
with tab_scan:
    st.subheader("Live Daily Signal Scanner")
    st.caption(
        "Uses the latest available closing bar. Actions apply to tomorrow's open under the "
        f"selected strategy ({strategy.name}). Target weights use equal-weight-active sizing "
        "with the Max Position Cap; unallocated weight is parked in SHY."
    )

    if st.button("Refresh Market Data"):
        dm = DataManager()
        dm.load_universe(sorted(set(selected_tickers) | {"SPY"}), start=start_date, force_refresh=True)
        dm.load_ticker("SHY", start=start_date, force_refresh=True)
        st.cache_data.clear()
        st.rerun()

    sig_df = strategy.generate_universe_signals(universe_data).reindex(columns=selected_tickers).fillna(0.0)
    latest_sig = sig_df.iloc[-1]
    prev_sig = sig_df.iloc[-2] if len(sig_df) > 1 else latest_sig * 0.0
    n_active = int((latest_sig > 0).sum())
    slot = getattr(strategy, "slot_weight", None)
    if slot is not None:
        per_name = min(max_cap, slot)
    else:
        per_name = min(max_cap, 1.0 / n_active) if n_active > 0 else 0.0

    rows = []
    for tk in selected_tickers:
        df = universe_data[tk]
        close = df["Close"]
        sma200 = compute_sma(close, 200).iloc[-1]
        ret6m = close.iloc[-1] / close.iloc[-127] - 1.0 if len(close) > 127 else np.nan
        rsi2 = compute_rsi(close, 2).iloc[-1]
        active = latest_sig[tk] > 0
        if active and prev_sig[tk] > 0:
            action = "HOLD"
        elif active:
            action = "BUY"
        else:
            action = "CASH"
        rows.append(
            {
                "Ticker": tk,
                "Latest Close": round(float(close.iloc[-1]), 2),
                "200-Day SMA": round(float(sma200), 2) if pd.notna(sma200) else None,
                "Above SMA-200": "Yes" if pd.notna(sma200) and close.iloc[-1] > sma200 else "No",
                "6M Return (%)": round(float(ret6m) * 100.0, 2) if pd.notna(ret6m) else None,
                "RSI-2": round(float(rsi2), 1) if pd.notna(rsi2) else None,
                "Action for Tomorrow's Open": action,
                "Target Weight (%)": round(per_name * 100.0, 1) if active else 0.0,
            }
        )
    scan_df = pd.DataFrame(rows)
    st.caption(f"Latest bar: {max(df.index[-1] for df in universe_data.values()).date()}")
    st.dataframe(scan_df, width="stretch", hide_index=True)
    st.metric("SHY / Cash Weight (%)", f"{max(0.0, 100.0 - scan_df['Target Weight (%)'].sum()):.1f}")
    st.download_button(
        "Download Scanner (CSV)",
        data=scan_df.to_csv(index=False).encode("utf-8"),
        file_name="live_signals.csv",
        mime="text/csv",
    )
