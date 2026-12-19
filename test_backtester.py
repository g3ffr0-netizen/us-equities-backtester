from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtester import (
    BacktestConfig,
    BacktestEngine,
    BaseStrategy,
    RSI2MeanReversionStrategy,
    TopKRelativeStrengthStrategy,
    WalkForwardEngine,
)


def make_synthetic_ohlcv(
    closes: np.ndarray,
    start: str = "2010-01-01",
    spread: float = 0.002,
) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * (1.0 + spread)
    lows = np.minimum(opens, closes) * (1.0 - spread)
    volume = np.full(len(closes), 1_000_000.0)
    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volume,
        },
        index=dates,
    )


def test_zero_lookahead_bias() -> None:
    """
    Mutating all prices strictly after day T must NOT alter signals,
    positions, or equity up to and including day T.
    """
    rng = np.random.default_rng(42)
    n_days = 400
    returns = rng.normal(0.0005, 0.015, size=n_days)
    closes = 100.0 * np.cumprod(1.0 + returns)
    df_orig = make_synthetic_ohlcv(closes)

    cutoff_idx = 300
    cutoff_date = df_orig.index[cutoff_idx]

    df_mutated = df_orig.copy()
    # Inject a massive crash and spike strictly after cutoff_idx
    df_mutated.iloc[cutoff_idx + 1 :, df_mutated.columns.get_loc("Close")] *= 0.25
    df_mutated.iloc[cutoff_idx + 1 :, df_mutated.columns.get_loc("Open")] *= 0.25
    df_mutated.iloc[cutoff_idx + 1 :, df_mutated.columns.get_loc("High")] *= 0.25
    df_mutated.iloc[cutoff_idx + 1 :, df_mutated.columns.get_loc("Low")] *= 0.25

    strategy = RSI2MeanReversionStrategy()
    config = BacktestConfig(slippage_bps=5.0, commission_bps=5.0)
    engine = BacktestEngine(strategy=strategy, config=config)

    res_orig = engine.run({"SYN": df_orig})
    res_mut = engine.run({"SYN": df_mutated})

    pd.testing.assert_series_equal(
        res_orig.raw_signals["SYN"].loc[:cutoff_date],
        res_mut.raw_signals["SYN"].loc[:cutoff_date],
    )
    pd.testing.assert_series_equal(
        res_orig.positions["SYN"].loc[:cutoff_date],
        res_mut.positions["SYN"].loc[:cutoff_date],
    )
    pd.testing.assert_series_equal(
        res_orig.equity_curve.loc[:cutoff_date],
        res_mut.equity_curve.loc[:cutoff_date],
    )


def test_transaction_costs_strictly_reduce_equity() -> None:
    """
    On an active mean-reverting series in a bull regime, positive slippage
    and commission must strictly reduce final equity compared to zero costs.
    """
    n_days = 350
    # Smooth uptrend with oscillating 3-day pullbacks so RSI-2 triggers repeatedly
    t = np.arange(n_days)
    trend = 100.0 + 0.15 * t
    oscillation = 3.0 * np.sin(2.0 * np.pi * t / 5.0)
    closes = trend + oscillation
    df = make_synthetic_ohlcv(closes, spread=0.001)

    strategy = RSI2MeanReversionStrategy(rsi_entry=25.0, rsi_exit=65.0)

    cfg_zero = BacktestConfig(slippage_bps=0.0, commission_bps=0.0)
    cfg_cost = BacktestConfig(slippage_bps=10.0, commission_bps=10.0)

    res_zero = BacktestEngine(strategy, cfg_zero).run({"SYN": df})
    res_cost = BacktestEngine(strategy, cfg_cost).run({"SYN": df})

    assert res_zero.metrics["Trade Count"] > 0, "Expected trades on oscillating bull series"
    assert res_cost.equity_curve.iloc[-1] < res_zero.equity_curve.iloc[-1]


def test_regime_filter_stays_in_cash_during_bear_market() -> None:
    """
    During a sustained bear market (Close < SMA-200) with sharp oversold dips
    (RSI-2 < 10), the strategy must remain 100% in cash.
    """
    n_days = 350
    t = np.arange(n_days)
    # Steady downtrend with occasional sharp 2-day drops to trigger RSI(2) < 10
    closes = 200.0 - 0.35 * t
    for i in range(220, n_days, 20):
        closes[i] -= 8.0
        closes[i + 1] -= 10.0

    df = make_synthetic_ohlcv(closes)
    strategy = RSI2MeanReversionStrategy(rsi_entry=10.0, rsi_exit=70.0, regime_sma_window=200)
    config = BacktestConfig(cash_yield_annual=0.0)
    res = BacktestEngine(strategy, config).run({"BEAR": df})

    assert (res.positions["BEAR"] == 0.0).all()
    assert res.metrics["Trade Count"] == 0
    assert np.isclose(res.equity_curve.iloc[-1], config.initial_capital)


def test_walk_forward_windows_no_overlap_or_duplicates() -> None:
    """
    Walk-forward test windows must be strictly non-overlapping, monotonically
    increasing, and contain zero duplicate dates.
    """
    rng = np.random.default_rng(7)
    n_days = 1800  # ~7+ business years
    closes = 100.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, size=n_days))
    df = make_synthetic_ohlcv(closes, start="2010-01-01")

    strategy = RSI2MeanReversionStrategy()
    config = BacktestConfig()
    wf = WalkForwardEngine(strategy=strategy, config=config, train_years=3, test_years=1)

    folds = wf.generate_folds(df.index.min(), df.index.max())
    assert len(folds) >= 3

    for i in range(len(folds) - 1):
        _, _, _, test_end_curr = folds[i]
        _, _, test_start_next, _ = folds[i + 1]
        assert test_end_curr < test_start_next, "OOS test windows must not overlap"

    res = wf.run({"SYN": df})
    idx = res.equity_curve.index
    assert idx.is_unique, "Stitched OOS equity curve contains duplicate dates"
    assert idx.is_monotonic_increasing, "Stitched OOS equity curve is not sorted"


class AlwaysFlat(BaseStrategy):
    name = "AlwaysFlat"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(0.0, index=df.index, name="signal")


def test_idle_cash_earns_yield() -> None:
    closes = 100.0 + np.arange(300) * 0.1
    df = make_synthetic_ohlcv(closes)
    config = BacktestConfig(cash_yield_annual=0.04)
    res = BacktestEngine(AlwaysFlat(), config).run({"SYN": df})
    assert (res.positions["SYN"] == 0.0).all()
    assert res.equity_curve.iloc[-1] > config.initial_capital


def test_topk_relative_strength_zero_lookahead_and_ranking() -> None:
    n_days = 400
    t = np.arange(n_days)
    growth = {"UP": 0.003, "UP2": 0.0015, "DOWN": -0.002, "DOWN2": -0.001}
    data = {tk: make_synthetic_ohlcv(100.0 * np.exp(g * t)) for tk, g in growth.items()}

    strategy = TopKRelativeStrengthStrategy(top_k=1, lookback_days=126, regime_sma_window=200)
    config = BacktestConfig(cash_yield_annual=0.0)
    engine = BacktestEngine(strategy, config)
    res = engine.run(data)

    # (a) ranking: strongest uptrend selected, weaker uptrend and downtrends ignored
    late = res.raw_signals.index[230:]
    assert (res.raw_signals.loc[late, "UP"] == 1.0).all()
    assert (res.raw_signals.loc[late, "UP2"] == 0.0).all()
    assert (res.raw_signals["DOWN"] == 0.0).all()
    assert (res.raw_signals["DOWN2"] == 0.0).all()
    assert (res.positions["DOWN"] == 0.0).all() and (res.positions["DOWN2"] == 0.0).all()
    assert res.positions["UP"].iloc[-1] > 0.0

    # (b) zero look-ahead: mutate prices after cutoff
    cutoff_idx = 300
    cutoff = data["UP"].index[cutoff_idx]
    mutated = {}
    for tk, df in data.items():
        m = df.copy()
        factor = 0.2 if tk == "UP" else 5.0
        m.iloc[cutoff_idx + 1 :, :4] *= factor
        mutated[tk] = m
    res_mut = engine.run(mutated)

    pd.testing.assert_frame_equal(res.raw_signals.loc[:cutoff], res_mut.raw_signals.loc[:cutoff])
    pd.testing.assert_frame_equal(res.positions.loc[:cutoff], res_mut.positions.loc[:cutoff])
    pd.testing.assert_series_equal(res.equity_curve.loc[:cutoff], res_mut.equity_curve.loc[:cutoff])