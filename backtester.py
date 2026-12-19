from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


DEFAULT_UNIVERSE: List[str] = [
    "SPY",
    "QQQ",
    "IWM",
    "XLE",
    "XLK",
    "XLF",
    "TLT",
    "GLD",
]


# ---------------------------------------------------------------------------
# Data & Parquet Caching Layer
# ---------------------------------------------------------------------------


class DataManager:
    """Downloads auto-adjusted daily OHLCV data via yfinance and caches as Parquet."""

    REQUIRED_COLS = ["Open", "High", "Low", "Close", "Volume"]

    def __init__(self, cache_dir: str | Path = "data_cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, ticker: str) -> Path:
        safe_name = ticker.replace("^", "_").replace("/", "_")
        return self.cache_dir / f"{safe_name}.parquet"

    @staticmethod
    def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df

        if isinstance(df.columns, pd.MultiIndex):
            df = df.copy()
            df.columns = df.columns.get_level_values(0)

        df = df.loc[:, ~df.columns.duplicated()].copy()
        missing = [c for c in DataManager.REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required OHLCV columns: {missing}")

        df = df[DataManager.REQUIRED_COLS].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df.dropna(subset=["Open", "High", "Low", "Close"])
        return df

    def load_ticker(
        self,
        ticker: str,
        start: str = "2005-01-01",
        end: Optional[str] = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        cache_file = self._cache_path(ticker)

        if cache_file.exists() and not force_refresh:
            df = pd.read_parquet(cache_file, engine="pyarrow")
            df = self._normalize_ohlcv(df)
        else:
            raw = yf.download(
                tickers=ticker,
                start=start,
                end=end,
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )
            if raw is None or raw.empty:
                raise RuntimeError(f"Failed to download data for ticker: {ticker}")
            df = self._normalize_ohlcv(raw)
            df.to_parquet(cache_file, engine="pyarrow", index=True)

        if start:
            df = df.loc[df.index >= pd.Timestamp(start)]
        if end:
            df = df.loc[df.index <= pd.Timestamp(end)]
        return df

    def load_universe(
        self,
        tickers: List[str] = DEFAULT_UNIVERSE,
        start: str = "2005-01-01",
        end: Optional[str] = None,
        force_refresh: bool = False,
    ) -> Dict[str, pd.DataFrame]:
        data: Dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            data[ticker] = self.load_ticker(
                ticker=ticker,
                start=start,
                end=end,
                force_refresh=force_refresh,
            )
        return data


def load_cash_returns(dm: DataManager, start: str = "2005-01-01", ticker: str = "SHY") -> Optional[pd.Series]:
    """Daily returns of the SHY T-bill proxy; None if unavailable (engine then uses cash_yield_annual)."""
    try:
        return dm.load_ticker(ticker, start=start)["Close"].pct_change().fillna(0.0).rename("cash_ret")
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Technical Indicators (Strictly Causal / Backward-Looking)
# ---------------------------------------------------------------------------


def compute_sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def compute_rsi(series: pd.Series, window: int = 2) -> pd.Series:
    """Wilder's RSI using causal exponential moving averages."""
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)

    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0, RSI is 100; when both are 0, RSI is 50
    rsi = rsi.where(avg_loss != 0.0, np.where(avg_gain > 0.0, 100.0, 50.0))
    return rsi


# ---------------------------------------------------------------------------
# Modular Strategy Layer
# ---------------------------------------------------------------------------


class BaseStrategy(ABC):
    """Abstract base class for daily close-generated trading signals."""

    name: str = "BaseStrategy"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Compute raw target position signal in [0.0, 1.0] using ONLY data
        available up to and including the close of day t.
        """
        raise NotImplementedError

    def generate_universe_signals(self, universe: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Signals for every ticker. Default: independent per-ticker signals.
        Portfolio-level strategies override this to rank across the universe."""
        return pd.DataFrame({tk: self.generate_signals(df) for tk, df in universe.items()})


@dataclass
class RSI2MeanReversionStrategy(BaseStrategy):
    """
    Short-Term Mean Reversion (RSI-2) + 200-Day SMA Regime Filter.
    - Regime Filter: Close > SMA(regime_sma_window)
    - Entry: RSI(rsi_window) < rsi_entry AND in bullish regime
    - Exit: RSI(rsi_window) > rsi_exit OR Close <= SMA(regime_sma_window)
    """

    rsi_window: int = 2
    rsi_entry: float = 10.0
    rsi_exit: float = 70.0
    regime_sma_window: int = 200
    name: str = "RSI-2 Mean Reversion + SMA-200"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["Close"]
        rsi = compute_rsi(close, window=self.rsi_window)
        sma = compute_sma(close, window=self.regime_sma_window)

        in_regime = close > sma
        entry_cond = (rsi < self.rsi_entry) & in_regime
        exit_cond = (rsi > self.rsi_exit) | (~in_regime)

        signals = np.zeros(len(close), dtype=float)
        holding = False

        entry_arr = entry_cond.fillna(False).to_numpy()
        exit_arr = exit_cond.fillna(True).to_numpy()
        valid_arr = (rsi.notna() & sma.notna()).to_numpy()

        for i in range(len(close)):
            if not valid_arr[i]:
                holding = False
                signals[i] = 0.0
                continue

            if not holding:
                if entry_arr[i]:
                    holding = True
            else:
                if exit_arr[i]:
                    holding = False

            signals[i] = 1.0 if holding else 0.0

        return pd.Series(signals, index=df.index, name="signal")


@dataclass
class MomentumTrendStrategy(BaseStrategy):
    """
    Pluggable Dual-SMA + 200-Day Regime Trend-Following Strategy.
    Long when SMA(fast) > SMA(slow) and Close > SMA(slow).
    """

    fast_window: int = 50
    slow_window: int = 200
    name: str = "Momentum Trend (50/200 SMA)"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        close = df["Close"]
        sma_fast = compute_sma(close, window=self.fast_window)
        sma_slow = compute_sma(close, window=self.slow_window)

        long_cond = (sma_fast > sma_slow) & (close > sma_slow)
        return long_cond.fillna(False).astype(float).rename("signal")


@dataclass
class HybridMomentumRSI2Strategy(BaseStrategy):
    """Long when EITHER Momentum Trend OR RSI-2 Mean Reversion is active, gated by the SMA regime filter."""

    rsi_entry: float = 10.0
    rsi_exit: float = 70.0
    fast_window: int = 50
    slow_window: int = 200
    regime_sma_window: int = 200
    name: str = "Hybrid Momentum + RSI-2"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        mom = MomentumTrendStrategy(self.fast_window, self.slow_window).generate_signals(df)
        rsi = RSI2MeanReversionStrategy(
            rsi_entry=self.rsi_entry, rsi_exit=self.rsi_exit, regime_sma_window=self.regime_sma_window
        ).generate_signals(df)
        close = df["Close"]
        regime = close > compute_sma(close, self.regime_sma_window)
        either = (mom > 0.0) | (rsi > 0.0)
        return (either & regime).astype(float).rename("signal")


@dataclass
class TopKRelativeStrengthStrategy(BaseStrategy):
    """
    Portfolio-level Top-K relative strength momentum.
    At each rebalance close, rank ETFs by trailing `lookback_days` return and hold the
    top_k that are also above their SMA and have a positive trailing return.
    Selection is held until the next rebalance. Signals use only data up to day t;
    the engine executes them at the open of t+1.
    """

    top_k: int = 3
    lookback_days: int = 126
    regime_sma_window: int = 200
    rebalance_freq: str = "ME"  # "ME" month-end, "W-FRI" weekly
    name: str = "Top-K Relative Strength Momentum"

    @property
    def slot_weight(self) -> float:
        return 1.0 / self.top_k

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        return self.generate_universe_signals({"X": df})["X"]

    def generate_universe_signals(self, universe: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        closes = pd.DataFrame({tk: df["Close"] for tk, df in universe.items()}).sort_index().ffill()
        ret = closes.pct_change(self.lookback_days)
        sma = closes.rolling(self.regime_sma_window, min_periods=self.regime_sma_window).mean()
        eligible = (closes > sma) & (ret > 0.0)
        score = ret.where(eligible)

        idx_series = pd.Series(closes.index, index=closes.index)
        rb_dates = idx_series.groupby(pd.Grouper(freq=self.rebalance_freq)).last().dropna()

        sel = pd.DataFrame(np.nan, index=closes.index, columns=closes.columns)
        for d in rb_dates:
            row = score.loc[d].dropna().nlargest(self.top_k)
            sel.loc[d] = 0.0
            sel.loc[d, row.index] = 1.0
        return sel.ffill().fillna(0.0)


# ---------------------------------------------------------------------------
# Risk, Kelly Sizing & Portfolio Backtest Engine
# ---------------------------------------------------------------------------


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    slippage_bps: float = 5.0
    commission_bps: float = 5.0
    kelly_fraction: float = 0.25
    max_position_cap: float = 0.25
    kelly_lookback_days: int = 252
    default_warmup_weight: float = 0.10
    sizing_mode: str = "equal_weight_active"  # or "fractional_kelly"
    cash_yield_annual: float = 0.03  # fallback when no SHY series is supplied

    @property
    def cash_daily_rate(self) -> float:
        return (1.0 + self.cash_yield_annual) ** (1.0 / 252.0) - 1.0

    @property
    def total_cost_rate(self) -> float:
        return (self.slippage_bps + self.commission_bps) / 10_000.0


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    daily_returns: pd.Series
    positions: pd.DataFrame
    raw_signals: pd.DataFrame
    trade_returns: List[float]
    metrics: Dict[str, float]
    fold_metrics: Optional[pd.DataFrame] = None


def compute_kelly_weight(
    past_trade_returns: List[float],
    kelly_fraction: float,
    max_position_cap: float,
    default_weight: float,
    min_trades: int = 10,
) -> float:
    """Computes fractional Kelly weight strictly from historical completed trades."""
    if len(past_trade_returns) < min_trades:
        return min(default_weight, max_position_cap)

    arr = np.asarray(past_trade_returns, dtype=float)
    wins = arr[arr > 0.0]
    losses = arr[arr < 0.0]

    if len(wins) == 0:
        return 0.0
    if len(losses) == 0:
        return max_position_cap

    win_rate = len(wins) / len(arr)
    avg_win = float(np.mean(wins))
    avg_loss = float(np.abs(np.mean(losses)))
    if avg_loss <= 0.0:
        return max_position_cap

    payoff_ratio = avg_win / avg_loss
    full_kelly = win_rate - (1.0 - win_rate) / payoff_ratio
    frac_kelly = max(0.0, kelly_fraction * full_kelly)
    return float(min(frac_kelly, max_position_cap))


def compute_metrics(
    equity_curve: pd.Series,
    daily_returns: pd.Series,
    trade_returns: List[float],
) -> Dict[str, float]:
    """Computes standard quantitative performance metrics."""
    if equity_curve.empty or len(daily_returns) == 0:
        return {
            "CAGR": 0.0,
            "Sharpe Ratio": 0.0,
            "Sortino Ratio": 0.0,
            "Max Drawdown": 0.0,
            "Win Rate": 0.0,
            "Trade Count": 0,
        }

    n_days = len(daily_returns)
    total_return = float(equity_curve.iloc[-1] / equity_curve.iloc[0])
    years = max(n_days / 252.0, 1.0 / 252.0)
    cagr = (total_return ** (1.0 / years) - 1.0) if total_return > 0 else -1.0

    mean_ret = float(daily_returns.mean())
    std_ret = float(daily_returns.std(ddof=1)) if n_days > 1 else 0.0
    sharpe = (mean_ret / std_ret) * np.sqrt(252.0) if std_ret > 1e-12 else 0.0

    downside = daily_returns[daily_returns < 0.0]
    downside_std = float(np.sqrt((downside ** 2).mean())) if len(downside) > 0 else 0.0
    sortino = (mean_ret / downside_std) * np.sqrt(252.0) if downside_std > 1e-12 else 0.0

    running_max = equity_curve.cummax()
    drawdown = (equity_curve / running_max) - 1.0
    max_dd = float(drawdown.min())

    trade_count = len(trade_returns)
    win_rate = (
        float(np.mean(np.asarray(trade_returns) > 0.0)) if trade_count > 0 else 0.0
    )

    return {
        "CAGR": float(cagr),
        "Sharpe Ratio": float(sharpe),
        "Sortino Ratio": float(sortino),
        "Max Drawdown": float(max_dd),
        "Win Rate": float(win_rate),
        "Trade Count": int(trade_count),
    }


class BacktestEngine:
    """
    Multi-asset daily backtesting engine with:
      - Strict 1-bar execution delay (signal at close of t executes at open of t+1)
      - Overnight gap + intraday return decomposition
      - Transaction costs (slippage + commission in bps) on turnover
      - Fractional Kelly position sizing with max-position cap
    """

    def __init__(self, strategy: BaseStrategy, config: BacktestConfig) -> None:
        self.strategy = strategy
        self.config = config

    @staticmethod
    def _extract_completed_trades(
        raw_signal: pd.Series,
        open_prices: pd.Series,
        close_prices: pd.Series,
        cost_rate: float,
    ) -> List[float]:
        """Tracks round-trip trade returns using 1-bar delayed Open execution."""
        sig = raw_signal.to_numpy()
        opens = open_prices.to_numpy()
        n = len(sig)
        trades: List[float] = []
        in_pos = False
        entry_price = 0.0

        # Signal at close[t-1] executes at open[t]
        for t in range(1, n):
            target = sig[t - 1] > 0.0
            if not in_pos and target:
                in_pos = True
                entry_price = opens[t] * (1.0 + cost_rate)
            elif in_pos and not target:
                in_pos = False
                exit_price = opens[t] * (1.0 - cost_rate)
                if entry_price > 0.0:
                    trades.append((exit_price / entry_price) - 1.0)

        return trades

    def run(
        self,
        universe_data: Dict[str, pd.DataFrame],
        fixed_kelly_weight: Optional[float] = None,
        eval_start: Optional[pd.Timestamp] = None,
        eval_end: Optional[pd.Timestamp] = None,
        cash_returns: Optional[pd.Series] = None,
    ) -> BacktestResult:
        if not universe_data:
            raise ValueError("universe_data cannot be empty.")

        tickers = sorted(universe_data.keys())
        common_index = universe_data[tickers[0]].index
        for tk in tickers[1:]:
            common_index = common_index.union(universe_data[tk].index)
        common_index = common_index.sort_values()

        aligned: Dict[str, pd.DataFrame] = {}
        opens_df = pd.DataFrame(index=common_index, columns=tickers, dtype=float)
        closes_df = pd.DataFrame(index=common_index, columns=tickers, dtype=float)

        for tk in tickers:
            df = universe_data[tk].reindex(common_index).ffill()
            opens_df[tk] = df["Open"]
            closes_df[tk] = df["Close"]
            aligned[tk] = df

        raw_signals_df = (
            self.strategy.generate_universe_signals(aligned)
            .reindex(index=common_index, columns=tickers)
            .fillna(0.0)
        )

        # Strict 1-bar execution delay:
        # Signal generated at Close[t-1] is executed at Open[t].
        # Position held overnight from Close[t-1] -> Open[t] is signal[t-2].
        # Position held intraday from Open[t] -> Close[t] is signal[t-1].
        exec_signals = raw_signals_df.shift(1).fillna(0.0)

        # Determine per-ticker position sizing (Fractional Kelly)
        if self.config.sizing_mode == "equal_weight_active":
            n_active = exec_signals.gt(0.0).sum(axis=1)
            slot = getattr(self.strategy, "slot_weight", None)
            if slot is not None:
                per_name = np.where(n_active > 0, min(self.config.max_position_cap, slot), 0.0)
            else:
                per_name = np.where(n_active > 0, np.minimum(self.config.max_position_cap, 1.0 / n_active.clip(lower=1)), 0.0)
            kelly_weights = pd.DataFrame(
                np.repeat(per_name[:, None], len(tickers), axis=1), index=common_index, columns=tickers, dtype=float
            )
        elif fixed_kelly_weight is not None:
            kelly_weights = pd.DataFrame(
                fixed_kelly_weight, index=common_index, columns=tickers, dtype=float
            )
        else:
            kelly_weights = pd.DataFrame(
                0.0, index=common_index, columns=tickers, dtype=float
            )
            for tk in tickers:
                sig_arr = raw_signals_df[tk].to_numpy()
                open_arr = opens_df[tk].to_numpy()
                past_trades: List[float] = []
                in_pos = False
                entry_px = 0.0
                w_arr = np.zeros(len(common_index), dtype=float)

                for t in range(len(common_index)):
                    if t >= 1:
                        target = sig_arr[t - 1] > 0.0
                        if not in_pos and target:
                            in_pos = True
                            entry_px = open_arr[t] * (1.0 + self.config.total_cost_rate)
                        elif in_pos and not target:
                            in_pos = False
                            exit_px = open_arr[t] * (1.0 - self.config.total_cost_rate)
                            if entry_px > 0.0:
                                past_trades.append((exit_px / entry_px) - 1.0)

                    # Strictly causal: weight for day t uses only trades closed <= t
                    w_arr[t] = compute_kelly_weight(
                        past_trade_returns=past_trades,
                        kelly_fraction=self.config.kelly_fraction,
                        max_position_cap=self.config.max_position_cap,
                        default_weight=self.config.default_warmup_weight,
                    )
                kelly_weights[tk] = w_arr

        # Target portfolio weights executed at Open[t]
        target_weights = exec_signals * kelly_weights

        # Enforce gross exposure <= 1.0 across active tickers (no leverage)
        gross_exposure = target_weights.sum(axis=1)
        scale = np.where(gross_exposure > 1.0, 1.0 / gross_exposure, 1.0)
        target_weights = target_weights.mul(scale, axis=0)

        prev_weights = target_weights.shift(1).fillna(0.0)

        # Overnight gap return: Close[t-1] -> Open[t]
        overnight_ret = (opens_df / closes_df.shift(1) - 1.0).fillna(0.0)
        # Intraday return: Open[t] -> Close[t]
        intraday_ret = (closes_df / opens_df - 1.0).fillna(0.0)

        # Turnover at Open[t]
        turnover = (target_weights - prev_weights).abs()
        tx_costs = turnover.sum(axis=1) * self.config.total_cost_rate

        port_overnight = (prev_weights * overnight_ret).sum(axis=1)
        port_intraday = (target_weights * intraday_ret).sum(axis=1)

        # Compounded daily portfolio return: (1 + r_overnight)*(1 - cost)*(1 + r_intraday) - 1
        daily_returns = (1.0 + port_overnight) * (1.0 - tx_costs) * (1.0 + port_intraday) - 1.0

        # Idle cash earns T-bill proxy (SHY) or the configured fallback yield
        cash_weight = (1.0 - target_weights.sum(axis=1)).clip(lower=0.0)
        if cash_returns is not None:
            cash_daily_ret = cash_returns.reindex(common_index).fillna(0.0)
        else:
            cash_daily_ret = pd.Series(self.config.cash_daily_rate, index=common_index)
        daily_returns = daily_returns + cash_weight * cash_daily_ret

        # Slice to evaluation window if requested (for Walk-Forward OOS slicing)
        if eval_start is not None:
            mask = daily_returns.index >= eval_start
            if eval_end is not None:
                mask &= daily_returns.index <= eval_end
            daily_returns = daily_returns.loc[mask]
            target_weights = target_weights.loc[mask]
            raw_signals_df = raw_signals_df.loc[mask]
            opens_df = opens_df.loc[mask]
            closes_df = closes_df.loc[mask]

        equity_curve = self.config.initial_capital * (1.0 + daily_returns).cumprod()

        # Collect completed trades in the evaluated window
        all_trades: List[float] = []
        for tk in tickers:
            all_trades.extend(
                self._extract_completed_trades(
                    raw_signal=raw_signals_df[tk],
                    open_prices=opens_df[tk],
                    close_prices=closes_df[tk],
                    cost_rate=self.config.total_cost_rate,
                )
            )

        metrics = compute_metrics(equity_curve, daily_returns, all_trades)
        return BacktestResult(
            equity_curve=equity_curve,
            daily_returns=daily_returns,
            positions=target_weights,
            raw_signals=raw_signals_df,
            trade_returns=all_trades,
            metrics=metrics,
        )


# ---------------------------------------------------------------------------
# Rolling Walk-Forward Validation Engine (3Y Train / 1Y OOS Test)
# ---------------------------------------------------------------------------


class WalkForwardEngine:
    """
    Rolling walk-forward engine:
      - Trains/estimates Kelly parameters on a 3-year window
      - Evaluates strictly out-of-sample on the subsequent 1-year window
      - Stitches OOS returns into a single continuous equity curve with zero overlap
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        config: BacktestConfig,
        train_years: int = 3,
        test_years: int = 1,
        warmup_days: int = 260,
    ) -> None:
        self.strategy = strategy
        self.config = config
        self.train_years = train_years
        self.test_years = test_years
        self.warmup_days = warmup_days

    def generate_folds(
        self, start_date: pd.Timestamp, end_date: pd.Timestamp
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
        folds: List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]] = []
        train_start = start_date

        while True:
            train_end = train_start + pd.DateOffset(years=self.train_years) - pd.Timedelta(days=1)
            test_start = train_end + pd.Timedelta(days=1)
            test_end = test_start + pd.DateOffset(years=self.test_years) - pd.Timedelta(days=1)

            if test_start > end_date:
                break
            if test_end > end_date:
                test_end = end_date

            folds.append((train_start, train_end, test_start, test_end))
            train_start = train_start + pd.DateOffset(years=self.test_years)

        return folds

    def run(
        self, universe_data: Dict[str, pd.DataFrame], cash_returns: Optional[pd.Series] = None
    ) -> BacktestResult:
        tickers = sorted(universe_data.keys())
        start_date = min(df.index.min() for df in universe_data.values())
        end_date = max(df.index.max() for df in universe_data.values())

        folds = self.generate_folds(start_date, end_date)
        if not folds:
            raise ValueError("Date range is too short for the requested walk-forward windows.")

        engine = BacktestEngine(strategy=self.strategy, config=self.config)

        oos_returns_parts: List[pd.Series] = []
        oos_positions_parts: List[pd.DataFrame] = []
        oos_signals_parts: List[pd.DataFrame] = []
        oos_trades: List[float] = []
        fold_records: List[Dict[str, object]] = []

        for fold_idx, (tr_start, tr_end, te_start, te_end) in enumerate(folds, start=1):
            # 1. Estimate Fractional Kelly weight strictly on the 3Y train window
            train_slice = {
                tk: df.loc[(df.index >= tr_start) & (df.index <= tr_end)]
                for tk, df in universe_data.items()
            }
            train_trades: List[float] = []
            train_slice = {tk: d for tk, d in train_slice.items() if len(d) >= 20}
            train_sigs = (
                self.strategy.generate_universe_signals(train_slice) if train_slice else pd.DataFrame()
            )
            for tk, df_tr in train_slice.items():
                sig_tr = train_sigs[tk].reindex(df_tr.index).fillna(0.0)
                train_trades.extend(
                    BacktestEngine._extract_completed_trades(
                        raw_signal=sig_tr,
                        open_prices=df_tr["Open"],
                        close_prices=df_tr["Close"],
                        cost_rate=self.config.total_cost_rate,
                    )
                )

            fold_kelly_w = compute_kelly_weight(
                past_trade_returns=train_trades,
                kelly_fraction=self.config.kelly_fraction,
                max_position_cap=self.config.max_position_cap,
                default_weight=self.config.default_warmup_weight,
            )

            # 2. Run on [te_start - warmup_days : te_end] so SMA-200/RSI-2 are warm,
            #    then strictly slice OOS returns to [te_start, te_end].
            buf_start = te_start - pd.Timedelta(days=int(self.warmup_days * 1.6))
            test_with_warmup = {
                tk: df.loc[(df.index >= buf_start) & (df.index <= te_end)]
                for tk, df in universe_data.items()
            }

            res_fold = engine.run(
                universe_data=test_with_warmup,
                fixed_kelly_weight=fold_kelly_w,
                eval_start=te_start,
                eval_end=te_end,
                cash_returns=cash_returns,
            )

            if res_fold.daily_returns.empty:
                continue

            oos_returns_parts.append(res_fold.daily_returns)
            oos_positions_parts.append(res_fold.positions)
            oos_signals_parts.append(res_fold.raw_signals)
            oos_trades.extend(res_fold.trade_returns)

            fold_records.append(
                {
                    "Fold": fold_idx,
                    "Train Start": tr_start.strftime("%Y-%m-%d"),
                    "Train End": tr_end.strftime("%Y-%m-%d"),
                    "Test Start": te_start.strftime("%Y-%m-%d"),
                    "Test End": te_end.strftime("%Y-%m-%d"),
                    "Kelly Weight": round(fold_kelly_w, 4),
                    "OOS CAGR": round(res_fold.metrics["CAGR"], 4),
                    "OOS Sharpe": round(res_fold.metrics["Sharpe Ratio"], 3),
                    "OOS MaxDD": round(res_fold.metrics["Max Drawdown"], 4),
                    "Trades": res_fold.metrics["Trade Count"],
                }
            )

        if not oos_returns_parts:
            raise RuntimeError("No out-of-sample test folds produced valid returns.")

        stitched_returns = pd.concat(oos_returns_parts).sort_index()
        stitched_returns = stitched_returns[~stitched_returns.index.duplicated(keep="first")]

        stitched_positions = pd.concat(oos_positions_parts).sort_index()
        stitched_positions = stitched_positions[~stitched_positions.index.duplicated(keep="first")]

        stitched_signals = pd.concat(oos_signals_parts).sort_index()
        stitched_signals = stitched_signals[~stitched_signals.index.duplicated(keep="first")]

        stitched_equity = self.config.initial_capital * (1.0 + stitched_returns).cumprod()
        metrics = compute_metrics(stitched_equity, stitched_returns, oos_trades)

        return BacktestResult(
            equity_curve=stitched_equity,
            daily_returns=stitched_returns,
            positions=stitched_positions,
            raw_signals=stitched_signals,
            trade_returns=oos_trades,
            metrics=metrics,
            fold_metrics=pd.DataFrame(fold_records),
        )


if __name__ == "__main__":
    dm = DataManager()
    universe = dm.load_universe(DEFAULT_UNIVERSE, start="2005-01-01")
    strategy = RSI2MeanReversionStrategy()
    config = BacktestConfig()

    wf = WalkForwardEngine(strategy=strategy, config=config, train_years=3, test_years=1)
    result = wf.run(universe, cash_returns=load_cash_returns(dm, start="2005-01-01"))

    print("=== Walk-Forward Out-of-Sample Metrics ===")
    for k, v in result.metrics.items():
        if isinstance(v, float) and ("CAGR" in k or "Drawdown" in k or "Win Rate" in k):
            print(f"  {k}: {v:.2%}")
        elif isinstance(v, float):
            print(f"  {k}: {v:.3f}")
        else:
            print(f"  {k}: {v}")
