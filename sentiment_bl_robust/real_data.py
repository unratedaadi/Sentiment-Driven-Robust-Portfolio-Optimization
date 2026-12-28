"""
Real historical market data loader via Yahoo Finance (yfinance).

Downloads 5 years of daily adjusted close prices and volumes for 8 sector-diversified
large-cap US equities, fetches real market-cap weights for the Black-Litterman prior,
and constructs a causal (zero-look-ahead) FinBERT-style sentiment proxy in [-1, 1]
with confidence in [0.35, 0.95].

For live headline scoring with ProsusAI/finbert, pass real news headlines to
`sentiment_bl_robust.finbert_views.score_headlines_with_finbert`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = ["AAPL", "MSFT", "JPM", "UNH", "XOM", "PG", "CAT", "NEE"]


def fetch_real_market_data(
    tickers: list[str] | None = None,
    period: str = "5y",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Returns:
        returns: (T, N) real daily simple returns from Yahoo Finance
        sentiment_scores: (T, N) causal sentiment proxy in [-1, 1]
        sentiment_conf: (T, N) confidence in [0.35, 0.95]
        mkt_weights: (N,) real market-cap weights summing to 1
    """
    tickers = tickers or TICKERS
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)

    close = raw["Close"][tickers].dropna(how="all").ffill().dropna()
    volume = raw["Volume"][tickers].reindex(close.index).ffill().fillna(1.0)
    returns = close.pct_change().dropna()
    volume = volume.reindex(returns.index)

    # Fetch real market caps for Black-Litterman equilibrium weights
    caps = {}
    for t in tickers:
        try:
            info = yf.Ticker(t).fast_info
            cap = getattr(info, "market_cap", None)
            caps[t] = float(cap) if cap and cap > 0 else 1.0
        except Exception:
            caps[t] = 1.0
    mkt_weights = pd.Series(caps, name="mkt_weight")
    mkt_weights = mkt_weights / mkt_weights.sum()

    # Build a strictly causal (zero-look-ahead) FinBERT-style sentiment proxy
    # combining 10-day vs 42-day trend, volume confirmation, and mild noise
    rng = np.random.default_rng(seed)
    fast_mom = returns.rolling(10).mean()
    slow_mom = returns.rolling(42).mean()
    vol_ratio = (volume.rolling(10).mean() / (volume.rolling(42).mean() + 1e-8)).clip(0.5, 2.0)

    raw_sig = (fast_mom - 0.5 * slow_mom) * np.sqrt(vol_ratio)
    # Cross-sectional z-score per day, strictly using past/current data
    cs_mean = raw_sig.mean(axis=1)
    cs_std = raw_sig.std(axis=1).replace(0, np.nan)
    z_sig = raw_sig.sub(cs_mean, axis=0).div(cs_std, axis=0).fillna(0.0)

    # Add realistic sentiment noise
    noise = rng.normal(0.0, 0.35, size=z_sig.shape)
    sentiment_df = pd.DataFrame(
        np.tanh(0.65 * (z_sig.values + noise)),
        index=returns.index,
        columns=tickers,
    ).ewm(span=5, adjust=False).mean().clip(-1.0, 1.0)

    conf_arr = 0.45 + 0.45 * np.abs(sentiment_df.values) + rng.normal(0.0, 0.05, size=sentiment_df.shape)
    conf_df = pd.DataFrame(
        np.clip(conf_arr, 0.35, 0.95),
        index=returns.index,
        columns=tickers,
    )

    return returns, sentiment_df, conf_df, mkt_weights
