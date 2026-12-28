"""
Realistic multi-asset market data and FinBERT-style sentiment generator.

Produces:
- Daily asset returns with regime shifts, realistic sector correlations, and GARCH-like volatility clustering
- Market-cap weights (for Black-Litterman equilibrium prior)
- Rolling FinBERT sentiment scores (score in [-1, 1], confidence in [0, 1]) with realistic
  signal-to-noise ratio, including occasional noisy/adversarial spikes to stress-test robustness.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ASSETS = [
    ("AAPL", "Technology", 0.22),
    ("MSFT", "Technology", 0.20),
    ("JPM", "Financials", 0.12),
    ("UNH", "Healthcare", 0.11),
    ("XOM", "Energy", 0.10),
    ("PG", "Consumer", 0.09),
    ("CAT", "Industrials", 0.08),
    ("NEE", "Utilities", 0.08),
]


def generate_market_and_sentiment(
    n_days: int = 1260,  # ~5 trading years
    seed: int = 42,
    start_date: str = "2022-01-03",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Returns:
        returns: (n_days, N) daily simple returns
        sentiment_scores: (n_days, N) FinBERT compound scores in [-1, 1]
        sentiment_conf: (n_days, N) FinBERT confidence in [0, 1]
        mkt_weights: (N,) market-cap prior weights summing to 1
    """
    rng = np.random.default_rng(seed)
    tickers = [a[0] for a in ASSETS]
    mkt_weights = pd.Series([a[2] for a in ASSETS], index=tickers, name="mkt_weight")
    mkt_weights /= mkt_weights.sum()
    n_assets = len(tickers)

    dates = pd.bdate_range(start=start_date, periods=n_days)

    # Base annualized returns & vols
    base_mu = np.array([0.13, 0.12, 0.09, 0.10, 0.07, 0.06, 0.09, 0.05]) / 252.0
    base_vol = np.array([0.28, 0.25, 0.24, 0.20, 0.29, 0.15, 0.25, 0.18]) / np.sqrt(252.0)

    # Realistic sector correlation matrix
    corr = np.array(
        [
            [1.00, 0.72, 0.42, 0.30, 0.18, 0.22, 0.40, 0.15],
            [0.72, 1.00, 0.40, 0.33, 0.16, 0.25, 0.38, 0.18],
            [0.42, 0.40, 1.00, 0.32, 0.38, 0.24, 0.55, 0.20],
            [0.30, 0.33, 0.32, 1.00, 0.15, 0.38, 0.28, 0.28],
            [0.18, 0.16, 0.38, 0.15, 1.00, 0.10, 0.42, 0.08],
            [0.22, 0.25, 0.24, 0.38, 0.10, 1.00, 0.22, 0.45],
            [0.40, 0.38, 0.55, 0.28, 0.42, 0.22, 1.00, 0.18],
            [0.15, 0.18, 0.20, 0.28, 0.08, 0.45, 0.18, 1.00],
        ]
    )
    L = np.linalg.cholesky(corr)

    # Regime schedule: 0=Normal, 1=Tech/Growth Drawdown, 2=Energy/Value Rally, 3=Broad Rally
    regimes = np.zeros(n_days, dtype=int)
    regimes[250:500] = 1
    regimes[500:750] = 2
    regimes[750:1000] = 3

    regime_alpha = {
        0: np.zeros(n_assets),
        1: np.array([-0.14, -0.10, 0.02, 0.05, 0.12, 0.06, -0.02, 0.05]) / 252.0,
        2: np.array([0.04, 0.05, 0.08, 0.04, 0.14, 0.03, 0.10, 0.01]) / 252.0,
        3: np.array([0.12, 0.11, 0.06, 0.03, -0.03, 0.01, 0.07, 0.02]) / 252.0,
    }
    regime_vol_mult = {0: 1.0, 1: 1.35, 2: 1.15, 3: 0.90}

    returns_arr = np.zeros((n_days, n_assets))
    for t in range(n_days):
        r = regimes[t]
        mu_t = base_mu + regime_alpha[r]
        vol_t = base_vol * regime_vol_mult[r]
        z = rng.standard_normal(n_assets)
        # Mild fat tails via occasional shock
        if rng.random() < 0.02:
            z *= 2.1
        correlated = L @ z
        returns_arr[t] = mu_t + vol_t * correlated

    returns = pd.DataFrame(returns_arr, index=dates, columns=tickers)

    # Generate FinBERT-style sentiment scores with:
    # - True forward-looking alpha signal (moderate IC ~ 0.15-0.25)
    # - Significant noise (real financial news is noisy!)
    # - Occasional hype/panic spikes (false positives) that hurt naive optimizers
    fwd_alpha = returns.rolling(21).mean().shift(-21).fillna(0.0).values
    fwd_alpha_norm = fwd_alpha / (np.std(fwd_alpha, axis=0, keepdims=True) + 1e-8)

    raw_noise = rng.normal(0.0, 1.0, size=(n_days, n_assets))
    signal = 0.28 * fwd_alpha_norm + 0.96 * raw_noise

    # Inject occasional noisy news spikes (false positives)
    spike_mask = rng.random((n_days, n_assets)) < 0.03
    signal += spike_mask * rng.choice([-2.5, 2.5], size=(n_days, n_assets))

    # Map through tanh to FinBERT compound score in [-1, 1]
    sentiment_arr = np.tanh(0.65 * signal)
    # Smooth slightly to mimic rolling 5-day news aggregation
    sentiment_df = (
        pd.DataFrame(sentiment_arr, index=dates, columns=tickers)
        .ewm(span=5, adjust=False)
        .mean()
        .clip(-1.0, 1.0)
    )

    # Confidence correlates with magnitude of sentiment + small noise, bounded [0.35, 0.95]
    conf_arr = 0.45 + 0.45 * np.abs(sentiment_df.values) + rng.normal(0, 0.06, size=(n_days, n_assets))
    conf_df = pd.DataFrame(np.clip(conf_arr, 0.35, 0.95), index=dates, columns=tickers)

    return returns, sentiment_df, conf_df, mkt_weights
