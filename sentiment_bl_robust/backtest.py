"""
Walk-forward out-of-sample backtest engine comparing:
1. Equal Weight (1/N baseline)
2. Pure Markowitz (Sample MVO)
3. Black-Litterman + FinBERT (MVO on BL posterior)
4. DE-Robust BL + FinBERT (Differential Evolution robust optimizer)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .finbert_views import black_litterman_posterior
from .optimizers import optimize_bl_mvo, optimize_markowitz, optimize_robust_de_bl


def compute_metrics(
    daily_returns: pd.Series,
    turnover_series: pd.Series,
    weights_df: pd.DataFrame,
    rf: float = 0.02,
) -> dict[str, float]:
    """Compute annualized performance & risk metrics."""
    ann_factor = 252.0
    r = daily_returns.dropna()
    cum = (1.0 + r).cumprod()
    n_years = len(r) / ann_factor

    cagr = float(cum.iloc[-1] ** (1.0 / n_years) - 1.0)
    ann_vol = float(r.std() * np.sqrt(ann_factor))
    sharpe = float((cagr - rf) / (ann_vol + 1e-12))

    downside = r[r < 0.0]
    down_vol = float(downside.std() * np.sqrt(ann_factor)) if len(downside) > 0 else 1e-12
    sortino = float((cagr - rf) / (down_vol + 1e-12))

    running_max = cum.cummax()
    dd = cum / running_max - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / (abs(max_dd) + 1e-12))

    avg_turnover = float(turnover_series.mean()) if len(turnover_series) > 0 else 0.0
    # Effective N (inverse Herfindahl index) measures diversification
    eff_n = float((1.0 / (weights_df**2).sum(axis=1)).mean())

    return {
        "CAGR (%)": round(cagr * 100, 2),
        "Volatility (%)": round(ann_vol * 100, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "Max Drawdown (%)": round(max_dd * 100, 2),
        "Calmar": round(calmar, 3),
        "Avg Turnover (%)": round(avg_turnover * 100, 2),
        "Effective N": round(eff_n, 2),
        "Total Return (%)": round((cum.iloc[-1] - 1.0) * 100, 2),
    }


def run_walk_forward_backtest(
    returns: pd.DataFrame,
    sentiment: pd.DataFrame,
    confidence: pd.DataFrame,
    mkt_weights: pd.Series,
    lookback: int = 126,
    rebalance_every: int = 21,
    tc_bps: float = 10.0,
    risk_aversion: float = 2.5,
) -> dict:
    """
    Runs a zero-look-ahead rolling walk-forward backtest.
    """
    tickers = list(returns.columns)
    n_assets = len(tickers)
    n_days = len(returns)
    mkt_w = mkt_weights.values
    tc_rate = tc_bps / 10000.0

    strategies = [
        "Equal Weight (1/N)",
        "Pure Markowitz",
        "BL + FinBERT",
        "DE-Robust BL + FinBERT",
    ]

    daily_rets = {s: [] for s in strategies}
    dates_out = []
    weights_hist = {s: [] for s in strategies}
    turnover_hist = {s: [] for s in strategies}

    curr_w = {s: np.ones(n_assets) / n_assets for s in strategies}

    for t in range(lookback, n_days):
        # Rebalance on schedule using ONLY data up to t-1
        if (t - lookback) % rebalance_every == 0:
            hist_ret = returns.iloc[t - lookback : t]
            mu_sample = hist_ret.mean().values * 252.0
            cov_sample = hist_ret.cov().values * 252.0 + 1e-5 * np.eye(n_assets)

            # Trailing 5-day average FinBERT sentiment up to t-1
            sent_vec = sentiment.iloc[max(0, t - 5) : t].mean().values
            conf_vec = confidence.iloc[max(0, t - 5) : t].mean().values

            mu_bl, cov_bl, _ = black_litterman_posterior(
                mkt_weights=mkt_w,
                cov=cov_sample,
                sentiment_vec=sent_vec,
                confidence_vec=conf_vec,
                risk_aversion=risk_aversion,
                tau=0.05,
                max_tilt=0.08,
            )

            new_w = {
                "Equal Weight (1/N)": np.ones(n_assets) / n_assets,
                "Pure Markowitz": optimize_markowitz(
                    mu_sample, cov_sample, risk_aversion=risk_aversion
                ),
                "BL + FinBERT": optimize_bl_mvo(
                    mu_bl, cov_bl, risk_aversion=risk_aversion
                ),
                "DE-Robust BL + FinBERT": optimize_robust_de_bl(
                    mu_bl,
                    cov_bl,
                    prev_weights=curr_w["DE-Robust BL + FinBERT"],
                    risk_aversion=risk_aversion,
                    seed=42 + t,
                ),
            }

            for s in strategies:
                to = float(np.sum(np.abs(new_w[s] - curr_w[s])))
                turnover_hist[s].append(to)
                # Transaction cost applied on rebalance day
                tc_cost = to * tc_rate
                day_r = float(new_w[s] @ returns.iloc[t].values) - tc_cost
                daily_rets[s].append(day_r)
                curr_w[s] = new_w[s]
        else:
            for s in strategies:
                day_r = float(curr_w[s] @ returns.iloc[t].values)
                daily_rets[s].append(day_r)

        dates_out.append(returns.index[t])
        for s in strategies:
            weights_hist[s].append(curr_w[s].copy())

    returns_df = pd.DataFrame(daily_rets, index=dates_out)
    equity_df = (1.0 + returns_df).cumprod()
    weights_dfs = {
        s: pd.DataFrame(weights_hist[s], index=dates_out, columns=tickers)
        for s in strategies
    }

    metrics = {}
    for s in strategies:
        metrics[s] = compute_metrics(
            returns_df[s],
            pd.Series(turnover_hist[s]),
            weights_dfs[s],
        )
    metrics_df = pd.DataFrame(metrics).T

    return {
        "returns": returns_df,
        "equity": equity_df,
        "weights": weights_dfs,
        "metrics": metrics_df,
        "turnovers": turnover_hist,
    }
