"""
Three portfolio optimizers compared in the backtest:
1. Pure Markowitz (sample Mean-Variance Optimization)
2. Black-Litterman + FinBERT (standard MVO on BL posterior)
3. Robust Metaheuristic BL + FinBERT (Differential Evolution with worst-case
   ellipsoidal return uncertainty, turnover penalty, and L2 diversification)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import differential_evolution, minimize


def _normalize_weights(w: np.ndarray, max_weight: float = 0.35) -> np.ndarray:
    """Project raw non-negative vector onto long-only simplex with cap."""
    w = np.clip(w, 0.0, None)
    s = w.sum()
    if s <= 1e-12:
        return np.ones_like(w) / len(w)
    w = w / s
    # Iterative cap redistribution
    for _ in range(10):
        over = w > max_weight
        if not np.any(over):
            break
        excess = np.sum(w[over] - max_weight)
        w[over] = max_weight
        under = ~over
        if np.sum(w[under]) <= 1e-12:
            w[under] = excess / np.sum(under)
        else:
            w[under] += excess * (w[under] / np.sum(w[under]))
    return w / w.sum()


def optimize_markowitz(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_aversion: float = 2.5,
    max_weight: float = 0.35,
) -> np.ndarray:
    """Pure Markowitz Mean-Variance: maximize w^T mu - (delta/2) w^T Sigma w."""
    n = len(mu)
    w0 = np.ones(n) / n

    def obj(w: np.ndarray) -> float:
        return float(0.5 * risk_aversion * (w @ cov @ w) - (w @ mu))

    bounds = [(0.0, max_weight)] * n
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
    if not res.success:
        return w0
    return _normalize_weights(res.x, max_weight=max_weight)


def optimize_bl_mvo(
    mu_bl: np.ndarray,
    cov_bl: np.ndarray,
    risk_aversion: float = 2.5,
    max_weight: float = 0.35,
) -> np.ndarray:
    """Black-Litterman + FinBERT with standard MVO."""
    return optimize_markowitz(mu_bl, cov_bl, risk_aversion=risk_aversion, max_weight=max_weight)


def optimize_robust_de_bl(
    mu_bl: np.ndarray,
    cov_bl: np.ndarray,
    prev_weights: np.ndarray,
    risk_aversion: float = 2.5,
    kappa: float = 0.15,
    l2_penalty: float = 0.03,
    turnover_penalty: float = 0.005,
    max_weight: float = 0.35,
    seed: int = 42,
) -> np.ndarray:
    """
    Metaheuristic (Differential Evolution) Robust Optimizer on Black-Litterman posterior.

    Minimizes the robust worst-case mean-variance objective:
        J(w) = (delta/2) * w^T Sigma_BL w
               - w^T mu_BL
               + kappa * sqrt(w^T Sigma_BL w)     # Ellipsoidal uncertainty on FinBERT views
               + l2_penalty * ||w||_2^2           # Diversification / concentration penalty
               + turnover_penalty * ||w - w_prev||_1
    """
    n = len(mu_bl)

    def objective(raw: np.ndarray) -> float:
        w = _normalize_weights(raw, max_weight=max_weight)
        var = float(w @ cov_bl @ w)
        vol = np.sqrt(max(var, 1e-12))
        exp_ret = float(w @ mu_bl)
        # Ellipsoidal worst-case return adjustment protects against noisy sentiment spikes
        worst_case_penalty = kappa * vol
        l2_reg = l2_penalty * float(np.sum(w**2))
        turnover = turnover_penalty * float(np.sum(np.abs(w - prev_weights)))
        return 0.5 * risk_aversion * var - exp_ret + worst_case_penalty + l2_reg + turnover

    bounds = [(0.0, 1.0)] * n
    res = differential_evolution(
        objective,
        bounds=bounds,
        strategy="best1bin",
        maxiter=60,
        popsize=10,
        tol=1e-4,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=seed,
        polish=False,
    )
    return _normalize_weights(res.x, max_weight=max_weight)
