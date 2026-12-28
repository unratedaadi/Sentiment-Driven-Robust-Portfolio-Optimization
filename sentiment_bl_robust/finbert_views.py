"""
FinBERT sentiment -> Black-Litterman views adapter.

Includes an optional live FinBERT scorer hook (uses ProsusAI/finbert if `transformers`
and `torch` are installed), plus the mathematical mapping from sentiment scores
and confidence levels into Black-Litterman (P, Q, Omega) matrices.
"""

from __future__ import annotations

import numpy as np


def score_headlines_with_finbert(headlines: list[str]) -> list[dict[str, float]]:
    """
    Optional live inference hook using ProsusAI/finbert.
    Returns list of dicts with keys: p_pos, p_neg, p_neu, score, confidence.
    Raises ImportError if transformers/torch are not installed.
    """
    from transformers import pipeline  # type: ignore

    clf = pipeline(
        "sentiment-analysis",
        model="ProsusAI/finbert",
        top_k=None,
    )
    outputs = clf(headlines)
    results = []
    for out in outputs:
        probs = {item["label"].lower(): float(item["score"]) for item in out}
        p_pos = probs.get("positive", 0.0)
        p_neg = probs.get("negative", 0.0)
        p_neu = probs.get("neutral", 0.0)
        results.append(
            {
                "p_pos": p_pos,
                "p_neg": p_neg,
                "p_neu": p_neu,
                "score": p_pos - p_neg,
                "confidence": max(p_pos, p_neg, p_neu),
            }
        )
    return results


def sentiment_to_bl_views(
    sentiment_vec: np.ndarray,
    confidence_vec: np.ndarray,
    equilibrium_mu: np.ndarray,
    cov: np.ndarray,
    tau: float = 0.05,
    max_tilt: float = 0.08,
    min_abs_score: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert FinBERT sentiment scores into absolute Black-Litterman views.

    For each asset i with |sentiment_i| >= min_abs_score:
        Q_i = pi_i + max_tilt * sentiment_i * confidence_i
        P_i = e_i (absolute view on asset i)
        Omega_ii = (tau * sigma_i^2) * ((1 - confidence_i) / confidence_i)

    Higher confidence -> smaller Omega_ii -> BL posterior trusts FinBERT more.
    Lower confidence -> larger Omega_ii -> BL posterior shrinks back toward equilibrium.
    """
    n_assets = len(equilibrium_mu)
    active = np.where(np.abs(sentiment_vec) >= min_abs_score)[0]

    if len(active) == 0:
        # Degenerate empty view set
        return np.zeros((0, n_assets)), np.zeros(0), np.zeros((0, 0))

    k = len(active)
    P = np.zeros((k, n_assets))
    Q = np.zeros(k)
    omega_diag = np.zeros(k)

    for row, i in enumerate(active):
        conf = float(np.clip(confidence_vec[i], 0.10, 0.95))
        P[row, i] = 1.0
        Q[row] = equilibrium_mu[i] + max_tilt * sentiment_vec[i] * conf
        # Idzorek-inspired uncertainty scaling
        var_i = max(float(cov[i, i]), 1e-6)
        omega_diag[row] = (tau * var_i) * ((1.0 - conf) / conf)

    Omega = np.diag(omega_diag)
    return P, Q, Omega


def black_litterman_posterior(
    mkt_weights: np.ndarray,
    cov: np.ndarray,
    sentiment_vec: np.ndarray,
    confidence_vec: np.ndarray,
    risk_aversion: float = 2.5,
    tau: float = 0.05,
    max_tilt: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Black-Litterman posterior expected returns and covariance.

    Returns:
        mu_bl: (N,) posterior annualized expected return vector
        cov_bl: (N, N) posterior annualized covariance matrix
        pi: (N,) implied equilibrium expected returns
    """
    pi = risk_aversion * (cov @ mkt_weights)
    P, Q, Omega = sentiment_to_bl_views(
        sentiment_vec=sentiment_vec,
        confidence_vec=confidence_vec,
        equilibrium_mu=pi,
        cov=cov,
        tau=tau,
        max_tilt=max_tilt,
    )

    if P.shape[0] == 0:
        return pi.copy(), cov.copy(), pi.copy()

    tau_cov = tau * cov
    tau_cov_inv = np.linalg.inv(tau_cov)
    omega_inv = np.linalg.inv(Omega)

    M = tau_cov_inv + P.T @ omega_inv @ P
    M_inv = np.linalg.inv(M)

    mu_bl = M_inv @ (tau_cov_inv @ pi + P.T @ omega_inv @ Q)
    cov_bl = cov + M_inv
    return mu_bl, cov_bl, pi
