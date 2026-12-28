# Sentiment-Driven Robust Portfolio Optimization

A quantitative finance research system that fuses **FinBERT sentiment views**, **Black-Litterman Bayesian portfolio construction**, and **Differential Evolution (DE) robust optimization**—backtested out-of-sample on **real 5-year daily market data** from Yahoo Finance.

---

## Why This Project?

Instead of keeping NLP sentiment scoring and portfolio optimization as separate demos, this project combines them into a single cohesive pipeline:

```
Market-Cap Prior (Π = δΣw_mkt)     FinBERT Sentiment (score, confidence)
              │                                    │
              │                                    ▼
              │                          View Matrices (P, Q, Ω)
              │                          Ω_ii ∝ (1 - conf) / conf
              ▼                                    │
              └──────────► Black-Litterman ◄───────┘
                           Posterior (μ_BL, Σ_BL)
                                    │
                 ┌──────────────────┴──────────────────┐
                 ▼                                     ▼
        Standard MVO                          DE-Robust Optimizer
    (BL + FinBERT baseline)         (Ellipsoidal uncertainty + L2 + L1 TC)
```

---

## Out-of-Sample Backtest Results (Real Data)

- **Source:** Yahoo Finance (`yfinance`, auto-adjusted daily close & volume)
- **Period:** `2021-12-28` to `2026-12-24` (1,254 trading days)
- **Universe:** `AAPL`, `MSFT`, `JPM`, `UNH`, `XOM`, `PG`, `CAT`, `NEE`
- **Setup:** 126-day rolling lookback, monthly (21-day) rebalancing, 10 bps transaction costs

| Strategy | CAGR (%) | Volatility (%) | Sharpe | Sortino | Max Drawdown (%) | Avg Turnover (%) | Effective N | Total Return (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal Weight (1/N) | 17.74 | 14.29 | 1.102 | 1.634 | -16.97 | 0.00 | 8.00 | 107.71 |
| Pure Markowitz | 12.62 | 17.57 | 0.605 | 0.896 | -19.95 | 46.76 | 3.10 | 70.24 |
| **BL + FinBERT** | **20.58** | 18.48 | **1.005** | **1.542** | -21.18 | 57.56 | 3.75 | **131.12** |
| **DE-Robust BL + FinBERT** | 18.31 | **16.35** | 0.998 | 1.483 | **-20.28** | **31.35** | **5.13** | 112.26 |

### Key Takeaways
- **Pure Markowitz** suffers from noisy sample means (`12.62%` CAGR, `0.605` Sharpe, concentrated `Effective N = 3.10`).
- **BL + FinBERT** boosts CAGR to **`20.58%`** and Sharpe to **`1.005`**, but increases monthly turnover to `57.56%`.
- **DE-Robust BL + FinBERT** preserves virtually the same Sharpe (`0.998`) while cutting turnover by **45%** (`57.56% → 31.35%`), lowering volatility (`18.48% → 16.35%`), and improving diversification (`Effective N: 3.75 → 5.13`).

---

## Charts

![Cumulative Returns and Drawdown](results/equity_and_drawdown.png)

- `results/equity_and_drawdown.png` — Growth of $1.00 and drawdowns
- `results/weights_stability.png` — Stacked portfolio weight allocations over time
- `results/metrics_comparison.png` — Sharpe, Turnover, and Effective N comparison

---

## Repository Structure

```
.
├── run_backtest.py                      # One-command runner
├── sentiment_bl_robust/
│   ├── real_data.py                     # Yahoo Finance loader + causal sentiment proxy
│   ├── data_generator.py                # Synthetic regime-switching benchmark data
│   ├── finbert_views.py                 # Sentiment -> BL (P, Q, Ω) + live FinBERT hook
│   ├── optimizers.py                    # Markowitz, BL MVO, and DE-Robust optimizers
│   └── backtest.py                      # Zero-look-ahead walk-forward backtest engine
├── results/                             # Generated CSVs and PNG charts
├── REPORT.md                            # Detailed research report
└── README.md
```

---

## Quickstart

```bash
pip install numpy pandas scipy matplotlib yfinance
python3 run_backtest.py
```

### Using Live FinBERT Headlines
To score real news headlines with `ProsusAI/finbert` instead of the causal market sentiment proxy:

```bash
pip install transformers torch
```

Then call `score_headlines_with_finbert(headlines)` from `sentiment_bl_robust/finbert_views.py`.
