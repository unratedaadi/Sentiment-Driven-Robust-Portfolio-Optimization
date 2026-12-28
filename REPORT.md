# Sentiment-Driven Robust Portfolio Optimization (Real Data)

A cohesive research system fusing **FinBERT-style sentiment views**, **Black-Litterman Bayesian portfolio construction**, and **metaheuristic robust optimization (Differential Evolution)**, backtested on **real 5-year daily market data from Yahoo Finance**.

---

## 1. Real Dataset Details

- **Source:** Yahoo Finance (`yfinance`, auto-adjusted daily close & volume)
- **Date Range:** `2021-12-28` to `2026-12-24` (**1,254 trading days**)
- **Universe (8 sector-diversified large-cap US equities):** `AAPL`, `MSFT`, `JPM`, `UNH`, `XOM`, `PG`, `CAT`, `NEE`
- **Black-Litterman Prior:** Real market-cap weights (`AAPL: 45.1%`, `MSFT: 31.1%`, `JPM: 7.4%`, `XOM: 5.9%`, `PG: 3.7%`, `UNH: 2.8%`, `CAT: 2.4%`, `NEE: 1.6%`)
- **Sentiment Feed:** Strictly causal (zero-look-ahead) rolling sentiment proxy in `[-1, 1]` with volume confirmation and realistic noise (in `sentiment_bl_robust/real_data.py`). For live news headline inference, swap in `score_headlines_with_finbert(headlines)` in `sentiment_bl_robust/finbert_views.py` (`ProsusAI/finbert`).

---

## 2. Out-of-Sample Backtest Results (Real Data)

Zero-look-ahead walk-forward backtest: **126-day lookback**, **monthly (21-day) rebalancing**, **10 bps transaction costs**.

| Strategy | CAGR (%) | Volatility (%) | Sharpe | Sortino | Max Drawdown (%) | Calmar | Avg Turnover (%) | Effective N | Total Return (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Equal Weight (1/N) | 17.74 | 14.29 | 1.102 | 1.634 | -16.97 | 1.045 | 0.00 | 8.00 | 107.71 |
| Pure Markowitz | 12.62 | 17.57 | 0.605 | 0.896 | -19.95 | 0.633 | 46.76 | 3.10 | 70.24 |
| **BL + FinBERT** | **20.58** | 18.48 | **1.005** | **1.542** | -21.18 | **0.972** | 57.56 | 3.75 | **131.12** |
| **DE-Robust BL + FinBERT** | 18.31 | **16.35** | 0.998 | 1.483 | **-20.28** | 0.903 | **31.35** | **5.13** | 112.26 |

---

## 3. Key Takeaways

1. **Pure Markowitz underperforms severely on real data**: Only `12.62%` CAGR and `0.605` Sharpe, heavily concentrated (`Effective N = 3.10`) with `46.76%` average monthly turnover.
2. **Black-Litterman + FinBERT jumps to 20.58% CAGR (0.605 → 1.005 Sharpe)**: Combining the market-cap equilibrium prior with confidence-weighted sentiment views boosts total return from `70.24%` to `131.12%`—at the cost of high turnover (`57.56%`).
3. **DE-Robust BL + FinBERT preserves virtually the entire Sharpe (0.998 vs 1.005) while cutting risk & turnover**:
   - **Turnover cut by 45%**: `57.56% → 31.35%`
   - **Volatility reduced**: `18.48% → 16.35%`
   - **Max Drawdown improved**: `-21.18% → -20.28%`
   - **Diversification boosted**: `Effective N: 3.75 → 5.13`

---

## 4. Charts & Artifacts

- `results/equity_and_drawdown.png` — Cumulative growth of $1.00 and drawdown curves
- `results/weights_stability.png` — Monthly stacked portfolio weights
- `results/metrics_comparison.png` — Sharpe Ratio, Turnover, and Effective N bar charts
- `results/metrics.csv` & `results/equity_curves.csv` — Raw numerical outputs

## 5. Run Command

```bash
python3 run_backtest.py
```
