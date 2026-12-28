"""
Main entry point: runs the Sentiment-Driven Robust Optimization backtest,
exports CSVs, generates publication-quality charts, and prints the summary table.
"""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sentiment_bl_robust.backtest import run_walk_forward_backtest
from sentiment_bl_robust.real_data import fetch_real_market_data


COLORS = {
    "Equal Weight (1/N)": "#7f8c8d",
    "Pure Markowitz": "#e74c3c",
    "BL + FinBERT": "#2980b9",
    "DE-Robust BL + FinBERT": "#27ae60",
}


def plot_equity_and_drawdown(equity_df: pd.DataFrame, out_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    fig.patch.set_facecolor("white")

    for col in equity_df.columns:
        lw = 2.6 if col == "DE-Robust BL + FinBERT" else 1.8
        ls = "--" if col == "Equal Weight (1/N)" else "-"
        ax1.plot(equity_df.index, equity_df[col], label=col, color=COLORS[col], lw=lw, linestyle=ls)

        cum = equity_df[col]
        dd = (cum / cum.cummax() - 1.0) * 100
        ax2.plot(dd.index, dd, color=COLORS[col], lw=lw * 0.85, linestyle=ls)
        if col == "DE-Robust BL + FinBERT":
            ax2.fill_between(dd.index, dd, 0, color=COLORS[col], alpha=0.10)

    ax1.set_title(
        "Out-of-Sample Cumulative Returns: Markowitz → Black-Litterman + FinBERT → DE-Robust",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax1.set_ylabel("Growth of $1.00", fontsize=11)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)
    ax1.grid(True, alpha=0.25)

    ax2.set_ylabel("Drawdown (%)", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_weights_comparison(weights_dfs: dict[str, pd.DataFrame], out_path: str) -> None:
    targets = ["Pure Markowitz", "BL + FinBERT", "DE-Robust BL + FinBERT"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.5), sharex=True, sharey=True)
    fig.patch.set_facecolor("white")

    cmap = plt.get_cmap("tab10")
    for ax, name in zip(axes, targets):
        wdf = weights_dfs[name]
        # Downsample monthly for crisp stacked area
        wdf_m = wdf.resample("ME").last()
        ax.stackplot(
            wdf_m.index,
            [wdf_m[c].values * 100 for c in wdf_m.columns],
            labels=wdf_m.columns,
            colors=[cmap(i) for i in range(len(wdf_m.columns))],
            alpha=0.85,
        )
        ax.set_title(f"Allocation Stability — {name}", fontsize=11, fontweight="bold", loc="left")
        ax.set_ylabel("Weight (%)")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.2)

    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.32), ncol=8, fontsize=8.5, frameon=False)
    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_bar(metrics_df: pd.DataFrame, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    fig.patch.set_facecolor("white")

    panels = [
        ("Sharpe", "Sharpe Ratio (higher is better)"),
        ("Avg Turnover (%)", "Avg Rebalance Turnover (%) (lower is better)"),
        ("Effective N", "Effective N Assets (higher = more diversified)"),
    ]
    labels = list(metrics_df.index)
    colors = [COLORS[l] for l in labels]

    for ax, (col, title) in zip(axes, panels):
        vals = metrics_df[col].values
        bars = ax.bar(range(len(labels)), vals, color=colors, width=0.62, edgecolor="white")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(abs(vals)) * 0.02,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    os.makedirs("results", exist_ok=True)
    print("Fetching real 5-year daily market data from Yahoo Finance...")
    returns, sentiment, confidence, mkt_weights = fetch_real_market_data(period="5y", seed=42)
    print(f"Loaded {len(returns)} trading days ({returns.index[0].date()} to {returns.index[-1].date()}) for {list(returns.columns)}")
    print("Market-cap prior weights:", mkt_weights.round(3).to_dict())

    print("Running walk-forward out-of-sample backtest (monthly rebalance, 10 bps TC)...")
    res = run_walk_forward_backtest(
        returns=returns,
        sentiment=sentiment,
        confidence=confidence,
        mkt_weights=mkt_weights,
        lookback=126,
        rebalance_every=21,
        tc_bps=10.0,
        risk_aversion=2.5,
    )

    metrics_df = res["metrics"]
    print("\n=== OUT-OF-SAMPLE BACKTEST RESULTS ===")
    print(metrics_df.to_string())

    metrics_df.to_csv("results/metrics.csv")
    res["equity"].to_csv("results/equity_curves.csv")

    plot_equity_and_drawdown(res["equity"], "results/equity_and_drawdown.png")
    plot_weights_comparison(res["weights"], "results/weights_stability.png")
    plot_metrics_bar(metrics_df, "results/metrics_comparison.png")
    print("\nSaved CSVs and charts to ./results/")


if __name__ == "__main__":
    main()
