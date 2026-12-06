"""Exploratory Data Analysis for LSTM Dynamic Multi-Asset Allocation.

Analyzes price trends, returns, drawdowns, rolling volatility, and cross-asset correlations
across key historical market regimes (2008 GFC, 2020 COVID, 2022 Inflation/Rate Hikes).
Saves figures and summary statistics to artifacts/eda/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "market_data.csv"
EDA_DIR = ROOT / "artifacts" / "eda"

ASSETS = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY"]
INDICATORS = ["VIX", "IRX"]

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # Standardize date column
    date_col = "Date" if "Date" in df.columns else "date"
    df["date"] = pd.to_datetime(df[date_col])
    df = df.sort_values("date").reset_index(drop=True)
    return df

def run_eda():
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    print(f"Loaded {len(df)} rows from {df['date'].iloc[0].date()} to {df['date'].iloc[-1].date()}")
    
    # Check missing values
    missing = df[ASSETS + INDICATORS].isnull().sum()
    print("Missing values per column:\n", missing)
    missing_irx_dates = df[df["IRX"].isnull()]["date"].dt.strftime("%Y-%m-%d").tolist()
    print(f"Missing IRX dates ({len(missing_irx_dates)}): {missing_irx_dates}")

    # Compute daily log returns and simple returns
    daily_returns = df[ASSETS].pct_change().dropna()
    daily_returns["date"] = df.loc[daily_returns.index, "date"]

    # 1. Cumulative normalized growth (start at $10,000)
    plt.figure(figsize=(12, 6))
    for asset in ASSETS:
        cum_val = 10000.0 * (df[asset] / df[asset].iloc[0])
        plt.plot(df["date"], cum_val, label=asset, lw=1.5)
    plt.yscale("log")
    plt.title("Asset Growth from Initial $10,000 (Log Scale, 2005–2023)", fontsize=14, fontweight="bold")
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Portfolio Value ($)", fontsize=12)
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend(loc="upper left", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "cumulative_growth.png", dpi=300)
    plt.close()

    # 2. Maximum Drawdown Series
    plt.figure(figsize=(12, 6))
    for asset in ASSETS:
        roll_max = df[asset].cummax()
        dd = (df[asset] - roll_max) / roll_max
        plt.plot(df["date"], dd * 100, label=asset, lw=1.2)
    plt.title("Historical Drawdown Dynamics (% from Peak)", fontsize=14, fontweight="bold")
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Drawdown (%)", fontsize=12)
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(loc="lower left", framealpha=0.9, ncol=2)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "historical_drawdowns.png", dpi=300)
    plt.close()

    # 3. Rolling 60-day Annualized Realized Volatility vs VIX
    plt.figure(figsize=(12, 6))
    roll_vol_spy = (df["SPY"].pct_change().rolling(60).std() * np.sqrt(252)) * 100
    roll_vol_tlt = (df["TLT"].pct_change().rolling(60).std() * np.sqrt(252)) * 100
    roll_vol_gld = (df["GLD"].pct_change().rolling(60).std() * np.sqrt(252)) * 100
    plt.plot(df["date"], roll_vol_spy, label="SPY 60d Vol (%)", color="navy", lw=1.2)
    plt.plot(df["date"], roll_vol_tlt, label="TLT 60d Vol (%)", color="crimson", lw=1.2)
    plt.plot(df["date"], roll_vol_gld, label="GLD 60d Vol (%)", color="gold", lw=1.2)
    plt.plot(df["date"], df["VIX"], label="VIX Index", color="gray", alpha=0.6, ls=":", lw=1.0)
    plt.title("Rolling 60-Day Realized Volatility vs CBOE VIX Index", fontsize=14, fontweight="bold")
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Annualized Volatility / Index", fontsize=12)
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "rolling_volatility_vix.png", dpi=300)
    plt.close()

    # 4. Correlation Heatmaps: Full History vs Stress Regimes
    regimes = {
        "Full History (2005-2023)": (df["date"] >= "2005-01-01") & (df["date"] <= "2023-12-31"),
        "2008 Global Financial Crisis": (df["date"] >= "2008-01-01") & (df["date"] <= "2009-06-30"),
        "2020 COVID Crash & Recovery": (df["date"] >= "2020-01-01") & (df["date"] <= "2020-12-31"),
        "2022 Inflation & Rate Hike Bear Market": (df["date"] >= "2022-01-01") & (df["date"] <= "2022-12-31"),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    for idx, (title, mask) in enumerate(regimes.items()):
        sub_returns = df.loc[mask, ASSETS].pct_change().dropna()
        corr = sub_returns.corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-0.8, vmax=1.0, ax=axes[idx], cbar=(idx==1 or idx==3))
        axes[idx].set_title(title, fontsize=12, fontweight="bold")

    plt.suptitle("Cross-Asset Return Correlations Across Market Regimes", fontsize=16, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "regime_correlation_matrices.png", dpi=300)
    plt.close()

    # 5. IRX Yield and Rate Hike Cycle Visualization
    plt.figure(figsize=(12, 5))
    clean_irx = df["IRX"].ffill()
    plt.plot(df["date"], clean_irx, color="purple", lw=1.5, label="13-Week T-Bill Yield (IRX %)")
    plt.axvspan(pd.to_datetime("2022-01-01"), pd.to_datetime("2022-12-31"), color="red", alpha=0.15, label="2022 Fed Rate Hikes")
    plt.title("Macro Rate Indicator: 13-Week T-Bill Yield (IRX) Over Time", fontsize=14, fontweight="bold")
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Yield (%)", fontsize=12)
    plt.grid(True, ls="--", alpha=0.5)
    plt.legend(loc="upper left", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "irx_yield_dynamics.png", dpi=300)
    plt.close()

    # 6. Summary Statistics Table
    stats = []
    for asset in ASSETS:
        r = df[asset].pct_change().dropna()
        cum_ret = (df[asset].iloc[-1] / df[asset].iloc[0]) - 1.0
        n_years = len(df) / 252.0
        cagr = (1.0 + cum_ret) ** (1.0 / n_years) - 1.0
        ann_vol = r.std() * np.sqrt(252)
        sharpe = cagr / ann_vol if ann_vol > 0 else 0.0
        roll_max = df[asset].cummax()
        max_dd = ((df[asset] - roll_max) / roll_max).min()
        stats.append({
            "Asset": asset,
            "Total Return (%)": f"{cum_ret * 100:.2f}%",
            "CAGR (%)": f"{cagr * 100:.2f}%",
            "Annualized Vol (%)": f"{ann_vol * 100:.2f}%",
            "Sharpe (rf=0)": f"{sharpe:.2f}",
            "Max Drawdown (%)": f"{max_dd * 100:.2f}%",
        })

    summary_df = pd.DataFrame(stats)
    summary_df.to_csv(EDA_DIR / "asset_summary_statistics.csv", index=False)
    print("\nSummary Statistics (2005–2023):")
    print(summary_df.to_string(index=False))

if __name__ == "__main__":
    run_eda()
