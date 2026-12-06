"""Delayed-execution local backtester for the 8-Model Specialist Ensemble & Multi-Asset LSTM.

Faithfully implements instructor evaluation semantics:
- Virtual initial capital: USD 10,000
- 0 bps transaction cost, fractional shares permitted
- Cash earns 0%
- Rebalance calendar: every 21 trading days
- Delayed execution: Decision at day t close -> executed at day t+1 close
- Daily price drift between rebalances
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from src.features import ASSETS, FeatureScaler, extract_api_sequence
from src.models import MultiAssetLSTM
from src.ensemble import EightModelEnsemble
from src.allocation import (
    HighConvictionRuleEngine,
    LSTMAllocationStrategy,
    AdaptiveDualMomentumStrategy,
)

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"


def run_delayed_backtest(
    df_market: pd.DataFrame,
    start_date: str = "2021-01-04",
    end_date: str = "2023-12-29",
    rebalance_interval: int = 21,
    initial_capital: float = 10000.0,
    model_path: Path = None,
    scaler_path: Path = None,
    config_path: Path = None,
    return_details: bool = False,
):
    """Run delayed-execution backtest over test period."""
    device = torch.device("cpu")
    scaler = FeatureScaler.load(scaler_path or (ARTIFACTS_DIR / "scaler_params.json"))

    ensemble_dir = ARTIFACTS_DIR / "ensemble"
    use_ensemble = model_path is None and ensemble_dir.exists()

    if use_ensemble:
        ensemble = EightModelEnsemble.load_ensemble(ensemble_dir, device=device)
        tuned_rules_path = ARTIFACTS_DIR / "tuned_rule_engine.json"
        if tuned_rules_path.exists():
            with open(tuned_rules_path, "r", encoding="utf-8") as f:
                rule_cfg = json.load(f)
        else:
            rule_cfg = {"top_k": 2, "temperature": 0.08, "max_asset_weight": 0.50, "crash_threshold": 0.40}

        lstm_strategy = HighConvictionRuleEngine(
            top_k=rule_cfg.get("top_k", 2),
            temperature=rule_cfg.get("temperature", 0.08),
            max_asset_weight=rule_cfg.get("max_asset_weight", 0.50),
            crash_threshold=rule_cfg.get("crash_threshold", 0.40),
        )
        print(f"Loaded 8-Model Specialist Ensemble with tuned rules: {rule_cfg}")
        seq_len = ensemble.seq_len
    else:
        with open(config_path or (ARTIFACTS_DIR / "model_config.json"), "r") as f:
            cfg = json.load(f)
        model = MultiAssetLSTM(
            input_dim=cfg["input_dim"],
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            output_dim=cfg["output_dim"],
            dropout=cfg["dropout"],
        )
        model.load_state_dict(torch.load(model_path or (ARTIFACTS_DIR / "final_lstm.pt"), map_location=device))
        model.eval()
        lstm_strategy = LSTMAllocationStrategy()
        seq_len = cfg["seq_len"]

    alt_strategy = AdaptiveDualMomentumStrategy()

    df_market = df_market.copy()
    df_market["date"] = pd.to_datetime(df_market["Date"] if "Date" in df_market.columns else df_market["date"])
    df_market = df_market.sort_values("date").reset_index(drop=True)

    test_indices = df_market[(df_market["date"] >= start_date) & (df_market["date"] <= end_date)].index.tolist()
    if not test_indices:
        raise ValueError(f"No dates found between {start_date} and {end_date}")

    first_test_idx = test_indices[0]
    last_test_idx = test_indices[-1]

    rebal_decision_indices = []
    curr_idx = first_test_idx
    while curr_idx < last_test_idx:
        rebal_decision_indices.append(curr_idx)
        curr_idx += rebalance_interval

    first_exec_idx = rebal_decision_indices[0] + 1
    dates_sim = df_market.loc[first_exec_idx:last_test_idx, "date"].reset_index(drop=True)
    n_days = len(dates_sim)

    strategies = ["QQQ Buy & Hold", "Equal Weight (1/7)", "LSTM Strategy", "Non-Neural Strategy"]

    values = {s: np.zeros(n_days) for s in strategies}
    for s in strategies:
        values[s][0] = initial_capital

    weights_history = {s: [] for s in strategies}
    holdings = {s: {"shares": {a: 0.0 for a in ASSETS}, "cash": 0.0} for s in strategies}

    first_prices = df_market.loc[first_exec_idx, ASSETS].to_dict()
    holdings["QQQ Buy & Hold"]["shares"]["QQQ"] = initial_capital / first_prices["QQQ"]

    decision_weights = {s: {} for s in strategies}

    for d_idx in rebal_decision_indices:
        e_idx = d_idx + 1
        if e_idx > last_test_idx:
            break

        slice_252 = df_market.iloc[d_idx - 251 : d_idx + 1].copy()

        decision_weights["Equal Weight (1/7)"][e_idx] = {a: 1.0 / 7.0 for a in ASSETS}
        decision_weights["Equal Weight (1/7)"][e_idx]["CASH"] = 0.0

        history_dicts = slice_252.to_dict(orient="records")
        x_seq = extract_api_sequence(history_dicts, scaler, seq_len=seq_len)
        if use_ensemble:
            latest_feat = x_seq[0, -1, :]
            scores, crash_p = ensemble.predict_scores_and_risk(x_seq, latest_feat, device=device)
            w_lstm = lstm_strategy.allocate(scores, crash_p, slice_252)
        else:
            with torch.no_grad():
                preds_tensor = model(torch.tensor(x_seq, dtype=torch.float32))
                preds_arr = preds_tensor.numpy().ravel()
            w_lstm = lstm_strategy.allocate(preds_arr, slice_252)

        decision_weights["LSTM Strategy"][e_idx] = w_lstm

        w_alt = alt_strategy.allocate(slice_252)
        decision_weights["Non-Neural Strategy"][e_idx] = w_alt

    sim_idx_map = {df_market.index[i]: pos for pos, i in enumerate(range(first_exec_idx, last_test_idx + 1))}

    for day_i in range(first_exec_idx, last_test_idx + 1):
        pos = sim_idx_map[day_i]
        today_prices = df_market.loc[day_i, ASSETS].to_dict()

        if day_i in decision_weights["Equal Weight (1/7)"]:
            rebal_strats = [s for s in strategies if s != "QQQ Buy & Hold"]
            for s in rebal_strats:
                curr_val = holdings[s]["cash"] + sum(
                    holdings[s]["shares"][a] * today_prices[a] for a in ASSETS
                )
                if pos == 0:
                    curr_val = initial_capital

                target_w = decision_weights[s][day_i]
                weights_history[s].append({
                    "date": df_market.loc[day_i, "date"],
                    **target_w
                })

                new_shares = {}
                for a in ASSETS:
                    new_shares[a] = (target_w[a] * curr_val) / today_prices[a]
                holdings[s]["shares"] = new_shares
                holdings[s]["cash"] = target_w["CASH"] * curr_val

        for s in strategies:
            val = holdings[s]["cash"] + sum(
                holdings[s]["shares"][a] * today_prices[a] for a in ASSETS
            )
            values[s][pos] = val

    df_res = pd.DataFrame({"date": dates_sim})
    for s in strategies:
        df_res[s] = values[s]

    metrics = []
    n_years = n_days / 252.0
    for s in strategies:
        series = df_res[s]
        total_ret = (series.iloc[-1] / series.iloc[0]) - 1.0
        cagr = (1.0 + total_ret) ** (1.0 / n_years) - 1.0
        daily_ret = series.pct_change().dropna()
        ann_vol = daily_ret.std() * np.sqrt(252)
        sharpe = cagr / ann_vol if ann_vol > 0 else 0.0

        cummax = series.cummax()
        drawdown = (series - cummax) / cummax
        max_dd = drawdown.min()
        calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

        metrics.append({
            "Strategy": s,
            "Final Value ($)": f"${series.iloc[-1]:,.2f}",
            "Total Return (%)": f"{total_ret * 100:.2f}%",
            "CAGR (%)": f"{cagr * 100:.2f}%",
            "Annualized Vol (%)": f"{ann_vol * 100:.2f}%",
            "Sharpe (rf=0)": f"{sharpe:.2f}",
            "Max Drawdown (%)": f"{max_dd * 100:.2f}%",
            "Calmar Ratio": f"{calmar:.2f}",
        })

    summary_df = pd.DataFrame(metrics)
    print("\n=== Delayed-Execution Backtest Results (2021–2023) ===")
    print(summary_df.to_string(index=False))

    if return_details:
        return summary_df, df_res, weights_history
    return summary_df


if __name__ == "__main__":
    df_raw = pd.read_csv(ROOT / "data" / "market_data.csv")
    run_delayed_backtest(df_raw)
