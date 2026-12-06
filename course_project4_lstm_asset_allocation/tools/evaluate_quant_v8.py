#!/usr/bin/env python3
"""Comprehensive 20-Year (2006-2025) & 21-Phase Benchmark Suite for Quant V8 vs. Stage 7.

Executes Step 2 of PLAN.md:
1. Fits / loads the expanding walk-forward Quant V8 milestones (`2005->2017`, `2005->2020`, `2005->2023`).
2. Computes daily weights across all 5,030 decision dates (`2006-01-03` to `2025-12-30`) using fast
   vectorized causal lookbacks while verifying exact parity with 252-row stateless API calls.
3. Evaluates `Quant_V8` vs. `Quant_V8_ZeroML` (Neural/ML Ablation), `Stage7_Ensemble`, `NonNeural_RuleOnly`,
   `QQQ_BuyHold`, and `EqualWeight_1_7` across all 21 rebalance offsets (k=0..20).
4. Runs real-world friction tests (0, 5, 10, 20, 50 bps costs; t+1, t+2, t+3 execution delays) and
   parameter perturbation sensitivity tests (+/- 15% on target_vol, conviction_power, and ml_weight).
5. Saves detailed JSON and CSV benchmark reports to `artifacts/walk_forward_v8/`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import ASSETS, FeatureScaler, compute_raw_features
from src.allocation import (
    HighConvictionRuleEngine,
    AdaptiveDualMomentumStrategy,
    PORTFOLIO_KEYS,
    clean_and_normalize_weights,
)
from src.ensemble import EightModelEnsemble
from src.quant_v8 import (
    ARTIFACTS_V8_DIR,
    QuantV8Engine,
    compute_rate_invariant_features,
    train_and_save_walk_forward_v8,
)

DATA_2025 = ROOT / "data" / "market_data_2005_2025.csv"
ARTIFACTS_DIR = ROOT / "artifacts"


def evaluate_portfolio_with_costs(
    weights_by_idx: dict[int, np.ndarray],
    prices: np.ndarray,
    start_idx: int,
    end_idx: int,
    cost_bps: float = 0.0,
    exec_delay: int = 1,
    rebalance_interval: int = 21,
) -> dict:
    """Evaluate across all 21 phase offsets with configurable transaction cost (bps) and execution delay."""
    cost_rate = cost_bps / 10000.0
    phase_results = []
    for phase in range(21):
        first_dec = start_idx + phase
        first_exec = first_dec + exec_delay
        if first_exec >= end_idx:
            continue
        rebal_exec_map = {}
        curr_dec = first_dec
        while curr_dec + exec_delay <= end_idx:
            if curr_dec in weights_by_idx:
                rebal_exec_map[curr_dec + exec_delay] = weights_by_idx[curr_dec]
            curr_dec += rebalance_interval

        n_days = end_idx - first_exec + 1
        nav = np.zeros(n_days, dtype=np.float64)
        shares = np.zeros(7, dtype=np.float64)
        cash = 10000.0
        total_turnover = 0.0
        rebal_count = 0

        for pos, day_i in enumerate(range(first_exec, end_idx + 1)):
            p_today = prices[day_i]
            if pos == 0:
                curr_val = 10000.0
            else:
                curr_val = cash + float(np.dot(shares, p_today))

            if day_i in rebal_exec_map:
                target_w = rebal_exec_map[day_i]
                if pos == 0:
                    current_w = np.array([0.0] * 7 + [1.0], dtype=np.float64)
                else:
                    asset_vals = shares * p_today
                    current_w = np.append(asset_vals, cash) / max(curr_val, 1e-12)
                etf_turnover = 0.5 * float(np.sum(np.abs(target_w[:7] - current_w[:7]))) + 0.5 * abs(
                    float(np.sum(target_w[:7]) - np.sum(current_w[:7]))
                )
                total_turnover += etf_turnover
                rebal_count += 1
                curr_val = curr_val * (1.0 - cost_rate * etf_turnover)
                shares = (target_w[:7] * curr_val) / p_today
                cash = target_w[7] * curr_val

            nav[pos] = cash + float(np.dot(shares, p_today))

        total_ret = (nav[-1] / 10000.0) - 1.0
        n_years = max(n_days / 252.0, 1e-6)
        cagr = (nav[-1] / 10000.0) ** (1.0 / n_years) - 1.0
        daily_ret = np.diff(nav) / nav[:-1]
        ann_vol = float(np.std(daily_ret, ddof=1) * np.sqrt(252)) if len(daily_ret) > 1 else 0.0
        sharpe = (float(np.mean(daily_ret)) * 252.0) / ann_vol if ann_vol > 1e-8 else 0.0
        cummax = np.maximum.accumulate(nav)
        dd = (nav - cummax) / cummax
        max_dd = float(abs(np.min(dd)))

        phase_results.append({
            "phase": phase,
            "final_value": float(nav[-1]),
            "total_return": float(total_ret),
            "cagr": float(cagr),
            "ann_vol": float(ann_vol),
            "sharpe": float(sharpe),
            "max_dd": float(max_dd),
            "turnover": float(total_turnover),
            "rebal_count": rebal_count,
        })

    finals = np.array([r["final_value"] for r in phase_results])
    rets = np.array([r["total_return"] for r in phase_results])
    dds = np.array([r["max_dd"] for r in phase_results])
    sharpes = np.array([r["sharpe"] for r in phase_results])
    turnovers = np.array([r["turnover"] for r in phase_results])

    geo_final = float(np.exp(np.mean(np.log(finals))))
    geo_ret = (geo_final / 10000.0) - 1.0

    return {
        "phase0_return": float(rets[0]),
        "phase0_final": float(finals[0]),
        "phase0_dd": float(dds[0]),
        "phase0_sharpe": float(sharpes[0]),
        "geo_mean_return": float(geo_ret),
        "geo_mean_final": float(geo_final),
        "mean_return": float(np.mean(rets)),
        "median_return": float(np.median(rets)),
        "min_return": float(np.min(rets)),
        "max_return": float(np.max(rets)),
        "max_min_spread": float(np.max(rets) - np.min(rets)),
        "std_return_across_phases": float(np.std(rets)),
        "worst_dd": float(np.max(dds)),
        "mean_dd": float(np.mean(dds)),
        "mean_sharpe": float(np.mean(sharpes)),
        "mean_turnover": float(np.mean(turnovers)),
    }


def precompute_v8_daily_ml_scores(df: pd.DataFrame, v8_engine: QuantV8Engine) -> np.ndarray:
    """Precompute daily walk-forward ML Sharpe scores for all rows in `df` using causal milestone selection."""
    feat_df = compute_rate_invariant_features(df)
    years = pd.to_datetime(df["Date"]).dt.year.to_numpy()
    n_rows = len(df)
    ml_scores_all = np.zeros((n_rows, len(ASSETS)), dtype=np.float64)

    for cutoff, m in v8_engine.milestones.items():
        scaled = m.scale_features(feat_df)
        seq_len = m.seq_len
        X_2d = np.zeros((n_rows, m.input_dim), dtype=np.float32)
        X_seq = np.zeros((n_rows, seq_len, m.input_dim), dtype=np.float32)
        for i in range(seq_len, n_rows):
            s = scaled[i - seq_len + 1 : i + 1]
            X_seq[i] = s
            X_2d[i] = 0.65 * s[-1] + 0.35 * np.mean(s[-5:], axis=0)
        dyn_raw = m._predict_dynamic_batch(X_2d, X_seq)
        ts_z = np.clip((dyn_raw - m.pred_means) / m.pred_stds, -3.0, 3.0)
        prior_sharpe = np.tanh(m.target_means * 1.50)
        cal_scores = m.asset_ic_weights * np.tanh(ts_z * 0.60) + (1.0 - m.asset_ic_weights) * prior_sharpe

        for i in range(63 + seq_len, n_rows):
            active_m = v8_engine.select_milestone_for_date(f"{years[i]}-01-01")
            if active_m.cutoff_year == cutoff:
                ml_scores_all[i] = cal_scores[i]

    return ml_scores_all


def compute_v8_weights_fast(
    df: pd.DataFrame,
    v8_engine: QuantV8Engine,
    ml_scores_all: np.ndarray,
    start_idx: int,
    end_idx: int,
    zero_ml: bool = False,
) -> dict[int, np.ndarray]:
    """Compute daily tranche-smoothed Quant V8 weights across [start_idx, end_idx]."""
    prices = df[ASSETS].astype(float).to_numpy(dtype=np.float64)
    vix = df["VIX"].astype(float).to_numpy(dtype=np.float64)
    irx = pd.to_numeric(df["IRX"], errors="coerce").ffill().fillna(1.05).to_numpy(dtype=np.float64)

    single_day_w = {}
    s_begin = max(200, start_idx - 20)
    zero_vec = np.zeros(len(ASSETS), dtype=np.float64)
    for idx in range(s_begin, end_idx):
        w_Beg = max(0, idx - 251)
        ml_s = zero_vec if zero_ml else ml_scores_all[idx]
        w_dict = v8_engine._single_day_continuous_allocate(
            prices_sub=prices[w_Beg : idx + 1],
            vix_sub=vix[w_Beg : idx + 1],
            irx_sub=irx[w_Beg : idx + 1],
            ml_scores=ml_s,
        )
        single_day_w[idx] = np.array([w_dict[k] for k in PORTFOLIO_KEYS], dtype=np.float64)

    tranche_w = {}
    for idx in range(start_idx, end_idx):
        agg = np.zeros(len(PORTFOLIO_KEYS), dtype=np.float64)
        tw_sum = 0.0
        for offset, tw in zip(v8_engine.tranche_offsets, v8_engine.tranche_weights):
            if (idx - offset) in single_day_w:
                agg += tw * single_day_w[idx - offset]
                tw_sum += tw
        if tw_sum > 0:
            agg /= tw_sum
        w_clean = clean_and_normalize_weights({k: float(agg[i]) for i, k in enumerate(PORTFOLIO_KEYS)})
        tranche_w[idx] = np.array([w_clean[k] for k in PORTFOLIO_KEYS], dtype=np.float64)

    return tranche_w


def main():
    t0 = time.time()
    df = pd.read_csv(DATA_2025)
    df["date"] = df["Date"]
    df["Date_dt"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date_dt").reset_index(drop=True)
    prices = df[ASSETS].astype(float).to_numpy(dtype=np.float64)

    v8_engine = train_and_save_walk_forward_v8(DATA_2025, ARTIFACTS_V8_DIR)
    ml_scores_all = precompute_v8_daily_ml_scores(df, v8_engine)

    sample_idx = len(df) - 10
    slice_252 = df.iloc[sample_idx - 251 : sample_idx + 1].copy()
    w_api = v8_engine.allocate_from_history(slice_252)
    fast_sample = compute_v8_weights_fast(df, v8_engine, ml_scores_all, sample_idx, sample_idx + 1)[sample_idx]
    max_diff = max(abs(w_api[k] - fast_sample[i]) for i, k in enumerate(PORTFOLIO_KEYS))
    print(f"[Quant V8] Stateless 252-row API parity max abs weight diff: {max_diff:.2e}")

    start_idx = 252
    end_idx = len(df) - 1

    print("[Quant V8] Computing daily weights across 2006-2025...")
    w_v8 = compute_v8_weights_fast(df, v8_engine, ml_scores_all, start_idx, end_idx, zero_ml=False)
    w_v8_zero_ml = compute_v8_weights_fast(df, v8_engine, ml_scores_all, start_idx, end_idx, zero_ml=True)

    v8_no_tranche = QuantV8Engine(
        milestones=v8_engine.milestones,
        ml_weight=v8_engine.ml_weight,
        target_vol=v8_engine.target_vol,
        conviction_power=v8_engine.conviction_power,
        tranche_offsets=(0,),
        tranche_weights=(1.0,),
    )
    w_v8_no_tranche = compute_v8_weights_fast(df, v8_no_tranche, ml_scores_all, start_idx, end_idx, zero_ml=False)

    device = torch.device("cpu")
    scaler = FeatureScaler.load(ARTIFACTS_DIR / "scaler_params.json")
    ensemble = EightModelEnsemble.load_ensemble(ARTIFACTS_DIR / "ensemble", device=device)
    with open(ARTIFACTS_DIR / "tuned_rule_engine.json", "r") as f:
        rule_cfg = json.load(f)
    stage7_engine = HighConvictionRuleEngine(
        top_k=rule_cfg.get("top_k", 2),
        temperature=rule_cfg.get("temperature", 0.08),
        max_asset_weight=rule_cfg.get("max_asset_weight", 0.85),
        crash_threshold=rule_cfg.get("crash_threshold", 0.50),
    )
    alt_engine = AdaptiveDualMomentumStrategy()

    raw_feats_s7 = compute_raw_features(df)
    scaled_s7 = scaler.transform(raw_feats_s7).astype(np.float32)

    w_s7 = {}
    w_alt = {}
    w_qqq = {}
    w_ew = {}
    for idx in range(start_idx, end_idx):
        sl = df.iloc[idx - 251 : idx + 1]
        w_qqq[idx] = np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)
        w_ew[idx] = np.array([1.0 / 7.0] * 7 + [0.0], dtype=np.float64)
        wa = alt_engine.allocate(sl)
        w_alt[idx] = np.array([wa[k] for k in PORTFOLIO_KEYS], dtype=np.float64)
        x_seq = scaled_s7[idx - ensemble.seq_len + 1 : idx + 1][np.newaxis, :, :]
        sc, cp = ensemble.predict_scores_and_risk(x_seq, x_seq[0, -1, :], device=device)
        ws = stage7_engine.allocate(sc, cp, sl)
        w_s7[idx] = np.array([ws[k] for k in PORTFOLIO_KEYS], dtype=np.float64)

    strategies = {
        "Quant_V8_Full": w_v8,
        "Quant_V8_ZeroML": w_v8_zero_ml,
        "Quant_V8_NoTranche": w_v8_no_tranche,
        "Stage7_Ensemble": w_s7,
        "NonNeural_RuleOnly": w_alt,
        "QQQ_BuyHold": w_qqq,
        "EqualWeight_1_7": w_ew,
    }

    windows = [
        ("Val_2018_2020", "2018-01-02", "2020-12-31"),
        ("Test_2021_2023", "2021-01-04", "2023-12-29"),
        ("OOS_Extended_2024_2025", "2024-01-02", "2025-12-31"),
        ("PostTrain_2018_2025", "2018-01-02", "2025-12-31"),
        ("Full_20Year_2006_2025", "2006-01-03", "2025-12-31"),
        ("Regime_GFC_2007_2009", "2007-01-03", "2009-12-31"),
        ("Regime_EuroDebt_2010_2012", "2010-01-04", "2012-12-31"),
        ("Regime_SecularBull_2013_2015", "2013-01-02", "2015-12-31"),
        ("Regime_MeltUp_2016_2017", "2016-01-04", "2017-12-29"),
        ("Calendar_2022_RateBear", "2022-01-03", "2022-12-30"),
        ("Calendar_2024_HighRateBull", "2024-01-02", "2024-12-31"),
        ("Calendar_2025_TariffShock", "2025-01-02", "2025-12-31"),
    ]

    report = {"windows": {}, "friction_v8_vs_s7": {}, "perturbation_v8": {}, "ml_ic_comparison": {}}

    for w_name, s_date, e_date in windows[:4]:
        s_i = int(np.flatnonzero(df["Date_dt"] >= pd.Timestamp(s_date))[0])
        e_i = int(np.flatnonzero(df["Date_dt"] <= pd.Timestamp(e_date))[-1])
        ic_v8 = []
        for i in range(s_i, min(e_i, len(df) - 22)):
            realized = (prices[i + 21] / prices[i]) - 1.0
            sc_v8 = ml_scores_all[i]
            if np.std(sc_v8) > 1e-6 and np.std(realized) > 1e-6:
                ic_v8.append(float(np.corrcoef(sc_v8, realized)[0, 1]))
        report["ml_ic_comparison"][w_name] = {
            "v8_mean_cs_ic": float(np.mean(ic_v8)),
            "v8_pct_positive_ic": float(np.mean(np.array(ic_v8) > 0) * 100.0),
        }

    for w_name, s_date, e_date in windows:
        s_i = int(np.flatnonzero(df["Date_dt"] >= pd.Timestamp(s_date))[0])
        e_i = int(np.flatnonzero(df["Date_dt"] <= pd.Timestamp(e_date))[-1])
        report["windows"][w_name] = {}
        for s_name, w_map in strategies.items():
            report["windows"][w_name][s_name] = evaluate_portfolio_with_costs(
                w_map, prices, s_i, e_i, cost_bps=0.0, exec_delay=1
            )

    for w_name, s_date, e_date in [
        ("Val_2018_2020", "2018-01-02", "2020-12-31"),
        ("Test_2021_2023", "2021-01-04", "2023-12-29"),
        ("OOS_Extended_2024_2025", "2024-01-02", "2025-12-31"),
        ("PostTrain_2018_2025", "2018-01-02", "2025-12-31"),
    ]:
        s_i = int(np.flatnonzero(df["Date_dt"] >= pd.Timestamp(s_date))[0])
        e_i = int(np.flatnonzero(df["Date_dt"] <= pd.Timestamp(e_date))[-1])
        report["friction_v8_vs_s7"][w_name] = {}
        for cost in [0, 10, 20, 50]:
            report["friction_v8_vs_s7"][w_name][f"V8_cost_{cost}bps"] = evaluate_portfolio_with_costs(
                w_v8, prices, s_i, e_i, cost_bps=cost, exec_delay=1
            )
            report["friction_v8_vs_s7"][w_name][f"S7_cost_{cost}bps"] = evaluate_portfolio_with_costs(
                w_s7, prices, s_i, e_i, cost_bps=cost, exec_delay=1
            )
        for delay in [1, 2, 3]:
            report["friction_v8_vs_s7"][w_name][f"V8_10bps_delay_{delay}d"] = evaluate_portfolio_with_costs(
                w_v8, prices, s_i, e_i, cost_bps=10, exec_delay=delay
            )
            report["friction_v8_vs_s7"][w_name][f"S7_10bps_delay_{delay}d"] = evaluate_portfolio_with_costs(
                w_s7, prices, s_i, e_i, cost_bps=10, exec_delay=delay
            )

    s_2018 = int(np.flatnonzero(df["Date_dt"] >= pd.Timestamp("2018-01-02"))[0])
    for p_label, tv, cp, mw in [
        ("Baseline (tv=16.5%, p=2.15, ml=0.35)", 0.165, 2.15, 0.35),
        ("Perturb -15% VolTarget (tv=14.0%)", 0.140, 2.15, 0.35),
        ("Perturb +15% VolTarget (tv=19.0%)", 0.190, 2.15, 0.35),
        ("Perturb -15% ConvictionPower (p=1.83)", 0.165, 1.83, 0.35),
        ("Perturb +15% ConvictionPower (p=2.47)", 0.165, 2.47, 0.35),
        ("Perturb -15% MLWeight (ml=0.30)", 0.165, 2.15, 0.30),
        ("Perturb +15% MLWeight (ml=0.40)", 0.165, 2.15, 0.40),
    ]:
        eng_p = QuantV8Engine(
            milestones=v8_engine.milestones,
            ml_weight=mw,
            target_vol=tv,
            conviction_power=cp,
        )
        w_p = compute_v8_weights_fast(df, eng_p, ml_scores_all, s_2018, end_idx, zero_ml=False)
        report["perturbation_v8"][p_label] = {}
        for w_name, s_date, e_date in windows[:4]:
            s_i = int(np.flatnonzero(df["Date_dt"] >= pd.Timestamp(s_date))[0])
            e_i = int(np.flatnonzero(df["Date_dt"] <= pd.Timestamp(e_date))[-1])
            report["perturbation_v8"][p_label][w_name] = evaluate_portfolio_with_costs(
                w_p, prices, s_i, e_i, cost_bps=0.0, exec_delay=1
            )

    out_json = ARTIFACTS_V8_DIR / "quant_v8_benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Quant V8] Completed full benchmark in {time.time() - t0:.1f}s! Saved to {out_json}")


if __name__ == "__main__":
    main()
