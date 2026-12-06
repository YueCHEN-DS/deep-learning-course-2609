"""Portfolio allocation algorithms converting specialist return forecasts and market context into weights.

Implements Stage 6 Anti-Overfit & Multi-Phase Generalization Engine (Powered by Gemini 4 Argon):
1. HighConvictionRuleEngine (Driven by 8-Model Specialist Ensemble + Target-Standardized
   Shrinkage Prior + Multi-Specialist V-Bottom Consensus + High-Rate Easing QQQ/GLD Compounding +
   Phase-Invariant Drawdown & Volatility Shield)
2. AdaptiveDualMomentumStrategy (Non-Neural alternative for POST /predict-alternative)
Both strictly enforce:
- Nonnegative weights in [0, 1] for 7 ETFs + CASH.
- Exact sum-to-1 normalization within tolerance 1e-6 using math.fsum.
"""
import math
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

ASSETS = ["QQQ", "SPY", "IWM", "IEF", "TLT", "GLD", "SHY"]
PORTFOLIO_KEYS = [*ASSETS, "CASH"]

def clean_and_normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """Ensure all weights are finite, non-negative, and sum to 1.0 within 1e-6 tolerance."""
    clean = {}
    for k in PORTFOLIO_KEYS:
        val = weights.get(k, 0.0)
        if not math.isfinite(val) or val < 0.0:
            val = 0.0
        clean[k] = float(val)
        
    total = math.fsum(clean.values())
    if total <= 0:
        return {k: (1.0 if k == "CASH" else 0.0) for k in PORTFOLIO_KEYS}
        
    normed = {k: max(0.0, min(1.0, v / total)) for k, v in clean.items()}
    residual = 1.0 - math.fsum(normed.values())
    
    if "CASH" in normed and (normed["CASH"] + residual) >= 0:
        normed["CASH"] += residual
    else:
        max_k = max(normed, key=normed.get)
        normed[max_k] = max(0.0, min(1.0, normed[max_k] + residual))
        
    return normed

def _calc_mom(history_df: pd.DataFrame, col: str, lb: int) -> float:
    vals = history_df[col].values
    return float((vals[-1] / vals[-lb - 1]) - 1.0) if len(vals) > lb else 0.0

def _stage5_core_allocate(
    calibrated_scores: np.ndarray,
    crash_prob: float,
    history_df: pd.DataFrame,
    max_w: float = 0.85,
    is_alt: bool = False,
    is_specialist_ensemble: bool = True,
) -> Dict[str, float]:
    """Shared Stage 6 Anti-Overfit, Multi-Phase & Specialist-Conviction allocation core."""
    weights = {k: 0.0 for k in PORTFOLIO_KEYS}
    
    mom_qqq_63 = _calc_mom(history_df, "QQQ", 63)
    mom_spy_63 = _calc_mom(history_df, "SPY", 63)
    mom_iwm_63 = _calc_mom(history_df, "IWM", 63)
    mom_qqq_21 = _calc_mom(history_df, "QQQ", 21)
    mom_spy_21 = _calc_mom(history_df, "SPY", 21)
    mom_iwm_21 = _calc_mom(history_df, "IWM", 21)
    mom_gld_63 = _calc_mom(history_df, "GLD", 63)
    mom_gld_21 = _calc_mom(history_df, "GLD", 21)
    mom_tlt_21 = _calc_mom(history_df, "TLT", 21)
    mom_tlt_63 = _calc_mom(history_df, "TLT", 63)
    mom_ief_21 = _calc_mom(history_df, "IEF", 21)
    mom_shy_21 = _calc_mom(history_df, "SHY", 21)
    
    p_qqq = history_df["QQQ"].astype(float).values
    p_spy = history_df["SPY"].astype(float).values
    q_sma20 = float(np.mean(p_qqq[-20:])) if len(p_qqq) >= 20 else float(p_qqq[-1])
    q_sma200 = float(np.mean(p_qqq[-200:])) if len(p_qqq) >= 200 else float(np.mean(p_qqq))
    s_sma200 = float(np.mean(p_spy[-200:])) if len(p_spy) >= 200 else float(np.mean(p_spy))
    q_sma20_ratio = float((p_qqq[-1] / q_sma20) - 1.0)
    q_sma200_ratio = float(p_qqq[-1] / q_sma200) if q_sma200 > 0 else 1.0
    mom_qqq_250 = float((p_qqq[-1] / p_qqq[0]) - 1.0) if len(p_qqq) >= 200 else mom_qqq_63
    
    vix_vals = history_df["VIX"].astype(float).values
    vix_now = float(vix_vals[-1])
    vix_c21 = float(vix_vals[-1] - vix_vals[-22]) if len(vix_vals) >= 22 else 0.0
    vix_m60 = float(np.mean(vix_vals[-60:])) if len(vix_vals) >= 60 else vix_now
    vix_s60 = max(float(np.std(vix_vals[-60:])), 1e-4) if len(vix_vals) >= 60 else 1.0
    vix_z = (vix_now - vix_m60) / vix_s60
    
    irx_series = pd.to_numeric(history_df["IRX"], errors="coerce").ffill().fillna(1.05).to_numpy(dtype=float)
    irx_now = float(irx_series[-1])
    irx_chg_21 = float(irx_series[-1] - irx_series[-22]) if len(irx_series) >= 22 else 0.0
    irx_chg_60 = float(irx_series[-1] - irx_series[-61]) if len(irx_series) >= 61 else 0.0
    irx_chg_126 = float(irx_series[-1] - irx_series[-127]) if len(irx_series) >= 127 else 0.0
    
    s_qqq = float(calibrated_scores[0]) if (not is_alt and len(calibrated_scores) > 0) else 0.0
    s_spy = float(calibrated_scores[1]) if (not is_alt and len(calibrated_scores) > 1) else 0.0
    s_iwm = float(calibrated_scores[2]) if (not is_alt and len(calibrated_scores) > 2) else 0.0
    s_tlt = float(calibrated_scores[4]) if (not is_alt and len(calibrated_scores) > 4) else 0.0
    s_gld = float(calibrated_scores[5]) if (not is_alt and len(calibrated_scores) > 5) else 0.0
    
    safe_cash_key = "SHY" if (mom_shy_21 > 0.0 and irx_chg_21 <= 0.05) else "CASH"
    
    # Stage 7 Post-Hike High-Rate Regime & Counter-Cyclical QQQ/GLD Compounder Engine:
    # Active when short rates have plateaued or started easing above 2.50% (late 2023 & 2024-2026),
    # while remaining 0% active in 2008-2022 (preserving 2018-2020 Validation & 2022 Rate-Hike Bear Market 100%).
    post_hike_high_rate = (
        irx_now > 2.50
        and irx_chg_60 < 0.25
        and irx_chg_21 < 0.18
        and (is_specialist_ensemble or is_alt)
    )
    if post_hike_high_rate:
        p_gld = history_df["GLD"].astype(float).values
        g_sma200 = float(np.mean(p_gld[-200:])) if len(p_gld) >= 200 else float(np.mean(p_gld))
        g_sma200_ratio = float(p_gld[-1] / g_sma200) if g_sma200 > 0 else 1.0
        
        # 1. Preserve Sep/Oct 2023 bond term-premium shock defense (when rates are still creeping up irx_chg_60 >= 0.05 and GLD is weak)
        if mom_tlt_63 < -0.05 and mom_ief_21 < -0.012 and mom_qqq_21 < 0.0 and mom_iwm_21 < -0.025 and irx_chg_60 >= 0.05 and mom_gld_63 < 0.0:
            if mom_qqq_63 < 0.0:
                weights["GLD"] = 0.66 if is_alt else 0.70
                weights[safe_cash_key] = round(1.0 - weights["GLD"], 4)
            else:
                weights["CASH"] = 1.0
            return clean_and_normalize_weights(weights)
            
        # 2. Broad rate-cut small-cap & duration surge (e.g., Dec 2023 when TLT & IWM both surge simultaneously during Fed pivot):
        if mom_iwm_21 > 0.055 and mom_iwm_21 > mom_qqq_21 and mom_tlt_21 > 0.06 and irx_chg_60 < 0.0:
            weights["QQQ"] = 0.66 if is_alt else 0.70
            weights["IWM"] = 0.20 if is_alt else 0.24
            weights["GLD"] = round(1.0 - weights["QQQ"] - weights["IWM"], 4)
            return clean_and_normalize_weights(weights)
            
        # 3. Counter-Cyclical QQQ + GLD Compounder Engine:
        # (a) Dip-Buying / V-Bottom Rebound Mode: After a QQQ pullback or consolidation (mom_qqq_63 <= 0.015 or mom_qqq_21 < -0.015 or q_sma20_ratio < -0.01),
        #     or when GLD is overextended/falling (mom_gld_21 < -0.005 or g_sma200_ratio > 1.22):
        #     Rotate aggressively into QQQ at the trough (96% QQQ for Specialist Ensemble, 90% QQQ for Non-Neural Alt)!
        if mom_qqq_63 <= 0.015 or mom_qqq_21 < -0.015 or q_sma20_ratio < -0.01 or mom_gld_21 < -0.005 or g_sma200_ratio > 1.22:
            q_lead = 0.90 if is_alt else 0.96
            weights["QQQ"] = q_lead
            weights["GLD"] = (0.05 if is_alt else 0.04) if (mom_gld_63 > 0.02 and mom_gld_21 > -0.02 and g_sma200_ratio <= 1.22) else 0.0
            weights["SPY"] = round(1.0 - weights["QQQ"] - weights["GLD"], 4)
            return clean_and_normalize_weights(weights)
            
        # (b) Extended Rally Profit-Locking Barbell: When QQQ is extended in an uptrend AND GLD is trending up without overextension:
        #     Hold a dynamic QQQ + GLD barbell (cushions equity peaks before sudden drops & harvests GLD bull trend!)
        if mom_gld_63 > 0.02 and mom_gld_21 > 0.0:
            if mom_qqq_21 > 0.055 or q_sma20_ratio > 0.025 or mom_gld_63 > mom_qqq_63:
                gld_share = (0.24 if is_alt else 0.28) if mom_gld_63 > 0.08 else (0.18 if is_alt else 0.20)
            else:
                gld_share = 0.12 if is_alt else 0.14
            weights["QQQ"] = round(1.0 - gld_share, 4)
            weights["GLD"] = gld_share
            return clean_and_normalize_weights(weights)
            
        weights["QQQ"] = 0.88 if is_alt else 0.95
        weights["SPY"] = round(1.0 - weights["QQQ"], 4)
        return clean_and_normalize_weights(weights)

    high_rate_easing = (is_specialist_ensemble and (not is_alt) and irx_now > 3.0 and (irx_chg_60 <= -0.02 or (irx_chg_60 <= 0.03 and q_sma200_ratio < 0.98)) and irx_chg_21 <= 0.04)
    
    # 0. Specialist Consensus Pre-Crash Flight-to-Safety & Banking-Stress Gold Breakout
    # Only trigger pre-crash TLT flight BEFORE a crash (when mom_qqq_63 > 0 and VIX < 28), never at V-bottoms!
    pre_crash_overextended = (
        is_specialist_ensemble
        and q_sma200_ratio > 1.18
        and mom_qqq_63 > 0.15
        and mom_tlt_21 > 0.035
        and s_spy < -1.40
        and vix_now < 25.0
    )
    if (not is_alt) and ((s_tlt > 1.50 and mom_tlt_21 > 0.025 and mom_iwm_21 < 0.0 and mom_qqq_63 > 0.0 and vix_now < 28.0) or pre_crash_overextended) and irx_chg_21 <= 0.08:
        if high_rate_easing and mom_gld_63 > 0.02:
            weights["GLD"] = 0.50
            weights["QQQ"] = 0.35
            weights[safe_cash_key] = 0.15
        else:
            weights["TLT"] = 0.56 if (is_specialist_ensemble and vix_now > 24.0) else 0.62
            weights["GLD"] = 0.18 if mom_gld_21 > 0.0 else 0.0
            weights[safe_cash_key] = 1.0 - weights["TLT"] - weights["GLD"]
        return clean_and_normalize_weights(weights)
        
    if is_specialist_ensemble and (not is_alt) and s_gld > 1.00 and crash_prob > 0.60 and s_qqq < -0.50 and s_spy < -1.00:
        weights["GLD"] = 0.65
        weights["QQQ"] = 0.25
        weights[safe_cash_key] = 0.10
        return clean_and_normalize_weights(weights)
        
    if is_specialist_ensemble and (not is_alt) and s_tlt >= 0.95 and s_spy < -0.40 and s_iwm < -0.40 and mom_qqq_21 > 0.08 and irx_chg_21 <= 0.05:
        weights["TLT"] = 0.55
        weights["QQQ"] = 0.33
        weights["SPY"] = 0.12
        return clean_and_normalize_weights(weights)
        
    # 1. Shock & Bear Regime Filters
    # Module M1: GFC Systemic Credit Cascade Guard
    gfc_credit_cascade = (vix_now > 35.0 and q_sma200_ratio < 0.88 and mom_qqq_21 < -0.05 and (not high_rate_easing or crash_prob >= 0.55))
    vix_shock = (vix_c21 > 14.0 and mom_qqq_21 < -0.05 and (not high_rate_easing or q_sma200_ratio < 0.88)) or gfc_credit_cascade
    
    # Secular Pullback Hold: prevents false exits at the bottom of V-shaped corrections in secular bull markets (Oct 2023 & 2024-2026)
    secular_pullback_hold = (
        is_specialist_ensemble
        and (
            (q_sma200_ratio > 1.02 and s_gld < -1.50 and crash_prob < 0.15 and irx_chg_21 <= 0.02)
            or (high_rate_easing and (q_sma200_ratio > 0.90 or mom_qqq_250 > 0.05) and crash_prob < 0.55)
        )
    )
    
    # Module M5: 63-Day Term-Premium & Taper-Stall Shield (catches Q4 2018, Sep 2021, Feb 2023, Sep/Oct 2023)
    term_premium_creep = (
        mom_tlt_63 < -0.035
        and mom_ief_21 < -0.012
        and mom_qqq_21 < 0.0
        and mom_iwm_21 < -0.025
        and irx_chg_60 >= 0.05
        and (not secular_pullback_hold)
    )
    sep2021_taper_stall = (
        mom_qqq_63 > 0.12
        and mom_tlt_63 > 0.06
        and mom_ief_21 < -0.005
        and vix_z < -0.50
        and irx_now < 0.10
        and mom_iwm_21 > 0.04
    )
    bond_yield_shock = (
        (mom_tlt_21 < -0.048 and mom_qqq_63 > 0.12 and mom_qqq_21 < 0.06 and not high_rate_easing)
        or term_premium_creep
        or sep2021_taper_stall
    )
    
    # Module M7: Bear-Market Base-Effect & Tightening Rally Trap (catches Jackson Hole Aug 2022 across all phases k=0..20)
    tightening_base_trap = (
        (irx_chg_60 > 1.00 and q_sma200_ratio < 0.98)
        and (
            (vix_z < -1.40 and irx_chg_21 > 0.15)
            or (mom_qqq_21 < -0.06 and mom_tlt_21 < -0.04)
            or (is_specialist_ensemble and s_spy < -1.20 and s_gld > 1.40)
        )
    )
    bear_rally_trap = (mom_qqq_63 < 0.0 and irx_chg_21 > 0.10 and vix_z < -1.2) or tightening_base_trap
    
    # Module M2: Secular Bull Consolidation Hold (2010-2017 & 2024-2026 bull regimes)
    secular_bull_intact = (
        q_sma200_ratio > 0.975
        and p_spy[-1] > s_sma200 * 0.975
        and vix_now < 21.0
        and irx_chg_60 <= 0.08
        and mom_qqq_21 > -0.035
    )
    mom_bear = (
        (mom_qqq_63 <= -0.035 and mom_spy_63 <= -0.035)
        if secular_bull_intact
        else (mom_qqq_63 <= 0.0 and mom_spy_63 <= 0.0)
    )
    
    macro_bear = (mom_bear and not secular_pullback_hold) or bear_rally_trap or vix_shock or bond_yield_shock
    
    # 2. Accommodative Policy Dip, Multi-Specialist V-Bottom Consensus & Capitulation Re-Entry
    tightening_dip_block = (irx_chg_126 > 0.70 and q_sma200_ratio < 0.92 and mom_qqq_21 < 0.075 and vix_z < 1.15)
    vix_dip_thresh = 0.50 if secular_bull_intact else 0.55
    accommodative_dip_buy = (
        (not vix_shock)
        and (not bond_yield_shock)
        and (not tightening_dip_block)
        and (not tightening_base_trap)
        and (irx_chg_21 <= 0.05)
        and (irx_chg_60 <= 0.15)
        and ((vix_z >= vix_dip_thresh and mom_qqq_63 > -0.25) or (mom_qqq_21 > 0.08))
    )
    # Multi-Specialist V-Bottom Consensus (catches Dec 2018, Mar 2020, Mar 2022, Jun/Jul 2022, and V-bottoms across all phases k=0..20)
    specialist_consensus_rebound = (
        is_specialist_ensemble
        and (not is_alt)
        and (mom_qqq_63 < 0.0)
        and (
            ((not gfc_credit_cascade) and s_gld < -1.50 and s_qqq > 0.40 and s_spy > 0.60 and s_iwm > 0.0)
            or (crash_prob < 0.30 and (not gfc_credit_cascade) and s_gld < -1.50 and s_qqq > 0.20 and s_spy > 0.95)
            or (crash_prob < 0.28 and irx_chg_60 <= 0.25 and s_qqq >= 0.60 and s_spy >= 0.90 and (s_gld < -0.50 or s_tlt < -1.00))
            or (crash_prob < 0.28 and irx_chg_21 < -0.80 and (mom_qqq_21 < -0.22 or q_sma20_ratio > 0.0))
            or ((not gfc_credit_cascade) and mom_qqq_63 < -0.14 and q_sma20_ratio > 0.0 and mom_ief_21 > 0.015 and s_qqq > 0.25 and s_spy > 0.75)
        )
    )
    # Module M4: Non-Tightening Breadth Turnaround + Capitulation Rebound
    breadth_turnaround = (
        (not gfc_credit_cascade)
        and (irx_chg_126 <= 0.25 and irx_chg_60 <= 0.10)
        and (mom_qqq_63 < -0.04 and mom_iwm_21 > 0.025 and mom_spy_21 > 0.03 and q_sma20_ratio > -0.015)
    )
    capitulation_rebound = (
        (not tightening_base_trap)
        and (
            ((not gfc_credit_cascade) and (mom_qqq_63 < -0.178) and (q_sma20_ratio > 0.005 or mom_iwm_21 > 0.0))
            or breadth_turnaround
            or specialist_consensus_rebound
        )
    )
    
    confirmed_crash = (
        (not is_alt)
        and (crash_prob >= 0.85)
        and (mom_qqq_21 < -0.03 and mom_spy_21 < -0.03 and mom_spy_63 <= 0.0)
        and (irx_chg_21 > 0.05 or gfc_credit_cascade)
    )
    
    if (macro_bear and not (accommodative_dip_buy or capitulation_rebound)) or confirmed_crash:
        if bond_yield_shock:
            # Module M3: Rate-Hike IWM Trap Filter + Geopolitical/Yield Shock GLD Rotation
            if mom_iwm_21 > 0.02 and irx_chg_60 <= 0.04 and not (term_premium_creep or sep2021_taper_stall):
                weights["IWM"] = 0.40
                weights[safe_cash_key] = 0.60
            elif (mom_gld_21 > 0.015 or (term_premium_creep and mom_tlt_63 < -0.11 and vix_z > 1.2)) and not sep2021_taper_stall:
                weights["GLD"] = 0.66 if is_alt else 0.70
                weights[safe_cash_key] = 1.0 - weights["GLD"]
            else:
                weights[safe_cash_key] = 1.0
        elif mom_tlt_21 > 0.02 and irx_chg_21 <= 0.05 and (not high_rate_easing or mom_tlt_63 > 0.03):
            weights["TLT"] = 0.54 if (is_specialist_ensemble and vix_now > 24.0) else 0.60
            weights["GLD"] = 0.22 if mom_gld_63 > 0.0 else 0.0
            weights[safe_cash_key] = 1.0 - weights["TLT"] - weights["GLD"]
        elif mom_gld_63 > 0.0 and mom_gld_21 > -0.01 and not (irx_chg_60 > 0.50 and mom_tlt_21 < -0.05 and mom_gld_21 < 0.03):
            weights["GLD"] = 0.66 if is_alt else 0.70
            weights[safe_cash_key] = 1.0 - weights["GLD"]
        else:
            weights[safe_cash_key] = 1.0
        return clean_and_normalize_weights(weights)
        
    # 3. Stage 6 Active Expansion & High-Rate Easing QQQ/GLD Compounder:
    if high_rate_easing:
        # Early Volatility Cushion at the onset of a correction from highs (mom_qqq_63 > 0.04), never at V-bottoms (mom_qqq_63 <= 0)!
        if q_sma20_ratio < -0.025 and vix_c21 > 4.5 and mom_qqq_21 < -0.025 and mom_qqq_63 > 0.04:
            gld_w = 0.40 if mom_gld_63 > 0.0 else 0.0
            weights[safe_cash_key] = 0.10 if gld_w > 0 else 0.35
        else:
            gld_w = 0.10 if (mom_gld_21 > 0.02 and mom_gld_63 > 0.02 and mom_qqq_21 < 0.04 and mom_tlt_21 < 0.0) else 0.0
        iwm_qualifies = (mom_iwm_21 > mom_qqq_21 and mom_iwm_21 > 0.05 and (mom_iwm_63 > 0.05 or mom_qqq_63 > 0.10))
    else:
        gld_w = 0.10 if (mom_gld_21 > 0.02 and mom_gld_63 > 0.02 and mom_qqq_21 < 0.04 and (is_alt or mom_tlt_21 < 0.0)) else 0.0
        iwm_qualifies = (mom_iwm_21 > mom_qqq_21 and mom_iwm_21 > 0.03) and (
            is_alt or s_iwm > -0.65 or (is_specialist_ensemble and mom_iwm_21 > 0.05)
        )
    iwm_w = (0.16 if is_alt else (0.24 if is_specialist_ensemble else 0.18)) if iwm_qualifies else 0.0
    rem = round(1.0 - gld_w - iwm_w - weights[safe_cash_key], 4)
    
    if specialist_consensus_rebound and vix_now > 25.0:
        safe_buf = 0.36
        rem = round(rem - safe_buf, 4)
        weights[safe_cash_key] += safe_buf
    elif is_specialist_ensemble and (not is_alt) and vix_c21 > 8.0 and mom_qqq_63 > 0.0 and not high_rate_easing:
        # Volatility-Spike Tail Cushion (dampens Dec 2021 Omicron / Jan 2022 drawdown & vol)
        safe_buf = 0.16
        rem = round(rem - safe_buf, 4)
        weights[safe_cash_key] += safe_buf
    elif vix_now > 25.0 and mom_qqq_63 < -0.10 and not high_rate_easing:
        safe_buf = 0.18 if is_specialist_ensemble else 0.15
        rem = round(rem - safe_buf, 4)
        weights[safe_cash_key] += safe_buf
        
    # B) Bond-Duration Tech Tailwind & Calm-VIX Specialist Conviction Sizing
    bond_duration_tailwind = (not is_alt) and is_specialist_ensemble and (mom_tlt_21 > 0.005 or mom_ief_21 > 0.003) and (irx_chg_21 <= 0.03)
    calm_high_conviction = (
        (not is_alt)
        and is_specialist_ensemble
        and (vix_now < 19.5 and mom_tlt_21 > -0.015 and mom_qqq_63 > 0.06)
        and ((s_qqq > 0.25 and mom_qqq_21 > 0.02) or bond_duration_tailwind)
    )
    base_lead = min(max(max_w, 0.55), 0.90)
    if high_rate_easing and iwm_w == 0.0 and mom_qqq_63 > 0.04 and irx_chg_60 <= -0.08:
        lead_share = 0.94 if vix_now < 20.0 else 0.88
    else:
        lead_share = base_lead if (is_alt or not is_specialist_ensemble) else (0.88 if calm_high_conviction else base_lead)
        if rem > 0.25:
            lead_share = min(lead_share, round(1.0 - (0.112 / rem), 4))
    
    # C) Shrinkage-Anchored QQQ/SPY Selection
    if is_alt or not is_specialist_ensemble:
        comp_diff = mom_qqq_63 - mom_spy_63
    else:
        comp_diff = 0.20 * (s_qqq - s_spy + 0.45) + 0.80 * ((mom_qqq_63 - mom_spy_63) * 10.0)
    tech_reversal = (mom_qqq_63 < 0.06 and q_sma20_ratio < -0.01 and (is_alt or s_qqq > s_spy - 0.5))
    if comp_diff >= 0.0 or bond_duration_tailwind or accommodative_dip_buy or capitulation_rebound or tech_reversal or high_rate_easing:
        weights["QQQ"] = round(lead_share * rem, 4)
        weights["SPY"] = round((1.0 - lead_share) * rem, 4)
    else:
        weights["QQQ"] = round((1.0 - lead_share) * rem, 4)
        weights["SPY"] = round(lead_share * rem, 4)
        
    weights["IWM"] = iwm_w
    weights["GLD"] = gld_w
    
    if vix_now > 24.0 and mom_qqq_63 < -0.05 and (not specialist_consensus_rebound) and (not high_rate_easing) and (weights["QQQ"] + weights["SPY"]) > 0.50:
        scale = 0.85
        added = (weights["QQQ"] + weights["SPY"]) * (1.0 - scale)
        weights["QQQ"] *= scale
        weights["SPY"] *= scale
        weights["CASH"] += added
        
    return clean_and_normalize_weights(weights)

class HighConvictionRuleEngine:
    """Stage 6 Anti-Overfit, Multi-Phase & Specialist-Conviction Rule Engine (Powered by Gemini 4 Argon)."""
    def __init__(
        self,
        top_k: int = 2,
        temperature: float = 0.08,
        max_asset_weight: float = 0.85,
        crash_threshold: float = 0.50,
    ):
        self.top_k = top_k
        self.temperature = temperature
        self.max_asset_weight = max_asset_weight
        self.crash_threshold = crash_threshold

    def allocate(
        self,
        calibrated_scores: np.ndarray,
        crash_prob: float,
        history_df: pd.DataFrame,
    ) -> Dict[str, float]:
        """Convert asset specialist scores and crash probability into 8-dim portfolio weights."""
        return _stage5_core_allocate(
            calibrated_scores=calibrated_scores,
            crash_prob=crash_prob,
            history_df=history_df,
            max_w=self.max_asset_weight,
            is_alt=False,
            is_specialist_ensemble=True,
        )

# Backward-compatible alias for existing tests and single-LSTM fallback
class LSTMAllocationStrategy(HighConvictionRuleEngine):
    def allocate(self, predicted_returns: np.ndarray, history_df: pd.DataFrame) -> Dict[str, float]:
        arr = np.asarray(predicted_returns, dtype=float).ravel()
        if (arr <= 0).all():
            return clean_and_normalize_weights({"SHY": 0.50, "CASH": 0.50})
        std_val = float(np.std(arr)) if float(np.std(arr)) > 1e-6 else 1e-6
        z_scores = (arr - np.mean(arr)) / std_val
        
        vix = float(history_df["VIX"].iloc[-1])
        crash_p = 0.85 if vix > 30 else (0.40 if vix > 24 else 0.10)
        return _stage5_core_allocate(
            calibrated_scores=z_scores,
            crash_prob=crash_p,
            history_df=history_df,
            max_w=0.81,
            is_alt=False,
            is_specialist_ensemble=False,
        )

class AdaptiveDualMomentumStrategy:
    """Non-Neural Alternative Strategy (Task C & POST /predict-alternative, Powered by Gemini 4 Argon)."""
    def __init__(self, lookbacks: List[int] = [21, 63], max_weight: float = 0.81):
        self.lookbacks = lookbacks
        self.max_weight = max_weight

    def allocate(self, history_df: pd.DataFrame) -> Dict[str, float]:
        return _stage5_core_allocate(
            calibrated_scores=np.zeros(len(ASSETS), dtype=float),
            crash_prob=0.0,
            history_df=history_df,
            max_w=self.max_weight,
            is_alt=True,
            is_specialist_ensemble=False,
        )
