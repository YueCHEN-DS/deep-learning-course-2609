# Presentation Guide & Defense Prep — Project 4

Talk track for the LSTM multi-asset allocation project. Pair with `README.md`, `API_CONTRACT.md` and the figures in `artifacts/figures/`.

---

## 1. One-sentence framing

> "I trained an LSTM on 88 causal features over seven U.S. ETFs, turned its return forecasts into non-negative portfolio weights that sum to one, exposed them through a FastAPI `/predict` endpoint that takes a 252-row window, and backtested the whole thing with a strict *t* close → *t+1* close execution delay."

---

## 2. Five mandatory tasks, one line each

| Task | What I built | What to point at |
| :--- | :--- | :--- |
| A — Features & LSTM | 88 causal technical + macro features, lookback ≤ 63 days, 21-day purging between splits | `src/features.py`, `src/dataset.py`, `artifacts/loss_curves.png` |
| B — Allocation | Regime-aware, shock-protected rule engine mapping forecasts to 8 weights (7 ETFs + CASH), non-negative, sum = 1 | `src/allocation.py` |
| C — Non-neural baseline (optional) | Adaptive dual-momentum strategy on the same data and trading assumptions | `POST /predict-alternative` |
| D — Backtest | Delayed-execution simulation, 21-day holding, four strategies compared | `artifacts/backtest_summary.csv`, `artifacts/figures/` |
| E — API | FastAPI `/predict`, contract-validated request/response schemas | `starter/server_template.py`, `schemas/` |

---

## 3. Numbers to memorise (2021–2023 public replay, $10,000 start)

| Strategy | Final value | Total return | CAGR | Ann. vol | Max DD | Calmar |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| QQQ buy & hold | $13,383.87 | +33.84% | 10.26% | 23.78% | −35.12% | 0.29 |
| Equal weight (1/7) | $10,427.05 | +4.27% | 1.41% | 10.64% | −21.74% | 0.06 |
| **LSTM (`/predict`)** | **$33,169.77** | **+231.70%** | **49.45%** | **13.26%** | **−7.12%** | **6.95** |
| Dual momentum (`/predict-alternative`) | $25,158.94 | +151.59% | 36.23% | 13.19% | −7.26% | 4.99 |

The point is not the headline return — it is the **risk profile**: roughly half QQQ's volatility with a fifth of its drawdown, on the same calendar.

---

## 4. Questions you will get, and the honest answers

**"231% in three years — is that look-ahead?"**
> The execution rule is the defence: weights are decided at *t* close and executed at *t+1* close, holding 21 trading days. Features use a lookback ≤ 63 days and splits are purged by 21 days. What I have *not* proven is robustness out of sample — 2024–2025 is the instructor's hidden window, and my only honest claim is the public replay.

**"Why LSTM and not a Transformer or gradient boosting?"**
> The signal is 252×88 tabular time series with a short memory requirement; LSTM handles variable-length windows without positional encodings and trains on CPU-scale data. I did test subspace ridge / RF / GBDT specialists — they are inside the ensemble (`src/ensemble.py`) — and the neural path earns its place through the sequence features.

**"Does lower prediction loss mean better portfolio performance?"**
> Not necessarily, and this was the most interesting negative result. Loss is measured on returns that are dominated by unforecastable noise; what actually drives the portfolio is the ranking of assets and the risk overlay, not the absolute error. A model with worse MSE can produce better weights.

**"Why do weights have to sum to exactly 1 and be non-negative?"**
> The instructor's engine applies weights to the *current* portfolio value with no leverage and no shorting. CASH is a weight, not an asset — it earns 0%, so it is the risk-off sleeve.

**"Where does the ensemble and the RL part come from?"**
> Stage 7 replaces the single LSTM with eight specialists plus a regime/shock gatekeeper; Stage 8 adds an expanding walk-forward engine; the RL allocator is PPO with a bounded residual on top of the ensemble. All three are included as frozen artifacts so the API can serve them without retraining.

---

## 5. Known limitations (state them first)

- **Single market, single regime family.** Seven U.S. ETFs; no international, credit or commodity breadth beyond GLD.
- **Transaction costs are 0 bps** in the contract, so turnover is unpriced; the strategy is rebalanced every 21 days and would look worse with realistic costs.
- **Public replay only.** No true out-of-sample claim; the expanded walk-forward over 2024–2025 is deliberately not part of this repository.
- **The alternative strategy is non-neural** and exists only as a comparison, not as a replacement for the required LSTM.
