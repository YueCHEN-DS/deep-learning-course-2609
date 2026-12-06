# LSTM Dynamic Multi-Asset Allocation & Production Service

This repository contains the deep learning and reinforcement learning pipeline for multi-asset return forecasting and dynamic portfolio allocation across 7 investable ETFs (`QQQ`, `SPY`, `IWM`, `IEF`, `TLT`, `GLD`, `SHY`) plus `CASH`.

The package includes causal feature engineering (88 features), leak-free training in PyTorch, the Stage 7 Heterogeneous 8-Model Specialist Ensemble with a monetary-regime and valuation-shock aware rule engine (`POST /predict`), the Stage 8 Walk-Forward Continuous Conviction & Tranche-Smoothed Engine (`Quant V8`), the Reinforcement Learning (PPO & Hybrid Residual) allocators (`POST /predict-rl` and `starter.rl_server:app`), an optional non-neural Adaptive Dual-Momentum strategy (`POST /predict-alternative`), and local delayed-execution backtesting.

---

## Repository Structure

```
├── API_CONTRACT.md              # Official API specification & timing reference
├── README.md                    # Package overview and usage guide
├── RL_BACKEND.md                # Specialist ensemble RL architecture & serving guide
├── manifest.json                # Package release metadata
├── requirements.txt             # Full training and research dependencies
├── requirements_rl.txt          # RL training dependencies (Gymnasium, Stable-Baselines3)
├── data/
│   ├── README_DATA.md           # Data dictionary and quality notes
│   ├── asset_prices_adjusted.csv# 7 ETF adjusted closing prices (2005–2023)
│   ├── market_context.csv       # VIX and IRX daily indicators (2005–2023)
│   ├── market_data.csv          # 4,781 trading days (2005-01-03 to 2023-12-29)
│   └── market_data_public.xlsx  # Spreadsheet view of the public dataset
├── examples/
│   ├── sample_request_252.json  # Valid 252-day API request payload
│   └── sample_response.json     # Valid 8-asset portfolio weight response payload
├── schemas/
│   ├── predict_request.schema.json  # JSON Schema for POST /predict requests
│   └── predict_response.schema.json # JSON Schema for POST /predict responses
├── src/                         # Modular core Python package
│   ├── __init__.py
│   ├── features.py              # Causal technical & macro features (88 features, lookback <= 63d)
│   ├── dataset.py               # Chronological splitting (2005-17 / 18-20 / 21-23) & 21d purging
│   ├── models.py                # MultiAssetLSTM architecture & baselines
│   ├── ensemble.py              # Heterogeneous 8-Model Specialist Ensemble (Neural + Subspace Ridge/RF/GBDT + Gatekeeper)
│   ├── allocation.py            # Regime-aware & shock-protected specialist rule engine & dual momentum
│   ├── quant_v8.py              # Stage 8 walk-forward continuous risk-parity & tranche-smoothed engine
│   ├── train.py                 # PyTorch training, LR scheduling, hybrid ranking loss, and ensemble fitting
│   ├── backtest.py              # Delayed-execution simulation (t close -> t+1 close)
│   ├── eda.py                   # Exploratory data analysis figures (artifacts/eda/)
│   └── rl/                      # Reinforcement Learning (PPO & Hybrid Residual) package
│       ├── __init__.py
│       ├── cash_sleeve.py       # Cash-to-SHY anchor transformation utilities
│       ├── common.py            # Portable actor network and observation normalization
│       ├── environment.py       # Delayed-execution 21-day holding period RL environment
│       ├── improvement.py       # 55-feature causal augmentation & bounded residual allocation
│       ├── improvement_continue.py # Validation-selected continuation run planner
│       ├── improvement_inference.py # Offline research inference composition for hybrid RL
│       ├── improvement_signals.py   # Out-of-fold specialist signal extraction for hybrid RL
│       ├── improvement_train.py # Squashed-Gaussian PPO trainer for pure and hybrid residual actors
│       ├── registry.py          # Verified, atomic runtime release registry for PPO bundles
│       ├── residual_activation.py   # Training-quantile VIX residual activation gate
│       ├── serving.py           # Fail-closed loader for the frozen hybrid RL bundle
│       ├── signals.py           # 35-dimensional SpecialistSignals extractor
│       └── train.py             # End-to-end V1 PPO training and release pipeline
├── starter/
│   ├── __init__.py
│   ├── requirements_api.txt     # Minimal production deployment dependencies
│   ├── server_template.py       # FastAPI server (/predict, /predict-rl, /predict-alternative, /health)
│   └── rl_server.py             # Standalone offline FastAPI server for frozen PPO releases
├── scripts/
│   ├── train_wsl.sh             # GPU training runner for the main ensemble
│   └── run_rl_wsl.sh            # GPU training runner for the PPO RL job
├── tools/
│   ├── __init__.py
│   ├── api_smoke_test.py        # Contract & endpoint validation utility
│   ├── evaluate_quant_v8.py     # 20-year & 21-phase benchmark evaluator for Quant V8 vs. Stage 7
│   └── export_rl_submission.py  # Self-contained frozen RL submission package exporter
├── tests/                       # Automated unit, contract, concurrency, Quant V8, and RL test suite
└── artifacts/                   # Frozen models and preprocessing configurations
    ├── final_lstm.pt            # Frozen MultiAssetLSTM weights
    ├── model_config.json        # Model hyperparameters and 88 input feature definitions
    ├── scaler_params.json       # Pure JSON feature scaling statistics
    ├── tuned_rule_engine.json   # Validation-tuned allocation rule parameters
    ├── ensemble/                # Frozen 8-Model Specialist Ensemble weights & calibration stats
    ├── walk_forward_v8/         # Saved Quant V8 expanding walk-forward milestone models & config
    ├── rl_runs/                 # Frozen PPO RL release bundle (20261022-rl-01/release)
    ├── backtest_summary.csv     # Strategy comparison table behind the README results
    ├── ablation_summary.csv     # Lookback / hidden-size / loss ablation matrix
    ├── loss_curves.png          # Training vs. validation loss
    ├── eda/                     # Dataset figures: growth, drawdowns, VIX/IRX, regime correlations
    └── figures/                 # Portfolio figures: equity curve, drawdowns, weights, Sharpe
```

---

## Local Delayed-Execution Backtest

To run the local backtest replicating the $t$ decision $\to t+1$ execution engine with 21-day holding periods and natural price drift:

```bash
python -m src.backtest
```

### Performance Summary — Public Replay (2021–2023)

| Strategy | Final Value ($) | Total Return (%) | CAGR (%) | Annualized Vol (%) | CAGR / Vol Ratio | Max Drawdown (%) | Calmar Ratio |
|---|---|---|---|---|---|---|---|
| **QQQ Buy & Hold** | $13,383.87 | +33.84% | 10.26% | 23.78% | 0.43 | -35.12% | 0.29 |
| **Equal Weight (1/7)** | $10,427.05 | +4.27% | 1.41% | 10.64% | 0.13 | -21.74% | 0.06 |
| **LSTM Strategy (`POST /predict`, Stage 7)** | **$33,169.77** | **+231.70%** | **49.45%** | **13.26%** | **3.73** | **-7.12%** | **6.95** |
| **Non-Neural Strategy (`POST /predict-alternative`)** | **$25,158.94** | **+151.59%** | **36.23%** | **13.19%** | **2.75** | **-7.26%** | **4.99** |

To run the 20-year (`2006–2025`), 21-phase walk-forward evaluation for `Quant V8`:

```bash
python tools/evaluate_quant_v8.py
```

---

## Running the FastAPI Servers

### 1. Primary Ensemble & Hybrid RL Server (`starter.server_template:app`)

Launch the local inference server:

```bash
pip install -r starter/requirements_api.txt
uvicorn starter.server_template:app --host 127.0.0.1 --port 8744
```

In a separate terminal, validate the prediction routes using the smoke test tool:

```bash
python tools/api_smoke_test.py --url http://127.0.0.1:8744/predict --repeat 2
python tools/api_smoke_test.py --url http://127.0.0.1:8744/predict-alternative --repeat 2
```

### 2. Standalone Frozen PPO RL Server (`starter.rl_server:app`)

To run the standalone PPO release server on port 8745:

```bash
QUANT_RL_ROOT="$PWD/artifacts/rl_runs/20261022-rl-01/release/rl_releases" \
  uvicorn starter.rl_server:app --host 127.0.0.1 --port 8745
```

See [API_CONTRACT.md](API_CONTRACT.md) and [RL_BACKEND.md](RL_BACKEND.md) for request rules and RL configuration details.

---

## Automated Test Suite

Run all unit, integration, Quant V8, and RL contract tests:

```bash
python -m unittest discover -s tests -v
```
