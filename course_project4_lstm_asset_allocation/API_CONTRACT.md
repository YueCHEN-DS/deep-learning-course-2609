# API Contract — Quick Reference

**Base URL (Local):** `http://127.0.0.1:8744`

**Base URL (Same Local Network):** `http://<LAN-IP>:8744`

**Required method and endpoint:** `POST /predict` (Production 8-Model Specialist Ensemble)

**Optional non-neural endpoint:** `POST /predict-alternative` (Adaptive Dual-Momentum Strategy)

**Optional research RL endpoint:** `POST /predict-rl` (Frozen 63-input Hybrid RL Actor)

**Standalone PPO RL entrypoint:** `starter.rl_server:app` exposing `POST /predict` on port `8745`

**Content type:** `application/json`

`POST /predict` runs the frozen eight-specialist ensemble when `artifacts/ensemble/` is present, combining the saved PyTorch LSTM specialists and domain-matched tabular specialists with the tuned rule engine. A legacy frozen single-LSTM fallback (`artifacts/final_lstm.pt` and `artifacts/model_config.json`) is supported if the ensemble directory is absent. `POST /predict-alternative` runs the non-neural Adaptive Dual-Momentum strategy. Both routes use the exact same request and response contract.

`POST /predict-rl` uses the experimental 63-input hybrid actor with the frozen Stage 7 ensemble as its allocation anchor. It accepts the same 252-row request and returns the same eight-weight response. This route is active when `QUANT_RL_RESEARCH_BUNDLE` points to a verified hybrid bundle; it returns HTTP 503 when that bundle is absent or invalid and never substitutes `/predict`. A successful response includes `X-RL-Model-Version`, `X-RL-Experimental: true`, and `X-RL-Quality-Qualified: false`. `GET /predict-rl/status` reports sanitized readiness, version, experimental and qualification flags, the 10% cash cap, and optional numeric metrics.

For standalone evaluation of the frozen V1 PPO release (`ppo-20261022T034824Z-5ab6610b`), launch `starter.rl_server:app`:

```bash
QUANT_RL_ROOT="$PWD/artifacts/rl_runs/20261022-rl-01/release/rl_releases" \
  uvicorn starter.rl_server:app --host 127.0.0.1 --port 8745
```

## Request shape

```json
{
  "as_of_date": "2023-12-29",
  "history": [
    {
      "date": "2023-12-29",
      "QQQ": 404.0923,
      "SPY": 461.3914,
      "IWM": 195.3574,
      "IEF": 87.5558,
      "TLT": 88.5587,
      "GLD": 191.1700,
      "SHY": 74.3949,
      "VIX": 12.45,
      "IRX": 5.18
    }
  ]
}
```

**The single-row excerpt above shows only the object shape, not a valid full request.** The actual input **must have 252 rows** and is in `examples/sample_request_252.json`. The final row shown above is a real observation from the released dataset, and `as_of_date` is the date of that final row. `history` is oldest-to-newest, without duplicates, and contains no rows after `as_of_date`.

| Field | Type | Required | Rule |
|---|---|---|---|
| `as_of_date` | ISO date string | Yes | Equals last `history.date` |
| `history` | array of objects | Yes | Exactly 252 chronological rows |
| `history[].date` | ISO date string | Yes | Strictly increasing |
| `history[].QQQ`, `SPY`, `IWM`, `IEF`, `TLT`, `GLD`, `SHY` | finite JSON number | Yes | Positive adjusted closes; numeric strings are rejected |
| `history[].VIX` | finite JSON number | Yes | Nonnegative index value; booleans are rejected |
| `history[].IRX` | finite JSON number or null | Yes | Yield indicator (percent) or missing |

Formal structure: `schemas/predict_request.schema.json`.

Missing `IRX` values are handled causally: each inference path carries forward the last earlier yield, and a leading missing run uses its training-fitted fallback without looking ahead.

## Response: exact structure

```json
{
  "weights": {
    "QQQ": 0.30,
    "SPY": 0.20,
    "IWM": 0.00,
    "IEF": 0.10,
    "TLT": 0.10,
    "GLD": 0.10,
    "SHY": 0.00,
    "CASH": 0.20
  }
}
```

- All eight keys required, with no extra keys.
- Each weight is a finite numeric value from 0 to 1.
- Sum of all weights must be **1**, absolute tolerance `1e-6`.
- Model inference uses the frozen model and preprocessing artifacts loaded at startup; no training or model update occurs during a request.
- Never return share counts, NAV, order lists, or predicted prices; only `weights`.

Formal structure: `schemas/predict_response.schema.json`. The API's request validators enforce date ordering and agreement with `as_of_date`; response validation enforces the sum-to-one tolerance. `tools/api_smoke_test.py` checks both as well.

## Test your API

Run the provided file checks and unit tests:

```bash
python tools/api_smoke_test.py
python -m unittest discover -s tests -v
```

Launch the FastAPI service with the included frozen artifacts:

```bash
pip install -r starter/requirements_api.txt
uvicorn starter.server_template:app --host 127.0.0.1 --port 8744
```

In a separate terminal, send the complete public fixture. Repeat each identical request twice to check deterministic output:

```bash
python tools/api_smoke_test.py --url http://127.0.0.1:8744/predict --repeat 2
python tools/api_smoke_test.py --url http://127.0.0.1:8744/predict-alternative --repeat 2
```

The service checks that the primary model and preprocessing artifacts load at startup (`GET /health`). Invalid request bodies return HTTP 422, and failed inference returns HTTP 500.

## Timing and cash convention

- At decision day `t` **after market close**, the latest visible row is `t`.
- The strategy returns weights chosen with no information after `t`.
- The evaluation engine executes those weights at the **next trading day's adjusted close** `t+1`.
- Weights are then held until the next scheduled execution, **21 trading-day intervals later**; natural daily price movements cause the live allocations to drift in between.
- The strategy receives a fresh **rolling 252-day history** at each new decision.
- All strategies start with the same virtual USD 10,000. Fractional holdings are allowed. Cash earns 0% and trading costs are zero.
- The first hidden API input may include rows from 2023 because they are historical observations before the first hidden trade. Later hidden requests include only observations already known at their respective decision dates.

**Hidden data must remain within the instructor's controlled evaluation environment.** Do not send hidden inputs to internet endpoints or save them for later inspection.
