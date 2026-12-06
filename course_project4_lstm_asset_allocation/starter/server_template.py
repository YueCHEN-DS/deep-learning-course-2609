"""FastAPI service for the frozen asset-allocation model artifacts.

Implements:
- POST /predict: Frozen specialist-ensemble inference + portfolio allocation
- POST /predict-rl: Experimental hybrid RL actor + frozen Stage7 anchor
- GET /predict-rl/status: Sanitized readiness for the optional hybrid RL route
- POST /predict-alternative: Non-Neural Adaptive Dual-Momentum Allocation
- GET /health: Readiness check for the primary ensemble model
Enforces the request and response rules documented in API_CONTRACT.md.
"""
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from threading import Lock, RLock
from typing import Annotated, Optional
import json
import logging
import math
import torch
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.features import FeatureScaler, extract_api_sequence
from src.models import MultiAssetLSTM
from src.ensemble import EightModelEnsemble
from src.allocation import (
    HighConvictionRuleEngine,
    LSTMAllocationStrategy,
    AdaptiveDualMomentumStrategy,
    PORTFOLIO_KEYS,
)
try:
    from src.rl.serving import (
        configured_bundle_root,
        load_research_service,
        stage7_artifact_hashes,
        unavailable_status,
    )
except ImportError:
    def configured_bundle_root():
        return None

    def load_research_service(*_args, **_kwargs):
        raise RuntimeError("Research RL serving module is not available.")

    def stage7_artifact_hashes(_root):
        return {}

    def unavailable_status():
        return {"ready": False}


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
CONFIG_PATH = ARTIFACTS_DIR / "model_config.json"
SCALER_PATH = ARTIFACTS_DIR / "scaler_params.json"
MODEL_PATH = ARTIFACTS_DIR / "final_lstm.pt"
ENSEMBLE_DIR = ARTIFACTS_DIR / "ensemble"
TUNED_RULES_PATH = ARTIFACTS_DIR / "tuned_rule_engine.json"
logger = logging.getLogger(__name__)
CORS_ORIGINS = [
    "http://localhost",
    "http://localhost:8744",
    "http://127.0.0.1",
    "http://127.0.0.1:8744",
]

# Global runtime state for cached inference
_RUNTIME_STATE_TEMPLATE = {
    "model": None,
    "ensemble": None,
    "rule_engine": None,
    "scaler": None,
    "config": None,
    "lstm_strategy": None,
    "alt_strategy": None,
}
runtime_state = dict(_RUNTIME_STATE_TEMPLATE)


research_service = None
_research_service_status = unavailable_status()

# Inference objects are loaded once and shared by FastAPI's worker threads.
# PyTorch modules can mutate internal parameter bookkeeping during `.to()` and
# forward calls, so serialize access to the shared model instances.
INFERENCE_LOCK = RLock()


class InFlightHTTPRequestLimit:
    """Bound active HTTP request work without limiting idle keep-alive sockets."""

    def __init__(self, app, max_requests: int = 8):
        self.app = app
        self.max_requests = max_requests
        self._active_requests = 0
        self._counter_lock = Lock()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        with self._counter_lock:
            admitted = self._active_requests < self.max_requests
            if admitted:
                self._active_requests += 1

        if not admitted:
            response = JSONResponse(
                status_code=503,
                content={"detail": "Server is busy; retry shortly."},
            )
            await response(scope, receive, send)
            return

        try:
            await self.app(scope, receive, send)
        finally:
            with self._counter_lock:
                self._active_requests -= 1


def _reset_runtime_state() -> None:
    """Clear loaded objects while keeping a stable set of state keys."""
    runtime_state.update(_RUNTIME_STATE_TEMPLATE)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load frozen model weights and preprocessing parameters once on server startup."""
    global research_service, _research_service_status
    _reset_runtime_state()
    research_service = None
    _research_service_status = unavailable_status()

    try:
        if not SCALER_PATH.exists():
            raise RuntimeError("Model artifacts missing in artifacts/. Run training first!")

        scaler = FeatureScaler.load(SCALER_PATH)
        device = torch.device("cpu")
        loaded_state = dict(_RUNTIME_STATE_TEMPLATE)
        loaded_state["scaler"] = scaler
        loaded_state["alt_strategy"] = AdaptiveDualMomentumStrategy()

        # 1. Load the eight-group specialist ensemble.
        if ENSEMBLE_DIR.exists():
            ensemble = EightModelEnsemble.load_ensemble(ENSEMBLE_DIR, device=device)
            loaded_state["ensemble"] = ensemble

            rule_cfg = {"top_k": 2, "temperature": 0.08, "max_asset_weight": 0.55, "crash_threshold": 0.50}
            if TUNED_RULES_PATH.exists():
                try:
                    with open(TUNED_RULES_PATH, "r", encoding="utf-8") as f:
                        rule_cfg.update(json.load(f))
                except Exception:
                    pass

            loaded_state["rule_engine"] = HighConvictionRuleEngine(
                top_k=rule_cfg.get("top_k", 2),
                temperature=rule_cfg.get("temperature", 0.08),
                max_asset_weight=rule_cfg.get("max_asset_weight", 0.55),
                crash_threshold=rule_cfg.get("crash_threshold", 0.50),
            )
            print("Loaded 8-Model Specialist Ensemble and Tuned Rule Engine!")

        # 2. Keep the legacy single-LSTM fallback for local/assignment compatibility.
        if CONFIG_PATH.exists() and MODEL_PATH.exists():
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            model = MultiAssetLSTM(
                input_dim=cfg["input_dim"],
                hidden_dim=cfg["hidden_dim"],
                num_layers=cfg["num_layers"],
                output_dim=cfg["output_dim"],
                dropout=cfg["dropout"],
            )
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
            model.eval()
            loaded_state["model"] = model
            loaded_state["config"] = cfg
            loaded_state["lstm_strategy"] = LSTMAllocationStrategy()

        if loaded_state["ensemble"] is None and loaded_state["model"] is None:
            raise RuntimeError(
                "No primary inference model is available. Provide either artifacts/ensemble/ "
                "or the legacy artifacts/model_config.json and artifacts/final_lstm.pt."
            )

        # Publish state only after startup checks finish; health never sees a partial load.
        runtime_state.update(loaded_state)
        # The optional hybrid route requires this exact in-memory Stage7 path;
        # its absence or a bad private bundle does not affect Stage7 startup.
        bundle_root = configured_bundle_root()
        if (
            bundle_root is not None
            and runtime_state.get("scaler") is not None
            and runtime_state.get("ensemble") is not None
            and runtime_state.get("rule_engine") is not None
        ):
            try:
                stage7_files = stage7_artifact_hashes(ROOT)
                if not stage7_files:
                    raise RuntimeError("Stage7 artifact identities are unavailable")
                with (ROOT / "examples" / "sample_request_252.json").open("r", encoding="utf-8") as f:
                    warmup_payload = json.load(f)
                warmup_request = PredictionRequest.model_validate(warmup_payload)

                def stage7_provider(history_rows):
                    request_payload = {
                        "as_of_date": history_rows[-1]["date"],
                        "history": history_rows,
                    }
                    validated_request = PredictionRequest.model_validate(request_payload)
                    return predict(validated_request)["weights"]

                with INFERENCE_LOCK:
                    research_service = load_research_service(
                        bundle_root,
                        expected_stage7_files=stage7_files,
                        stage7_provider=stage7_provider,
                        warmup_history=warmup_request.history,
                    )
                _research_service_status = research_service.status()
                print("Loaded the approved experimental hybrid research model.")
            except Exception:
                research_service = None
                _research_service_status = unavailable_status()
                logger.warning("Optional research hybrid model is unavailable.")
        print("Inference engine and preprocessing artifacts successfully loaded into memory!")
        yield
    finally:
        research_service = None
        _research_service_status = unavailable_status()
        _reset_runtime_state()


app = FastAPI(title="Student Asset Allocation Predictor", lifespan=lifespan)

app.add_middleware(InFlightHTTPRequestLimit, max_requests=8)
LOCAL_LAN_ORIGIN_REGEX = (
    r"^https?://(localhost|127\.0\.0\.1|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3})(:\d+)?$"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=LOCAL_LAN_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Session-ID", "x-session-id"],
    expose_headers=[
        "X-RL-Model-Version",
        "X-RL-Experimental",
        "X-RL-Quality-Qualified",
    ],
)


def _json_safe_validation_value(value):
    """Replace non-JSON numeric values echoed by validation errors."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe_validation_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_validation_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(request, exc: RequestValidationError):
    """Keep malformed/non-finite JSON inputs as clean, JSON-safe HTTP 422 responses."""
    return JSONResponse(
        status_code=422,
        content={"detail": _json_safe_validation_value(exc.errors())},
    )


@app.get("/health", include_in_schema=False)
def health():
    """Report whether the primary ensemble model is ready."""
    ensemble_ready = all(
        runtime_state.get(key) is not None
        for key in ("ensemble", "rule_engine", "scaler")
    )
    legacy_ready = all(
        runtime_state.get(key) is not None
        for key in ("model", "config", "lstm_strategy", "scaler")
    )
    ready = ensemble_ready or legacy_ready
    models = {"ensemble": ensemble_ready}
    return JSONResponse(
        status_code=200 if ready else 503,
        headers={"Cache-Control": "no-store"},
        content={"status": "ready" if ready else "unavailable", "models": models},
    )


# Official Contract Models
def _parse_iso_date(value: object) -> date:
    """Accept only canonical YYYY-MM-DD strings in the HTTP JSON contract."""
    if not isinstance(value, str):
        raise ValueError("date must be an ISO YYYY-MM-DD string")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("date must be an ISO YYYY-MM-DD string") from exc
    if parsed.isoformat() != value:
        raise ValueError("date must be an ISO YYYY-MM-DD string")
    return parsed


class MarketRow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    date: date
    QQQ: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    SPY: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    IWM: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    IEF: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    TLT: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    GLD: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    SHY: Annotated[float, Field(strict=True, allow_inf_nan=False, gt=0)]
    VIX: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0)]
    IRX: Annotated[Optional[float], Field(strict=True, allow_inf_nan=False)]  # Required; null is allowed

    @field_validator("date", mode="before")
    @classmethod
    def validate_date_string(cls, value: object) -> date:
        return _parse_iso_date(value)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    as_of_date: date
    history: list[MarketRow] = Field(min_length=252, max_length=252)

    @field_validator("as_of_date", mode="before")
    @classmethod
    def validate_as_of_date_string(cls, value: object) -> date:
        return _parse_iso_date(value)

    @model_validator(mode="after")
    def verify_chronology(self):
        dates = [row.date for row in self.history]
        if dates != sorted(set(dates)):
            raise ValueError("history must be unique and sorted oldest to newest")
        if self.as_of_date != dates[-1]:
            raise ValueError("as_of_date must equal final history date")
        return self


class PortfolioWeights(BaseModel):
    model_config = ConfigDict(extra="forbid")
    QQQ: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    SPY: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    IWM: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    IEF: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    TLT: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    GLD: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    SHY: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]
    CASH: Annotated[float, Field(strict=True, allow_inf_nan=False, ge=0.0, le=1.0)]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    weights: PortfolioWeights

    @model_validator(mode="after")
    def verify_weight_sum(self):
        total = math.fsum(getattr(self.weights, key) for key in PORTFOLIO_KEYS)
        if abs(total - 1.0) > 1e-6:
            raise ValueError("weights must sum to 1 within an absolute tolerance of 1e-6")
        return self


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest):
    """Execute 8-Model Specialist Ensemble inference on 252-day history and return portfolio weights."""
    ensemble = runtime_state.get("ensemble")
    scaler = runtime_state.get("scaler")
    engine = runtime_state.get("rule_engine")

    if scaler is None:
        raise HTTPException(status_code=500, detail="Inference engine is not initialized.")

    history_dicts = [
        {
            "date": r.date.isoformat(),
            "QQQ": r.QQQ,
            "SPY": r.SPY,
            "IWM": r.IWM,
            "IEF": r.IEF,
            "TLT": r.TLT,
            "GLD": r.GLD,
            "SHY": r.SHY,
            "VIX": r.VIX,
            "IRX": r.IRX,
        }
        for r in req.history
    ]
    df_history = pd.DataFrame(history_dicts)

    if ensemble is not None and engine is not None:
        x_seq = extract_api_sequence(history_dicts, scaler, seq_len=ensemble.seq_len)
        latest_feat = x_seq[0, -1, :]
        with INFERENCE_LOCK:
            scores, crash_p = ensemble.predict_scores_and_risk(
                x_seq, latest_feat, device=torch.device("cpu")
            )
            weights = engine.allocate(scores, crash_p, df_history)
    else:
        model = runtime_state.get("model")
        cfg = runtime_state.get("config")
        strategy = runtime_state.get("lstm_strategy")
        if model is None or strategy is None:
            raise HTTPException(status_code=500, detail="Model is not initialized.")
        x_seq = extract_api_sequence(history_dicts, scaler, seq_len=cfg["seq_len"])
        with INFERENCE_LOCK, torch.no_grad():
            preds_tensor = model(torch.tensor(x_seq, dtype=torch.float32))
            preds_arr = preds_tensor.numpy().ravel()
            weights = strategy.allocate(preds_arr, df_history)

    return {"weights": weights}


@app.post("/predict-rl", response_model=PredictionResponse, tags=["RL Model"])
def predict_rl(req: PredictionRequest, response: Response):
    """Run the approved experimental hybrid actor with its frozen Stage7 anchor."""
    service = research_service
    if service is None:
        raise HTTPException(status_code=503, detail="Research RL model is unavailable.")
    response.headers["X-RL-Model-Version"] = service.version
    response.headers["X-RL-Experimental"] = "true"
    response.headers["X-RL-Quality-Qualified"] = "false"
    request_history = [row.model_dump(mode="json") for row in req.history]
    try:
        with INFERENCE_LOCK:
            return {"weights": service.predict(request_history)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Research RL inference failed.") from exc


@app.get("/predict-rl/status", include_in_schema=False)
def predict_rl_status():
    """Report sanitized readiness for the optional hybrid research route."""
    return JSONResponse(
        content=dict(_research_service_status),
        headers={"Cache-Control": "no-store"},
    )


@app.post("/predict-alternative", response_model=PredictionResponse)
def predict_alternative(req: PredictionRequest):
    """Execute non-neural Adaptive Dual-Momentum inference on 252-day history."""
    strategy = runtime_state.get("alt_strategy")
    if strategy is None:
        raise HTTPException(status_code=500, detail="Alternative strategy not initialized.")

    history_dicts = [
        {
            "date": r.date.isoformat(),
            "QQQ": r.QQQ,
            "SPY": r.SPY,
            "IWM": r.IWM,
            "IEF": r.IEF,
            "TLT": r.TLT,
            "GLD": r.GLD,
            "SHY": r.SHY,
            "VIX": r.VIX,
            "IRX": r.IRX,
        }
        for r in req.history
    ]
    df_history = pd.DataFrame(history_dicts)

    weights = strategy.allocate(df_history)
    return {"weights": weights}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("starter.server_template:app", host="127.0.0.1", port=8744, reload=False)
