"""Standalone offline API for a previously published frozen RL bundle.

This entrypoint has one route, POST /predict. It loads and verifies a trained
release once during startup and does not bootstrap from the main predictor or
watch for later publications.
"""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError

from src.rl.registry import RLModelRegistry
from starter.server_template import (
    PredictionRequest,
    PredictionResponse,
    request_validation_error_handler,
)


ROOT = Path(__file__).resolve().parents[1]
RL_RELEASES_ROOT = Path(
    os.environ.get("QUANT_RL_ROOT", str(ROOT / "rl_releases"))
).expanduser()
registry = RLModelRegistry(RL_RELEASES_ROOT)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load a verified release once; fail startup if none is ready."""
    registry.reload_once()
    if registry.current() is None:
        raise RuntimeError("A verified trained RL release is required for starter.rl_server.")
    yield


app = FastAPI(title="Frozen RL Asset Allocation Predictor", lifespan=lifespan)
app.add_exception_handler(RequestValidationError, request_validation_error_handler)


@app.post("/predict", response_model=PredictionResponse)
def predict(req: PredictionRequest, response: Response):
    """Run the active frozen bundle against the shared 252-row request contract."""
    active = registry.current()
    if active is None:
        raise HTTPException(status_code=503, detail="RL model is not initialized.")
    response.headers["X-RL-Model-Version"] = active.release_id
    request_history = [row.model_dump(mode="json") for row in req.history]
    try:
        return {"weights": active.predict(request_history)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail="RL model inference failed.") from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "starter.rl_server:app",
        host=os.environ.get("QUANT_RL_HOST", "127.0.0.1"),
        port=int(os.environ.get("QUANT_RL_PORT", "8745")),
        reload=False,
    )
