import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
import logging

import torch
from fastapi import FastAPI, HTTPException, Security, Body
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

import model_registry
import prediction
import request_schemas
from serving_config import GE_INFERENCE_CONTENT_EMBED_DIM


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    model_registry.ensure_models_loaded()
    yield


_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)
app = FastAPI(title="Green Earth Inference Service", lifespan=lifespan)


def _require_api_key(api_key: str = Security(_api_key_header)) -> None:
    if api_key != _API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")

# -------------------------
# Logging
# -------------------------
logging.basicConfig(level=logging.INFO)

# -------------------------
# Config
# -------------------------
_API_KEY: str | None = os.environ.get("GE_INFERENCE_API_KEY") or None


# -------------------------
# Helpers
# -------------------------
def _to_python(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (list, tuple)):
        return [_to_python(x) for x in obj]
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            out[k] = _to_python(v)
        return out
    return obj


# -------------------------
# Endpoints
# -------------------------
@app.get("/health")
def health() -> dict:
    # Process is up. git_sha is the short sha deploy.sh stamped onto the Cloud
    # Run revision, so this endpoint reports exactly which code is serving —
    # used to confirm a rollback landed (scripts/rollback.sh). None when running
    # outside a stamped deployment, e.g. locally.
    return {"ok": True, "git_sha": os.environ.get("GE_GIT_SHA") or None}


@app.get("/ready", dependencies=[Security(_require_api_key)])
def ready():
    model_registry._init_registry()
    model_registry.ensure_models_loaded()

    models_payload: list[dict[str, Any]] = []
    all_ready = model_registry._models_init_error is None and len(model_registry._models) > 0
    author_idx_maps_payload = model_registry._get_author_idx_maps_summary()
    author_idx_maps_ready = (
        model_registry._author_idx_maps_init_error is None and
        all(author_idx_map["ready"] for author_idx_map in author_idx_maps_payload.values())
    )
    all_ready = all_ready and author_idx_maps_ready
    for entry in model_registry._models.values():
        model_ready = entry.module is not None and entry.device is not None and entry.load_error is None
        all_ready = all_ready and model_ready
        models_payload.append(
            {
                "type": entry.model_type,
                "model_uuid": entry.model_uuid,
                "ready": model_ready,
                "device": str(entry.device) if entry.device else None,
                "model_path": entry.resolved_model_path,
                "model_id": entry.resolved_model_id,
                "max_history_len": entry.max_history_len,
                "load_error": entry.load_error,
                "load_started_at": model_registry._format_timestamp(entry.load_started_at),
                "load_finished_at": model_registry._format_timestamp(entry.load_finished_at),
            }
        )

    payload = {
        "ready": all_ready,
        "registry_error": model_registry._models_init_error,
        "embed_dim": GE_INFERENCE_CONTENT_EMBED_DIM if GE_INFERENCE_CONTENT_EMBED_DIM > 0 else None,
        "author_idx_maps_error": model_registry._author_idx_maps_init_error,
        "author_idx_maps": author_idx_maps_payload,
        "models": models_payload,
    }

    status = 200 if all_ready else 503
    return JSONResponse(content=payload, status_code=status)

@app.get("/models", dependencies=[Security(_require_api_key)])
def list_models() -> dict:
    model_registry._init_registry()
    model_registry.ensure_models_loaded()
    models_payload: list[dict[str, Any]] = []
    author_idx_maps_payload = model_registry._get_author_idx_maps_summary()
    for entry in model_registry._models.values():
        models_payload.append(
            {
                "type": entry.model_type,
                "ready": entry.module is not None and entry.device is not None and entry.load_error is None,
                "device": str(entry.device) if entry.device else None,
                "model_path": entry.resolved_model_path,
                "model_id": entry.resolved_model_id,
                "max_history_len": entry.max_history_len,
                "load_error": entry.load_error,
                "load_started_at": model_registry._format_timestamp(entry.load_started_at),
                "load_finished_at": model_registry._format_timestamp(entry.load_finished_at),
            }
        )
    return {
        "models": models_payload,
        "registry_error": model_registry._models_init_error,
        "author_idx_maps_error": model_registry._author_idx_maps_init_error,
        "author_idx_maps": author_idx_maps_payload,
    }


@app.post("/models/{model_name}/predict", dependencies=[Security(_require_api_key)])
# Known bug, inference-service#48: `= Body(...)` makes FastAPI drop the union's discriminator, so ranker
# bodies are validated several times and a bad one can pass as a user-tower request.
def predict_model(model_name: str, req: request_schemas.PredictRequest = Body(...)) -> dict:
    entry = model_registry._get_entry_or_404(model_name)
    try:
        y = prediction._predict_with_entry(entry, req)
    except HTTPException:
        raise
    except Exception as e:
        # Known bug, inference-service#52: server-side failures also end up here, as an unlogged 400.
        raise HTTPException(status_code=400, detail=f"Inference failed: {e}")
    response = {"outputs": _to_python(y), "model_type": entry.model_type, "model_uuid": entry.model_uuid}
    if entry.model_type == "user-tower":
        response["paired_post_model_uuid"] = entry.paired_post_model_uuid
    return response
