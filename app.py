import os
from datetime import datetime, timezone
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, assert_never
import logging

import torch
from fastapi import FastAPI, HTTPException, Security, Body
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import AwareDatetime

import model_registry
import request_schemas
from history_features import AUTHOR_UNK_IDX, get_padded_embedding_history_and_mask_batched
from model_registry import DTYPE_FLOAT, LoadedModel, _require_ready
from request_schemas import PostTowerPredictRequest, PredictRequest, RankerPredictRequest, UserTowerPredictRequest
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
def _tensor_from_nested_list(name: str, value: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if value is None:
        raise HTTPException(status_code=400, detail=f"Missing required field '{name}'")
    try:
        t = torch.tensor(value, dtype=dtype, device=device)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid '{name}': {e}")
    if t.numel() == 0:
        raise HTTPException(status_code=400, detail=f"'{name}' must be non-empty")
    return t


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


def _get_single_author_idx_from_did(author_did: str, author_idx_by_did: dict[str, int]) -> int:
    if author_did in author_idx_by_did:
        return author_idx_by_did[author_did] 
    else:
        return AUTHOR_UNK_IDX


def _get_author_indices_from_dids(
    author_dids: str | list[str] | list[list[str]],
    author_idx_map_name: str,
) -> list[int] | list[list[int]]:
    # Empty histories have no authors to map, so they should not require the map to be loaded.
    if isinstance(author_dids, list) and len(author_dids) == 0:
        return []
    if author_idx_map_name not in model_registry._author_idx_maps or model_registry._author_idx_maps[author_idx_map_name] is None:
        raise HTTPException(status_code=503, detail="Author idx map not loaded")
    else:
        author_idx_map = model_registry._author_idx_maps[author_idx_map_name].idx_by_did
        if author_idx_map is None:
            raise HTTPException(status_code=503, detail="Author idx map not loaded")
        
    if isinstance(author_dids, str):
        return [_get_single_author_idx_from_did(author_dids, author_idx_map)]
    elif isinstance(author_dids, list):
        if isinstance(author_dids[0], str):
            return [
                _get_single_author_idx_from_did(did, author_idx_map) # type: ignore
                for did in author_dids
            ]
        else: 
            if not isinstance(author_dids[0], list):
                raise HTTPException(status_code=422, detail="author dids must either be a string, a list of strings, or a list of list of strings")
            return [
                [
                    _get_single_author_idx_from_did(did, author_idx_map)
                    for did in author_did_list
                ] 
                for author_did_list in author_dids
            ]


def _get_target_author_indices_for_post_tower_request(
    req: PostTowerPredictRequest,
) -> list[int] | list[list[int]]:
    if req.target_author_dids is not None:
        return _get_author_indices_from_dids(req.target_author_dids, "two-tower")
    if isinstance(req.post_embeddings[0], list):
        return [AUTHOR_UNK_IDX] * len(req.post_embeddings)
    return [AUTHOR_UNK_IDX]


def _get_target_author_indices_for_ranker_request(
    req: RankerPredictRequest,
) -> list[int] | list[list[int]]:
    if req.candidate_author_dids is not None:
        return _get_author_indices_from_dids(req.candidate_author_dids, "ranker")
    if isinstance(req.candidate_post_embeddings[0], list):
        return [AUTHOR_UNK_IDX] * len(req.candidate_post_embeddings)
    return [AUTHOR_UNK_IDX]


def _get_time_deltas_hours(
    liked_at_times: list[AwareDatetime] | list[list[AwareDatetime]],
) -> list[float] | list[list[float]]:
    """Convert liked-at datetimes into the ranker's elapsed-hours feature."""
    now = datetime.now(timezone.utc)

    if not isinstance(liked_at_times, list):
        raise HTTPException(status_code=422, detail="liked_at_times must be a list")

    if len(liked_at_times) == 0:
        return []
    elif isinstance(liked_at_times[0], list):
        return [
            [
                (now - dt).total_seconds() / 3600
                for dt in dt_list  # type: ignore
            ]
            for dt_list in liked_at_times
        ]
    else:
        return [
            (now - dt).total_seconds() / 3600  # type: ignore
            for dt in liked_at_times
        ]


def _get_candidate_prior_cumulative_like_counts(
    req: RankerPredictRequest,
) -> list[int]:
    if req.candidate_prior_cumulative_likes is not None:
        if isinstance(req.candidate_prior_cumulative_likes, int):
            return [req.candidate_prior_cumulative_likes]
        return req.candidate_prior_cumulative_likes
    if isinstance(req.candidate_post_embeddings[0], list):
        return [0] * len(req.candidate_post_embeddings)
    return [0]


def _predict_with_entry(entry: LoadedModel, req: PredictRequest) -> Any:
    _require_ready(entry)
    assert entry.module is not None and entry.device is not None

    with torch.inference_mode():
        match entry.model_type:
            case "user-tower":
                # Enforce schema against registered model type.
                if not isinstance(req, UserTowerPredictRequest):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Model type '{entry.model_type}' expects a user-tower request body with 'history_embeddings'",
                    )

                author_indices_list = (
                    _get_author_indices_from_dids(req.history_author_dids, "two-tower")
                    if req.history_author_dids is not None
                    else None
                )
                # Pad/truncate the raw history inputs into the fixed sequence tensors expected by TorchScript.
                if entry.max_history_len is None:
                    raise ValueError(f"No history length env variable set for model {entry.model_type}!")
                (
                    history_embeddings_padded,
                    history_mask_padded,
                    author_indices_padded,
                    _, _
                ) = get_padded_embedding_history_and_mask_batched(
                    history_embeddings=req.history_embeddings,
                    max_history_len=entry.max_history_len,
                    embed_dim=GE_INFERENCE_CONTENT_EMBED_DIM,
                    author_indices=author_indices_list,
                )
                history_embeddings = _tensor_from_nested_list("history_embeddings", history_embeddings_padded, DTYPE_FLOAT, entry.device)
                history_mask = _tensor_from_nested_list("history_mask", history_mask_padded, torch.bool, entry.device)
                author_indices = _tensor_from_nested_list("author_indices", author_indices_padded, torch.int64, entry.device)

                y = entry.module(history_embeddings, history_mask, author_indices)
                return y

            case "post-tower":
                # Enforce schema against registered model type.
                if not isinstance(req, PostTowerPredictRequest):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Model type '{entry.model_type}' expects a post-tower request body with 'post_embeddings'",
                    )
                post_embeddings = _tensor_from_nested_list("post_embeddings", req.post_embeddings, DTYPE_FLOAT, entry.device)
                if post_embeddings.dim() == 1:
                    post_embeddings = post_embeddings.unsqueeze(0) # add a batch dimension of size 1 at the beginning

                author_indices_list = _get_target_author_indices_for_post_tower_request(req)
                author_indices = _tensor_from_nested_list("target_author_dids", author_indices_list, torch.int64, entry.device)
                y = entry.module(post_embeddings, author_indices)
                return y

            case "ranker":
                # Enforce schema against registered model type.
                if not isinstance(req, RankerPredictRequest):
                    raise HTTPException(
                        status_code=422,
                        detail=f"Model type '{entry.model_type}' expects a ranker request body with history and candidate inputs",
                    )
                if entry.max_history_len is None:
                    raise ValueError(f"No history length env variable set for model {entry.model_type}!")

                # Build history-side ranker features together so embeddings, masks, authors, and time deltas stay aligned.
                history_author_indices_list = (
                    _get_author_indices_from_dids(req.history_author_dids, "ranker")
                    if req.history_author_dids is not None
                    else None
                )
                time_deltas_hours_list = _get_time_deltas_hours(req.history_liked_at_times)

                (
                    history_embeddings_padded,
                    history_mask_padded,
                    history_author_indices_padded,
                    history_time_deltas_hours_padded,
                    history_prior_cumulative_likes_padded,
                ) = get_padded_embedding_history_and_mask_batched(
                    history_embeddings=req.history_embeddings,
                    max_history_len=entry.max_history_len,
                    embed_dim=GE_INFERENCE_CONTENT_EMBED_DIM,
                    author_indices=history_author_indices_list,
                    time_deltas_hours=time_deltas_hours_list,
                    prior_cumulative_likes=req.history_prior_cumulative_likes,
                )
                history_embeddings = _tensor_from_nested_list("history_embeddings", history_embeddings_padded, DTYPE_FLOAT, entry.device)
                history_mask = _tensor_from_nested_list("history_mask", history_mask_padded, torch.bool, entry.device)
                history_author_indices = _tensor_from_nested_list("author_indices", history_author_indices_padded, torch.int64, entry.device)
                history_time_deltas_hours = _tensor_from_nested_list("time_deltas_hours", history_time_deltas_hours_padded, DTYPE_FLOAT, entry.device)
                history_prior_cumulative_likes = _tensor_from_nested_list("prior_cumulative_likes", history_prior_cumulative_likes_padded, torch.int64, entry.device)

                # Candidate-side ranker features are single post vectors, with an optional batch dimension.
                candidate_post_embeddings = _tensor_from_nested_list(
                    "candidate_post_embeddings", req.candidate_post_embeddings, DTYPE_FLOAT, entry.device
                )
                if candidate_post_embeddings.dim() == 1:
                    candidate_post_embeddings = candidate_post_embeddings.unsqueeze(0) # add a batch dimension of size 1 at the beginning

                candidate_author_indices_list = _get_target_author_indices_for_ranker_request(req)
                candidate_author_indices = _tensor_from_nested_list("candidate_author_dids", candidate_author_indices_list, torch.int64, entry.device)

                candidate_prior_cumulative_likes_list = _get_candidate_prior_cumulative_like_counts(req)
                candidate_prior_cumulative_likes = _tensor_from_nested_list(
                    "candidate_prior_cumulative_likes", candidate_prior_cumulative_likes_list, torch.int64, entry.device
                )

                y = entry.module.score_candidate_matrix(
                    history_embeddings, history_mask, history_time_deltas_hours,
                    candidate_post_embeddings, history_author_indices, candidate_author_indices,
                    history_prior_cumulative_likes, candidate_prior_cumulative_likes
                )
                probs = torch.sigmoid(y[0]).nan_to_num(nan=0.0)
                return probs
            case _:
                assert_never(entry.model_type)

    raise HTTPException(status_code=500, detail=f"Unsupported model type: {entry.model_type}")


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
def predict_model(model_name: str, req: request_schemas.PredictRequest = Body(...)) -> dict:
    entry = model_registry._get_entry_or_404(model_name)
    try:
        y = _predict_with_entry(entry, req)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Inference failed: {e}")
    response = {"outputs": _to_python(y), "model_type": entry.model_type, "model_uuid": entry.model_uuid}
    if entry.model_type == "user-tower":
        response["paired_post_model_uuid"] = entry.paired_post_model_uuid
    return response
