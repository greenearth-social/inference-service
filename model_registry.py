"""Loads the models and author maps, and holds them for the other modules.

Everything that changes at runtime lives here. Loading holds _models_lock; reads take no lock.
Loading rebinds these names, so read them as model_registry._models etc.: `from model_registry import _models`
would keep the value from before loading.
"""

import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any, get_args
from urllib.parse import urlparse

import torch
from fastapi import HTTPException

from history_features import AUTHOR_PAD_IDX, AUTHOR_UNK_IDX
from serving_config import (
    GE_INFERENCE_CONTENT_EMBED_DIM,
    GE_INFERENCE_PREFER_CUDA,
    GE_INFERENCE_WARMUP,
    AuthorIdxType,
    ModelType,
    _author_idx_map_env_var,
    _configured_model_types,
    _get_max_history_len,
    _required_author_idx_map_names,
)

logger = logging.getLogger(__name__)

DTYPE_FLOAT = torch.float32


# -------------------------
# State
# -------------------------
@dataclass
class LoadedModel:
    model_type: ModelType
    configured_model_uri: str | None = None

    module: torch.jit.ScriptModule | None = None
    device: torch.device | None = None
    resolved_model_path: str | None = None
    resolved_model_id: str | None = None
    model_uuid: str | None = None
    # Pairing belongs to the loaded user tower, including user-only deployments.
    paired_post_model_uuid: str | None = None
    max_history_len: int | None = None

    load_error: str | None = None
    load_started_at: float | None = None
    load_finished_at: float | None = None


_models_lock = threading.Lock()
_models_initialized = False
_models_init_error: str | None = None
_models: dict[str, LoadedModel] = {}


@dataclass
class AuthorIdxMap:
    name: str
    uri: str
    idx_by_did: dict[str, int] | None = None
    load_error: str | None = None
    load_started_at: float | None = None
    load_finished_at: float | None = None
    resolved_path: str | None = None


_author_idx_maps_init_error: str | None = None
_author_idx_maps_initialized = False
_author_idx_maps: dict[str, AuthorIdxMap] = {}


# -------------------------
# Helpers
# -------------------------
def _choose_device() -> torch.device:
    if GE_INFERENCE_PREFER_CUDA and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _find_model_file(path: str) -> str:
    if os.path.isfile(path):
        return path
    raise RuntimeError(f"Model path is not a file: {path}")


def _download_gcs_uri_to_local(gs_uri: str) -> str:
    """
    Download a single GCS object (gs://bucket/path) to a local cache and return its path.
    Uses Application Default Credentials.
    """
    parsed = urlparse(gs_uri)
    if parsed.scheme != "gs":
        raise ValueError(f"Expected gs:// URI, got: {gs_uri}")

    bucket_name = parsed.netloc
    blob_name = parsed.path.lstrip("/")
    if not bucket_name or not blob_name:
        raise ValueError(f"Invalid gs:// URI (missing bucket or object): {gs_uri}")

    model_cache_dir = os.getenv("GE_INFERENCE_MODEL_CACHE_DIR", "/tmp/model_cache")
    os.makedirs(model_cache_dir, exist_ok=True)

    blob_basename = os.path.basename(blob_name) or "model"
    key = sha256(gs_uri.encode("utf-8")).hexdigest()[:16]
    local_path = os.path.join(model_cache_dir, f"{key}-{blob_basename}")

    if os.path.exists(local_path):
        return local_path

    # Import lazily so non-GCS paths don't require this dependency at import time.
    from google.cloud import storage  # type: ignore[import-not-found]

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)
    # Known bug, inference-service#50: an interrupted download leaves a partial file here, and retries use it.
    blob.download_to_filename(local_path)

    return local_path


def _load_manifest(uri: str) -> dict:
    """Load the {model_type}_serving_manifest.json from a local path or GCS URI."""
    import json
    path = _download_gcs_uri_to_local(uri) if uri.startswith("gs://") else uri
    with open(path) as f:
        return json.load(f)


def _resolve_author_idx_map_file(author_idx_map_uri: str) -> str:
    parsed = urlparse(author_idx_map_uri)
    if parsed.scheme == "gs":
        return _find_model_file(_download_gcs_uri_to_local(author_idx_map_uri))
    return _find_model_file(author_idx_map_uri)


def _load_author_idx_map_from_parquet(path: str) -> dict[str, int]:
    import pyarrow.parquet as pq

    try:
        table = pq.read_table(path, columns=["author_did", "author_idx"])
    except Exception as e:
        raise RuntimeError(f"Failed to read author idx map parquet '{path}': {e}")

    author_dids = table["author_did"].to_pylist()
    author_idxs = table["author_idx"].to_pylist()
    if len(author_dids) != len(author_idxs):
        raise ValueError("author idx map columns have mismatched lengths")

    author_idx_by_did: dict[str, int] = {}
    for raw_author_did, raw_author_idx in zip(author_dids, author_idxs):
        if raw_author_did is None:
            raise ValueError("author idx map contains a null author_did")
        if raw_author_idx is None:
            raise ValueError(f"author idx map contains a null author_idx for author_did='{raw_author_did}'")

        author_did = str(raw_author_did)
        if author_did == "":
            raise ValueError("author idx map contains an empty author_did")
        if author_did in author_idx_by_did:
            raise ValueError(f"author idx map contains duplicate author_did='{author_did}'")

        author_idx = int(raw_author_idx)
        if author_idx < 0:
            raise ValueError(f"author idx map contains a negative author_idx for author_did='{author_did}'")

        author_idx_by_did[author_did] = author_idx

    return author_idx_by_did


def _load_single_author_idx_map(author_idx_map: AuthorIdxMap) -> None:
    try:  
        if author_idx_map.idx_by_did is not None:
            return
        if author_idx_map.load_started_at is not None and author_idx_map.load_finished_at is None:
            return
        
        author_idx_map.load_started_at = time.time()
        author_idx_map.resolved_path = _resolve_author_idx_map_file(author_idx_map.uri)
        author_idx_map.idx_by_did = _load_author_idx_map_from_parquet(author_idx_map.resolved_path)
        author_idx_map.load_error = None
        logger.info(
            "%s author idx map loaded | source=%s | path=%s | entries=%s",
            author_idx_map.name,
            author_idx_map.uri,
            author_idx_map.resolved_path,
            len(author_idx_map.idx_by_did),
        )
    except Exception as e:
        author_idx_map.idx_by_did = None
        author_idx_map.load_error = str(e)
        logger.exception(
            "%s author idx map load failed | source=%s | error=%s",
            author_idx_map.name,
            author_idx_map.uri,
            e
        )
    finally:
        author_idx_map.load_finished_at = time.time()


def _author_idx_map_ready(author_idx_map_name: AuthorIdxType) -> bool:
    author_idx_map = _author_idx_maps.get(author_idx_map_name)
    return (
        author_idx_map is not None and
        author_idx_map.idx_by_did is not None and
        author_idx_map.load_error is None
    )


def _ensure_author_idx_maps_loaded() -> None:
    global _author_idx_maps, _author_idx_maps_initialized, _author_idx_maps_init_error

    with _models_lock:
        try:
            required_author_idx_map_names = _required_author_idx_map_names(_configured_model_types())
            if _author_idx_maps_initialized and all(_author_idx_map_ready(name) for name in required_author_idx_map_names):
                return

            # Only the maps required by configured models are mandatory.
            for author_idx_map_name in required_author_idx_map_names:
                if author_idx_map_name not in _author_idx_maps:
                    env_var = _author_idx_map_env_var(author_idx_map_name)
                    author_idx_map_uri = os.getenv(env_var, "").strip()
                    if author_idx_map_uri == "":
                        raise ValueError(f"Must supply a valid {env_var}!")

                    _author_idx_maps[author_idx_map_name] = AuthorIdxMap(name=author_idx_map_name, uri=author_idx_map_uri)

                _load_single_author_idx_map(_author_idx_maps[author_idx_map_name])

            _author_idx_maps_init_error = None
            _author_idx_maps_initialized = all(_author_idx_map_ready(name) for name in required_author_idx_map_names)
        except Exception as e:
            _author_idx_maps_init_error = str(e)
            _author_idx_maps_initialized = False
            logger.exception("Author idx map init failed: %s", e)


def _format_timestamp(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


def _warmup_entry(entry: LoadedModel) -> None:
    """Best-effort warmup to initialize CUDA context and validate the forward pass."""
    if entry.device is None or entry.module is None:
        return
    device = entry.device
    model = entry.module
    if device.type != "cuda":
        return
    if not GE_INFERENCE_WARMUP:
        return

    with torch.inference_mode():
        # Keep warmup short.
        if entry.model_type == "post-tower":
            if GE_INFERENCE_CONTENT_EMBED_DIM <= 0:
                return
            post_embeddings = torch.zeros((1, GE_INFERENCE_CONTENT_EMBED_DIM), dtype=DTYPE_FLOAT, device=device)
            candidate_author_indices = torch.tensor([AUTHOR_UNK_IDX], dtype=torch.int64, device=device)
            _ = model(post_embeddings, candidate_author_indices)
            return

        if entry.model_type == "user-tower":
            if GE_INFERENCE_CONTENT_EMBED_DIM <= 0:
                return
            if entry.max_history_len is None:
                return
            history_embeddings = torch.zeros(
                (1, entry.max_history_len, GE_INFERENCE_CONTENT_EMBED_DIM), dtype=DTYPE_FLOAT, device=device
            )
            history_mask = torch.ones((1, entry.max_history_len), dtype=torch.bool, device=device)
            history_author_indices = torch.tensor([[AUTHOR_PAD_IDX] * entry.max_history_len], dtype=torch.int64, device=device)
            _ = model(history_embeddings, history_mask, history_author_indices)
            return
        
        if entry.model_type == "ranker":
            if GE_INFERENCE_CONTENT_EMBED_DIM <= 0:
                return
            if entry.max_history_len is None:
                return
            history_embeddings = torch.zeros(
                (1, entry.max_history_len, GE_INFERENCE_CONTENT_EMBED_DIM), dtype=DTYPE_FLOAT, device=device
            )
            history_mask = torch.ones((1, entry.max_history_len), dtype=torch.bool, device=device)
            history_author_indices = torch.tensor([[AUTHOR_PAD_IDX] * entry.max_history_len], dtype=torch.int64, device=device)
            history_liked_at_hour_deltas = torch.zeros((1, entry.max_history_len), dtype=DTYPE_FLOAT, device=device)
            history_prior_cumulative_likes = torch.zeros((1, entry.max_history_len), dtype=torch.int64, device=device)
            candidate_post_embeddings = torch.zeros((1, GE_INFERENCE_CONTENT_EMBED_DIM), dtype=DTYPE_FLOAT, device=device)
            candidate_author_indices = torch.tensor([AUTHOR_UNK_IDX], dtype=torch.int64, device=device)
            candidate_prior_cumulative_likes = torch.zeros((1,), dtype=torch.int64, device=device)
            _ = model.score_candidate_matrix(
                history_embeddings, history_mask, history_liked_at_hour_deltas,
                candidate_post_embeddings, history_author_indices, candidate_author_indices,
                history_prior_cumulative_likes, candidate_prior_cumulative_likes,
            )
            return


def _init_registry() -> None:
    global _models_initialized, _models_init_error, _models
    if _models_initialized:
        return

    with _models_lock:
        if _models_initialized:
            return

        try:
            models: dict[str, LoadedModel] = {}
            configured_model_types = _configured_model_types()

            two_tower_manifest_uri = os.getenv("GE_INFERENCE_TWO_TOWER_MANIFEST_URI", "").strip()
            if not two_tower_manifest_uri:
                raise RuntimeError(
                    "GE_INFERENCE_TWO_TOWER_MANIFEST_URI is required — set it to the GCS URI or local path of "
                    "the two_tower_serving_manifest.json produced by training."
                )

            two_tower_manifest = _load_manifest(two_tower_manifest_uri)
            post_tower_uri = two_tower_manifest["post_tower_uri"]
            post_tower_uuid = two_tower_manifest["post_tower_clearml_model_id"]
            user_tower_uri = two_tower_manifest["user_tower_uri"]
            user_tower_uuid = two_tower_manifest["user_tower_clearml_model_id"]

            model_metadata = {"post-tower": (post_tower_uri, post_tower_uuid), "user-tower": (user_tower_uri, user_tower_uuid)}

            if "ranker" in configured_model_types:
                ranker_manifest_uri = os.getenv("GE_INFERENCE_RANKER_MANIFEST_URI", "").strip()
                if not ranker_manifest_uri:
                    raise RuntimeError(
                        "GE_INFERENCE_RANKER_MANIFEST_URI is required — set it to the GCS URI or local path of "
                        "the ranker_serving_manifest.json produced by training."
                    )

                ranker_manifest = _load_manifest(ranker_manifest_uri)
                ranker_uri = ranker_manifest["ranker_uri"]
                ranker_uuid = ranker_manifest["ranker_clearml_model_id"]

                model_metadata["ranker"] = (ranker_uri, ranker_uuid)

            seen: set[ModelType] = set()
            for model_type in configured_model_types:
                if model_type in seen:
                    continue
                seen.add(model_type)

                if model_type not in model_metadata:
                    raise RuntimeError(f"Model type '{model_type}' is not supported by manifest loading yet.")
                uri, model_uuid = model_metadata[model_type]

                models[model_type] = LoadedModel(
                    model_type=model_type,
                    configured_model_uri=uri,
                    model_uuid=model_uuid,
                    paired_post_model_uuid=post_tower_uuid if model_type == "user-tower" else None,
                )

            _models = models
            _models_init_error = None
        except Exception as e:
            _models = {}
            _models_init_error = str(e)
        finally:
            # Known bug, inference-service#49: set after a failure too, so a brief GCS error is never retried.
            _models_initialized = True


def _resolve_model_file(entry: LoadedModel) -> tuple[str, str | None]:
    if not entry.configured_model_uri:
        raise RuntimeError(f"Model '{entry.model_type}' is missing a source (no URI in its manifest)")
    parsed = urlparse(entry.configured_model_uri)
    if parsed.scheme == "gs":
        model_file = _find_model_file(_download_gcs_uri_to_local(entry.configured_model_uri))
    else:
        model_file = _find_model_file(entry.configured_model_uri)
    # The URI carries no model ID, so /ready and /models always report model_id as null.
    return model_file, None


def _load_entry(entry: LoadedModel) -> None:
    device = _choose_device()
    entry.max_history_len = _get_max_history_len(entry.model_type)
    model_file, model_id = _resolve_model_file(entry)

    m = torch.jit.load(model_file, map_location=device)
    m.eval()
    if entry.model_type == "ranker" and not callable(getattr(m, "score_candidate_matrix", None)):
        raise RuntimeError("Ranker model artifact must expose score_candidate_matrix")

    entry.module = m
    entry.device = device
    entry.resolved_model_path = model_file
    entry.resolved_model_id = model_id

    _warmup_entry(entry)

    logger.info(
        "Model loaded | type=%s | model_id=%s | model_path=%s | device=%s",
        entry.model_type,
        model_id,
        model_file,
        device,
    )


def ensure_models_loaded() -> None:
    """Concurrency-safe, idempotent load of all configured models."""
    _init_registry()
    _ensure_author_idx_maps_loaded()
    if _models_init_error is not None:
        logger.error("Model registry init failed: %s", _models_init_error)
        return

    with _models_lock:
        for entry in _models.values():
            if entry.module is not None:
                continue
            if entry.load_started_at is not None and entry.load_finished_at is None:
                continue

            entry.load_started_at = time.time()
            try:
                _load_entry(entry)
                entry.load_error = None
            except Exception as e:
                entry.load_error = str(e)
                logger.exception("Model load failed | type=%s | error=%s", entry.model_type, entry.load_error)
            finally:
                entry.load_finished_at = time.time()


def _get_entry_or_404(model_name: str) -> LoadedModel:
    _init_registry()
    if _models_init_error is not None:
        raise HTTPException(status_code=500, detail=f"Model registry init failed: {_models_init_error}")

    entry = _models.get(model_name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_name}'")
    return entry


def _require_ready(entry: LoadedModel) -> None:
    # Known bug, inference-service#49: returns without retrying an author map that failed to load.
    if entry.module is not None and entry.device is not None:
        return
    ensure_models_loaded()
    if entry.module is None or entry.device is None:
        raise HTTPException(
            status_code=503,
            detail={"model_type": entry.model_type, "ready": False, "load_error": entry.load_error},
        )


def _current_required_author_idx_map_names() -> list[AuthorIdxType]:
    if _models:
        return _required_author_idx_map_names([entry.model_type for entry in _models.values()])
    try:
        return _required_author_idx_map_names(_configured_model_types())
    except Exception:
        return [name for name in get_args(AuthorIdxType) if name in _author_idx_maps] # type: ignore[misc]


def _get_author_idx_map_summary(author_idx_map_name: AuthorIdxType) -> dict[str, Any]:
    author_idx_map = _author_idx_maps.get(author_idx_map_name)
    is_ready = _author_idx_map_ready(author_idx_map_name)
    num_entries = None
    if author_idx_map is not None and author_idx_map.idx_by_did is not None:
        num_entries = len(author_idx_map.idx_by_did)
    return {
        "ready": is_ready,
        "uri": author_idx_map.uri if author_idx_map is not None else os.getenv(_author_idx_map_env_var(author_idx_map_name), "").strip() or None,
        "resolved_path": author_idx_map.resolved_path if author_idx_map is not None else None,
        "num_entries": num_entries,
        "load_error": author_idx_map.load_error if author_idx_map is not None else _author_idx_maps_init_error,
        "load_started_at": _format_timestamp(author_idx_map.load_started_at if author_idx_map is not None else None),
        "load_finished_at": _format_timestamp(author_idx_map.load_finished_at if author_idx_map is not None else None),
    }


def _get_author_idx_maps_summary() -> dict[str, dict[str, Any]]:
    return {
        author_idx_map_name: _get_author_idx_map_summary(author_idx_map_name)
        for author_idx_map_name in _current_required_author_idx_map_names()
    }
