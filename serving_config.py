"""Settings and model types. Most settings are read once, at import; the functions read the environment when called."""

import os
from typing import Literal, assert_never, get_args

GE_INFERENCE_PREFER_CUDA = os.getenv("GE_INFERENCE_PREFER_CUDA", "1") == "1"
GE_INFERENCE_WARMUP = os.getenv("GE_INFERENCE_WARMUP", "1") == "1"

GE_INFERENCE_CONTENT_EMBED_DIM = int(os.getenv("GE_INFERENCE_CONTENT_EMBED_DIM", "0"))
if GE_INFERENCE_CONTENT_EMBED_DIM <= 0:
    raise ValueError("Must supply a valid (positive) GE_INFERENCE_CONTENT_EMBED_DIM!")

GE_INFERENCE_MAX_BATCH: int | None = int(os.getenv("GE_INFERENCE_MAX_BATCH", "0"))
if GE_INFERENCE_MAX_BATCH == 0:
    GE_INFERENCE_MAX_BATCH = None


ModelType = Literal["user-tower", "post-tower", "ranker"]
AuthorIdxType = Literal["two-tower", "ranker"]

_MODEL_TYPE_VALUES = get_args(ModelType)


def _configured_model_types() -> list[ModelType]:
    models_env = os.getenv("GE_INFERENCE_MODELS", "").strip()
    if not models_env:
        raise RuntimeError(
            "No models configured. Set GE_INFERENCE_MODELS (e.g. 'user-tower,post-tower')."
        )

    env_model_types = [model_type.strip() for model_type in models_env.split(",")]
    if len(env_model_types) > len(_MODEL_TYPE_VALUES):
        raise RuntimeError(f"Too many models configured ({len(env_model_types)}). Max is 3.")

    model_types: list[ModelType] = []
    for env_model_type in env_model_types:
        if env_model_type not in _MODEL_TYPE_VALUES:
            raise RuntimeError(f"Unsupported model type: '{env_model_type}'")
        model_types.append(env_model_type) # type: ignore[arg-type]
    return model_types


def _required_author_idx_map_names(model_types: list[ModelType]) -> list[AuthorIdxType]:
    # The two tower models share one author vocabulary; the ranker is trained with its own.
    names: list[AuthorIdxType] = []
    if "post-tower" in model_types or "user-tower" in model_types:
        names.append("two-tower")
    if "ranker" in model_types:
        names.append("ranker")
    return names


def _author_idx_map_env_var(author_idx_map_name: AuthorIdxType) -> str:
    match author_idx_map_name:
        case "two-tower":
            return "GE_INFERENCE_TWO_TOWER_AUTHOR_MAP_URI"
        case "ranker":
            return "GE_INFERENCE_RANKER_AUTHOR_MAP_URI"
        case _:
            assert_never(author_idx_map_name)


def _get_max_history_len(model_type: ModelType) -> int | None:
    # Only history-sequence models need a max history length. The post tower scores one post at a time.
    match model_type:
        case "user-tower":
            env_var_name = "GE_INFERENCE_TWO_TOWER_MAX_HISTORY_LEN"
        case "ranker":
            env_var_name = "GE_INFERENCE_RANKER_MAX_HISTORY_LEN"
        case "post-tower":
            env_var_name = None
        case _:
            assert_never(model_type)

    if env_var_name is None:
        return None
    else:
        max_history_len = int(os.getenv(env_var_name, "0")) 
        if max_history_len <= 0:
            raise ValueError(f"Must supply a valid (positive) {env_var_name}!")
        return max_history_len
