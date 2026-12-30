"""Request bodies for /models/{model_name}/predict and their validation."""

import base64
from typing import Annotated, Any, assert_never

import numpy as np
from pydantic import (
    BaseModel,
    Discriminator,
    Tag,
    model_validator,
    AwareDatetime
)

from history_features import HistoryEmbeddingsShape, classify_history_embeddings_shape
from serving_config import GE_INFERENCE_CONTENT_EMBED_DIM, GE_INFERENCE_MAX_BATCH


def _validate_single_user_history(user_history: list[list[float]]) -> int:
    first_len = len(user_history[0])
    if first_len == 0:
        raise ValueError("embedding dimension must be greater than 0")
    if GE_INFERENCE_CONTENT_EMBED_DIM:
        if not all(len(history_post) == GE_INFERENCE_CONTENT_EMBED_DIM for history_post in user_history):
            raise ValueError(f"embedding dim must be {GE_INFERENCE_CONTENT_EMBED_DIM} for all history embeddings")
    else:
        if not all(len(history_post) == first_len for history_post in user_history):
            raise ValueError(f"all history embeddings must have the same dimension as one another")
    return len(user_history)


def _validate_batched_user_history(history_embeddings: list[list[Any]]) -> list[int]:
    # have to account for the possibility of empty entries in the batch. which could be [] or [[]]
    hist_len_list = []
    if GE_INFERENCE_MAX_BATCH and len(history_embeddings) > GE_INFERENCE_MAX_BATCH:
        raise ValueError(f"batch too large! (got={len(history_embeddings)}; max={GE_INFERENCE_MAX_BATCH})")
    for user in history_embeddings:
        if not isinstance(user, list):
            raise ValueError("each user's history must be a list")
        if len(user) == 0 or (len(user) == 1 and isinstance(user[0], list) and len(user[0]) == 0):
            hist_len_list.append(0)
            continue # empty history, which is ok
        if not isinstance(user[0], list):
            raise ValueError("each (non-empty) user's history must be a list of lists")
        hist_len = _validate_single_user_history(user)
        hist_len_list.append(hist_len)
    return hist_len_list


def _validate_user_history(
    shape: HistoryEmbeddingsShape,
    history_embeddings: list[list[float]] | list[list[list[float]]],
    history_author_dids: list[str] | list[list[str]] | None
) -> int:
    """Validate history embeddings/authors and return the inferred batch size."""
    match shape:
        case "single_empty":
            if history_author_dids is None:
                return 1
            if not isinstance(history_author_dids, list):
                raise ValueError("'history_author_dids' must be a list (of strings or list of list of strings)")
            if len(history_author_dids) != 0:
                raise ValueError("when 'history_embeddings' is empty, 'history_author_dids' must also be empty")
            return 1
        case "single_history":
            hist_len = _validate_single_user_history(history_embeddings) # type: ignore
            if history_author_dids is None:
                return 1
            if not isinstance(history_author_dids, list):
                raise ValueError("'history_author_dids' must be a list (of strings or list of list of strings)")
            if len(history_author_dids) == 0 or isinstance(history_author_dids[0], list):
                raise ValueError("when 'history_embeddings' is a single history, 'history_author_dids' must be a list of strings, not a list of list of strings")
            if len(history_author_dids) != hist_len:
                raise ValueError(f"length of 'history_author_dids' must match history length ({hist_len}) when 'history_embeddings' is a single history")
            return 1
        case "batched_history":
            hist_len_list = _validate_batched_user_history(history_embeddings)
            if history_author_dids is None:
                return len(hist_len_list)
            if not isinstance(history_author_dids, list):
                raise ValueError("'history_author_dids' must be a list (of strings or list of list of strings)")
            if len(history_author_dids) == 0 or isinstance(history_author_dids[0], str):
                raise ValueError("when 'history_embeddings' is batched, 'history_author_dids' must be a list of list of strings, not a list of strings")
            if len(history_author_dids) != len(hist_len_list):
                raise ValueError(f"length of 'history_author_dids' must match batch size ({len(hist_len_list)}) when 'history_embeddings' is batched")
            if not all(len(user_hti) == hist_len for user_hti, hist_len in zip(history_author_dids, hist_len_list)):
                raise ValueError(f"length of each user's 'history_author_dids' must match that user's history length when 'history_embeddings' is batched")
            return len(hist_len_list)
        case _:
            assert_never(shape)


def _validate_liked_at_times(
    shape: HistoryEmbeddingsShape,
    history_liked_at_times: list[AwareDatetime] | list[list[AwareDatetime]]
) -> int:
    """Validate liked-at time nesting and return the inferred batch size."""
    match shape:
        case "single_empty":
            if len(history_liked_at_times) > 0:
                raise ValueError(f"History embeddings is a single empty entry but liked-at times is not empty")
            return 1
        case "single_history":
            if not isinstance(history_liked_at_times, list):
                raise ValueError("'history_liked_at_times' must be a list")
            if len(history_liked_at_times) == 0 or isinstance(history_liked_at_times[0], list):
                raise ValueError("when 'history_embeddings' is a single history, 'history_liked_at_times' must be a list of datetimes, not a list of list of datetimes")
            return 1
        case "batched_history":
            raise ValueError("'history_liked_at_times' should never be batched")
        case _:
            assert_never(shape)


def _validate_history_prior_cumulative_likes(
    shape: HistoryEmbeddingsShape,
    history_prior_cumulative_likes: list[int] | list[list[int]]
) -> int:
    """Validate prior cumulative likes nesting and return the inferred batch size."""
    match shape:
        case "single_empty":
            if len(history_prior_cumulative_likes) > 0:
                raise ValueError(f"History embeddings is a single empty entry but prior cumulative likes is not empty")
            return 1
        case "single_history":
            if not isinstance(history_prior_cumulative_likes, list):
                raise ValueError("'history_prior_cumulative_likes' must be a list")
            if len(history_prior_cumulative_likes) == 0 or isinstance(history_prior_cumulative_likes[0], list):
                raise ValueError("when 'history_embeddings' is a single history, 'history_prior_cumulative_likes' must be a list of ints, not a list of list of ints")
            return 1
        case "batched_history":
            raise ValueError("'history_prior_cumulative_likes' should never be batched")
        case _:
            assert_never(shape)


def _validate_post_embeddings(
    pe: list[float] | list[list[float]],
    author_dids: str | list[str] | None,
) -> int:
        """Validate post-tower inputs or ranker candidate-post inputs and return batch size."""
        if not isinstance(pe, list) or len(pe) == 0:
            raise ValueError("post embeddings must be a non-empty list")

        is_batched = isinstance(pe[0], list)
        if is_batched:
            batch = pe  # type: ignore[assignment]
            if GE_INFERENCE_MAX_BATCH and len(batch) > GE_INFERENCE_MAX_BATCH:
                raise ValueError(f"batch too large (max={GE_INFERENCE_MAX_BATCH})")
            d0 = len(batch[0]) if len(batch) > 0 else 0 # type: ignore
            if d0 == 0:
                raise ValueError("each post embeddings vector must be non-empty")
            if not all(isinstance(v, list) and len(v) == d0 for v in batch):
                raise ValueError("all post embeddings vectors must have the same length")
            if GE_INFERENCE_CONTENT_EMBED_DIM and d0 != GE_INFERENCE_CONTENT_EMBED_DIM:
                raise ValueError(f"expected D={GE_INFERENCE_CONTENT_EMBED_DIM}, got D={d0}")
            if author_dids is None:
                return len(batch)
            if not isinstance(author_dids, list) or len(author_dids) != len(batch):
                raise ValueError("when post embeddings are batched, author dids must be a list of the same length as the batch")
            return len(batch)
        else:
            vec = pe  # type: ignore[assignment]
            if len(vec) == 0:
                raise ValueError("post embeddings must be non-empty")
            if GE_INFERENCE_CONTENT_EMBED_DIM and len(vec) != GE_INFERENCE_CONTENT_EMBED_DIM:
                raise ValueError(f"expected D={GE_INFERENCE_CONTENT_EMBED_DIM}, got D={len(vec)}")
            if author_dids is None:
                return 1
            if not isinstance(author_dids, str):
                raise ValueError("author dids must be a single string when post_embeddings is not batched")
            return 1


# Compact embedding encoding. Callers may send an embedding matrix as a list of
# rows, each the base64 of little-endian float32 values, under the field name
# with a ``_b64`` suffix. JSON floats cost ~19 bytes and a float->text->float
# round trip each; this is ~5.3 bytes and a memcpy. Decoded float32 values are
# exactly representable as Python floats, so results are identical to sending
# the same float32 values as JSON. Only the single-user [T, D] and [B, D] forms
# are supported.
_COMPACT_EMBEDDING_FIELDS = (
    ("history_embeddings_b64", "history_embeddings"),
    ("candidate_post_embeddings_b64", "candidate_post_embeddings"),
)


def _decode_b64_rows(rows: Any, field: str) -> list[list[float]]:
    if not isinstance(rows, list) or not all(isinstance(row, str) for row in rows):
        raise ValueError(f"{field} must be a list of base64 strings")
    decoded: list[list[float]] = []
    for row in rows:
        try:
            raw = base64.b64decode(row, validate=True)
        except ValueError as exc:
            raise ValueError(f"{field} contains invalid base64") from exc
        if len(raw) % 4 != 0:
            raise ValueError(f"{field} rows must be whole float32 values")
        decoded.append(np.frombuffer(raw, dtype="<f4").astype(float).tolist())
    return decoded


def _expand_compact_embeddings(data: Any) -> Any:
    """Replace any ``*_b64`` embedding field with its decoded float form."""
    if not isinstance(data, dict):
        return data
    for compact, full in _COMPACT_EMBEDDING_FIELDS:
        if compact not in data:
            continue
        if full in data:
            raise ValueError(f"send either {full} or {compact}, not both")
        rows = data[compact]
        data = {key: value for key, value in data.items() if key != compact}
        data[full] = _decode_b64_rows(rows, compact)
    return data


class UserTowerPredictRequest(BaseModel):
    # history_embeddings: [T, D] or [B, T, D]
    history_embeddings: list[list[float]] | list[list[list[float]]]
    history_author_dids: list[str] | list[list[str]] | None = None

    @model_validator(mode="before")
    @classmethod
    def _expand_compact(cls, data: Any) -> Any:
        return _expand_compact_embeddings(data)

    @model_validator(mode="after")
    def _validate_history(self) -> "UserTowerPredictRequest":
        shape = classify_history_embeddings_shape(self.history_embeddings)
        _validate_user_history(shape, self.history_embeddings, self.history_author_dids)
        return self


class PostTowerPredictRequest(BaseModel):
    # post_embeddings: [D] or [B, D]
    post_embeddings: list[float] | list[list[float]]
    target_author_dids: str | list[str] | None = None

    @model_validator(mode="after")
    def _validate_post_inputs(self) -> "PostTowerPredictRequest":
        _validate_post_embeddings(self.post_embeddings, self.target_author_dids)
        return self


class RankerPredictRequest(BaseModel):
    # history_embeddings: [T, D] (a single user)
    history_embeddings: list[list[float]]
    history_author_dids: list[str] | None = None
    history_liked_at_times: list[AwareDatetime]
    history_prior_cumulative_likes: list[int] | None = None
    # candidate_post_embeddings: [D] or [B, D]
    candidate_post_embeddings: list[float] | list[list[float]]
    candidate_author_dids: str | list[str] | None = None
    candidate_prior_cumulative_likes: int | list[int] | None = None

    @model_validator(mode="before")
    @classmethod
    def _expand_compact(cls, data: Any) -> Any:
        return _expand_compact_embeddings(data)

    @model_validator(mode="after")
    def _validate_post_inputs(self) -> "RankerPredictRequest":
        # validate user history inputs
        shape = classify_history_embeddings_shape(self.history_embeddings)
        _validate_user_history(shape, self.history_embeddings, self.history_author_dids)
        _validate_liked_at_times(shape, self.history_liked_at_times)
        if self.history_prior_cumulative_likes is not None:
            _validate_history_prior_cumulative_likes(shape, self.history_prior_cumulative_likes)
        history_length = len(self.history_embeddings)
        if shape == "single_empty":
            history_length = 0
        if history_length != len(self.history_liked_at_times):
            raise ValueError(
                f"History length ({history_length}) must match history liked at times length ({len(self.history_liked_at_times)})"
            )
        if self.history_prior_cumulative_likes is not None and history_length != len(self.history_prior_cumulative_likes):
            raise ValueError(f"History length ({history_length}) must match history prior cumulative likes length ({len(self.history_prior_cumulative_likes)})")

        # validate candidate inputs
        num_candidates = _validate_post_embeddings(self.candidate_post_embeddings, self.candidate_author_dids)
        if self.candidate_prior_cumulative_likes is not None:
            if isinstance(self.candidate_prior_cumulative_likes, list):
                if len(self.candidate_prior_cumulative_likes) != num_candidates:
                    raise ValueError(f"Candidate prior cumulative likes length ({len(self.candidate_prior_cumulative_likes)}) must match number of candidates ({num_candidates})")
            else:
                if num_candidates != 1:
                    raise ValueError(f"Candidate prior cumulative likes is a single int but number of candidates is {num_candidates}")
        return self


def _predict_request_discriminator(value: Any) -> str:
    if isinstance(value, dict):
        has_history = "history_embeddings" in value or "history_embeddings_b64" in value
        has_candidates = (
            "candidate_post_embeddings" in value or "candidate_post_embeddings_b64" in value
        )
        if has_history and has_candidates:
            return "ranker"
        if "post_embeddings" in value:
            return "post-tower"
        if has_history:
            return "user-tower"
    raise ValueError("Request must contain one of: 'post_embeddings' or 'history_embeddings'.")


PredictRequest = Annotated[
    Annotated[UserTowerPredictRequest, Tag("user-tower")] | 
    Annotated[PostTowerPredictRequest, Tag("post-tower")] |
    Annotated[RankerPredictRequest, Tag("ranker")],
    Discriminator(_predict_request_discriminator),
]
