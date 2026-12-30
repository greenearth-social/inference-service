from unittest.mock import Mock

import pytest

from test_support import _freeze_app_now, _liked_at, _set_author_idx_map


def test_predict_with_entry_user_tower_uses_padded_history_and_mask(app_request, monkeypatch):
    captured = {}

    def fake_pad(*, history_embeddings, max_history_len, embed_dim, author_indices, time_deltas_hours=None, prior_cumulative_likes=None):
        captured["pad_args"] = {
            "history_embeddings": history_embeddings,
            "max_history_len": max_history_len,
            "embed_dim": embed_dim,
            "author_indices": author_indices,
            "time_deltas_hours": time_deltas_hours,
            "prior_cumulative_likes": prior_cumulative_likes,
        }
        return (
            [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
            [[True, False]],
            [[7, 0]],
            [[0.0, 0.0]],
            [[0, 0]],
        )

    def user_model(history_embeddings, history_mask, author_indices):
        captured["model_inputs"] = {
            "history_embeddings": history_embeddings.value,
            "history_mask": history_mask.value,
            "author_indices": author_indices.value,
        }
        return app_request.torch.Tensor([[42.0]])

    monkeypatch.setattr(app_request.prediction, "get_padded_embedding_history_and_mask_batched", fake_pad)
    _set_author_idx_map(app_request, monkeypatch, {"author-1": 7, "author-2": 8})

    entry = app_request.model_registry.LoadedModel(model_type="user-tower")
    entry.module = user_model
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 8

    req = app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]],
        history_author_dids=["author-1", "author-2"],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["pad_args"]["history_embeddings"] == [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]]
    assert captured["pad_args"]["max_history_len"] == entry.max_history_len
    assert captured["pad_args"]["embed_dim"] == app_request.GE_INFERENCE_CONTENT_EMBED_DIM
    assert captured["pad_args"]["author_indices"] == [7, 8]
    assert captured["pad_args"]["time_deltas_hours"] is None
    assert captured["pad_args"]["prior_cumulative_likes"] is None
    assert captured["model_inputs"]["history_embeddings"] == [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]
    assert captured["model_inputs"]["history_mask"] == [[True, False]]
    assert captured["model_inputs"]["author_indices"] == [[7, 0]]
    assert out.tolist() == [[42.0]]


def test_predict_with_entry_user_tower_uses_real_padding_for_author_indices(app_request, monkeypatch):
    captured = {}

    def user_model(history_embeddings, history_mask, author_indices):
        captured["history_embeddings"] = history_embeddings.value
        captured["history_mask"] = history_mask.value
        captured["author_indices"] = author_indices.value
        return app_request.torch.Tensor([[42.0]])

    _set_author_idx_map(app_request, monkeypatch, {"author-1": 7})

    entry = app_request.model_registry.LoadedModel(model_type="user-tower")
    entry.module = user_model
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 8

    req = app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]],
        history_author_dids=["author-1", "unknown-author"],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["history_embeddings"] == [
        [
            [9.0, 8.0, 7.0],
            [6.0, 5.0, 4.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    ]
    assert captured["history_mask"] == [[True, True, False, False, False, False, False, False]]
    assert captured["author_indices"] == [[7, app_request.prediction.AUTHOR_UNK_IDX, 0, 0, 0, 0, 0, 0]]
    assert out.tolist() == [[42.0]]


def test_predict_with_entry_user_tower_defaults_missing_author_dids_to_unknown(app_request, monkeypatch):
    captured = {}

    def user_model(history_embeddings, history_mask, author_indices):
        captured["history_embeddings"] = history_embeddings.value
        captured["history_mask"] = history_mask.value
        captured["author_indices"] = author_indices.value
        return app_request.torch.Tensor([[42.0]])

    monkeypatch.setattr(app_request.model_registry, "_author_idx_maps", {})

    entry = app_request.model_registry.LoadedModel(model_type="user-tower")
    entry.module = user_model
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 8

    req = app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["history_embeddings"] == [
        [
            [9.0, 8.0, 7.0],
            [6.0, 5.0, 4.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ]
    ]
    assert captured["history_mask"] == [[True, True, False, False, False, False, False, False]]
    assert captured["author_indices"] == [[
        app_request.prediction.AUTHOR_UNK_IDX,
        app_request.prediction.AUTHOR_UNK_IDX,
        0,
        0,
        0,
        0,
        0,
        0,
    ]]
    assert out.tolist() == [[42.0]]


def test_predict_with_entry_post_tower_coerces_unbatched_vectors(app_request, monkeypatch):
    captured = {}

    def post_model(post_embeddings, author_indices):
        captured["post_embeddings"] = post_embeddings.value
        captured["author_indices"] = author_indices.value
        return app_request.torch.Tensor([[2.0]])

    _set_author_idx_map(app_request, monkeypatch, {"author-1": 7})

    entry = app_request.model_registry.LoadedModel(model_type="post-tower")
    entry.module = post_model
    entry.device = app_request.torch.device("cpu")

    req = app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0], target_author_dids="author-1")
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["post_embeddings"] == [[1.0, 2.0, 3.0]]
    assert captured["author_indices"] == [7]
    assert out.tolist() == [[2.0]]


def test_predict_with_entry_post_tower_defaults_missing_author_dids_to_unknown(app_request, monkeypatch):
    captured = {}

    def post_model(post_embeddings, author_indices):
        captured["post_embeddings"] = post_embeddings.value
        captured["author_indices"] = author_indices.value
        return app_request.torch.Tensor([[2.0], [3.0]])

    monkeypatch.setattr(app_request.model_registry, "_author_idx_maps", {})

    entry = app_request.model_registry.LoadedModel(model_type="post-tower")
    entry.module = post_model
    entry.device = app_request.torch.device("cpu")

    req = app_request.request_schemas.PostTowerPredictRequest(
        post_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["post_embeddings"] == [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    assert captured["author_indices"] == [app_request.prediction.AUTHOR_UNK_IDX, app_request.prediction.AUTHOR_UNK_IDX]
    assert out.tolist() == [[2.0], [3.0]]


def test_get_time_deltas_hours_handles_single_and_batched_times(app_request, monkeypatch):
    _freeze_app_now(app_request, monkeypatch)

    assert app_request.prediction._get_time_deltas_hours([_liked_at(1), _liked_at(2.5)]) == [1.0, 2.5]
    assert app_request.prediction._get_time_deltas_hours([[], [_liked_at(3)]]) == [[], [3.0]]


def test_predict_with_entry_ranker_passes_history_candidate_and_time_delta_inputs(app_request, monkeypatch):
    captured = {}
    _freeze_app_now(app_request, monkeypatch)

    def fake_pad(*, history_embeddings, max_history_len, embed_dim, author_indices, time_deltas_hours=None, prior_cumulative_likes=None):
        captured["pad_args"] = {
            "history_embeddings": history_embeddings,
            "max_history_len": max_history_len,
            "embed_dim": embed_dim,
            "author_indices": author_indices,
            "time_deltas_hours": time_deltas_hours,
            "prior_cumulative_likes": prior_cumulative_likes,
        }
        return (
            [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
            [[True, False]],
            [[12, 0]],
            [[2.0, 0.0]],
            [[10, 0]],
        )

    class RankerModel:
        def score_candidate_matrix(
            self,
            history_embeddings,
            history_mask,
            history_time_deltas_hours,
            candidate_post_embeddings,
            history_author_indices,
            candidate_author_indices,
            history_prior_cumulative_likes,
            candidate_prior_cumulative_likes,
        ):
            captured["model_inputs"] = {
                "history_embeddings": history_embeddings.value,
                "history_mask": history_mask.value,
                "history_time_deltas_hours": history_time_deltas_hours.value,
                "candidate_post_embeddings": candidate_post_embeddings.value,
                "history_author_indices": history_author_indices.value,
                "candidate_author_indices": candidate_author_indices.value,
                "history_prior_cumulative_likes": history_prior_cumulative_likes.value,
                "candidate_prior_cumulative_likes": candidate_prior_cumulative_likes.value,
            }
            return app_request.torch.Tensor([[0.75, 0.5]])

    monkeypatch.setattr(app_request.prediction, "get_padded_embedding_history_and_mask_batched", fake_pad)
    _set_author_idx_map(app_request, monkeypatch, {"history-author": 12, "candidate-author": 13}, name="ranker")

    entry = app_request.model_registry.LoadedModel(model_type="ranker")
    entry.module = RankerModel()
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 6

    req = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]],
        history_author_dids=["history-author", "unknown-history-author"],
        history_liked_at_times=[_liked_at(2), _liked_at(4)],
        history_prior_cumulative_likes=[10, 20],
        candidate_post_embeddings=[[3.0, 2.0, 1.0], [4.0, 5.0, 6.0]],
        candidate_author_dids=["candidate-author", "unknown-candidate-author"],
        candidate_prior_cumulative_likes=[30, 40],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["pad_args"]["history_embeddings"] == [[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]]
    assert captured["pad_args"]["max_history_len"] == entry.max_history_len
    assert captured["pad_args"]["embed_dim"] == app_request.GE_INFERENCE_CONTENT_EMBED_DIM
    assert captured["pad_args"]["author_indices"] == [12, app_request.prediction.AUTHOR_UNK_IDX]
    assert captured["pad_args"]["time_deltas_hours"] == [2.0, 4.0]
    assert captured["pad_args"]["prior_cumulative_likes"] == [10, 20]
    assert captured["model_inputs"]["history_embeddings"] == [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]]
    assert captured["model_inputs"]["history_mask"] == [[True, False]]
    assert captured["model_inputs"]["history_time_deltas_hours"] == [[2.0, 0.0]]
    assert captured["model_inputs"]["candidate_post_embeddings"] == [[3.0, 2.0, 1.0], [4.0, 5.0, 6.0]]
    assert captured["model_inputs"]["history_author_indices"] == [[12, 0]]
    assert captured["model_inputs"]["candidate_author_indices"] == [13, app_request.prediction.AUTHOR_UNK_IDX]
    assert captured["model_inputs"]["history_prior_cumulative_likes"] == [[10, 0]]
    assert captured["model_inputs"]["candidate_prior_cumulative_likes"] == [30, 40]
    assert out.tolist() == pytest.approx([0.6791786992, 0.6224593312])


def test_predict_with_entry_ranker_defaults_missing_author_dids_to_unknown(app_request, monkeypatch):
    captured = {}
    _freeze_app_now(app_request, monkeypatch)
    monkeypatch.setattr(app_request.model_registry, "_author_idx_maps", {})

    class RankerModel:
        def score_candidate_matrix(
            self,
            history_embeddings,
            history_mask,
            history_time_deltas_hours,
            candidate_post_embeddings,
            history_author_indices,
            candidate_author_indices,
            history_prior_cumulative_likes,
            candidate_prior_cumulative_likes,
        ):
            captured["history_embeddings"] = history_embeddings.value
            captured["history_mask"] = history_mask.value
            captured["history_time_deltas_hours"] = history_time_deltas_hours.value
            captured["candidate_post_embeddings"] = candidate_post_embeddings.value
            captured["history_author_indices"] = history_author_indices.value
            captured["candidate_author_indices"] = candidate_author_indices.value
            captured["history_prior_cumulative_likes"] = history_prior_cumulative_likes.value
            captured["candidate_prior_cumulative_likes"] = candidate_prior_cumulative_likes.value
            return app_request.torch.Tensor([[0.25]])

    entry = app_request.model_registry.LoadedModel(model_type="ranker")
    entry.module = RankerModel()
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 3

    req = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0]],
        history_liked_at_times=[_liked_at(1.5)],
        candidate_post_embeddings=[3.0, 2.0, 1.0],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["history_embeddings"] == [[[9.0, 8.0, 7.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    assert captured["history_mask"] == [[True, False, False]]
    assert captured["history_time_deltas_hours"] == [[1.5, 0.0, 0.0]]
    assert captured["candidate_post_embeddings"] == [[3.0, 2.0, 1.0]]
    assert captured["history_author_indices"] == [[app_request.prediction.AUTHOR_UNK_IDX, 0, 0]]
    assert captured["candidate_author_indices"] == [app_request.prediction.AUTHOR_UNK_IDX]
    assert captured["history_prior_cumulative_likes"] == [[0, 0, 0]]
    assert captured["candidate_prior_cumulative_likes"] == [0]
    assert out.tolist() == pytest.approx([0.5621765009])


def test_predict_with_entry_ranker_scores_empty_history_against_multiple_candidates(app_request, monkeypatch):
    captured = {}
    _freeze_app_now(app_request, monkeypatch)
    monkeypatch.setattr(app_request.model_registry, "_author_idx_maps", {})

    class RankerModel:
        def score_candidate_matrix(
            self,
            history_embeddings,
            history_mask,
            history_time_deltas_hours,
            candidate_post_embeddings,
            history_author_indices,
            candidate_author_indices,
            history_prior_cumulative_likes,
            candidate_prior_cumulative_likes,
        ):
            captured["history_embeddings"] = history_embeddings.value
            captured["history_mask"] = history_mask.value
            captured["history_time_deltas_hours"] = history_time_deltas_hours.value
            captured["candidate_post_embeddings"] = candidate_post_embeddings.value
            captured["history_author_indices"] = history_author_indices.value
            captured["candidate_author_indices"] = candidate_author_indices.value
            captured["history_prior_cumulative_likes"] = history_prior_cumulative_likes.value
            captured["candidate_prior_cumulative_likes"] = candidate_prior_cumulative_likes.value
            return app_request.torch.Tensor([[0.25, 0.75]])

    entry = app_request.model_registry.LoadedModel(model_type="ranker")
    entry.module = RankerModel()
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 3

    req = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[]],
        history_author_dids=[],
        history_liked_at_times=[],
        candidate_post_embeddings=[[3.0, 2.0, 1.0], [4.0, 5.0, 6.0]],
    )
    out = app_request.prediction._predict_with_entry(entry, req)

    assert captured["history_embeddings"] == [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    assert captured["history_mask"] == [[False, False, False]]
    assert captured["history_time_deltas_hours"] == [[0.0, 0.0, 0.0]]
    assert captured["candidate_post_embeddings"] == [[3.0, 2.0, 1.0], [4.0, 5.0, 6.0]]
    assert captured["history_author_indices"] == [[app_request.model_registry.AUTHOR_PAD_IDX, app_request.model_registry.AUTHOR_PAD_IDX, app_request.model_registry.AUTHOR_PAD_IDX]]
    assert captured["candidate_author_indices"] == [app_request.prediction.AUTHOR_UNK_IDX, app_request.prediction.AUTHOR_UNK_IDX]
    assert captured["history_prior_cumulative_likes"] == [[0, 0, 0]]
    assert captured["candidate_prior_cumulative_likes"] == [0, 0]
    assert out.tolist() == pytest.approx([0.5621765009, 0.6791786992])


def test_predict_with_entry_ranker_probabilities_do_not_depend_on_other_candidate_logits(app_request, monkeypatch):
    monkeypatch.setattr(app_request.model_registry, "_author_idx_maps", {})
    entry = app_request.model_registry.LoadedModel(model_type="ranker")
    entry.module = Mock()
    entry.module.score_candidate_matrix.side_effect = [
        app_request.torch.Tensor([[2.0]]),
        app_request.torch.Tensor([[-2.0, 0.0, 2.0]]),
    ]
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 3

    single_candidate = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0]],
        history_liked_at_times=[_liked_at(1)],
        candidate_post_embeddings=[[3.0, 2.0, 1.0]],
    )
    multiple_candidates = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[9.0, 8.0, 7.0]],
        history_liked_at_times=[_liked_at(1)],
        candidate_post_embeddings=[[7.0, 8.0, 9.0], [4.0, 5.0, 6.0], [3.0, 2.0, 1.0]],
    )

    single_scores = app_request.prediction._predict_with_entry(entry, single_candidate).tolist()
    multiple_scores = app_request.prediction._predict_with_entry(entry, multiple_candidates).tolist()

    # BCE logits have absolute probabilities; adding candidates must not rescale them.
    assert single_scores == pytest.approx([0.8807970780])
    assert multiple_scores == pytest.approx([0.1192029220, 0.5, 0.8807970780])
    assert single_scores[0] == multiple_scores[2]


def test_predict_with_entry_rejects_request_type_mismatch(app_request):
    entry = app_request.model_registry.LoadedModel(model_type="user-tower")
    entry.module = Mock()
    entry.device = app_request.torch.device("cpu")

    req = app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0], target_author_dids="author-1")

    with pytest.raises(app_request.HTTPException) as exc_info:
        app_request.prediction._predict_with_entry(entry, req)

    assert exc_info.value.status_code == 422
    assert "expects a user-tower request body" in str(exc_info.value.detail)


def test_predict_with_entry_rejects_ranker_request_type_mismatch(app_request):
    entry = app_request.model_registry.LoadedModel(model_type="ranker")
    entry.module = Mock()
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 6

    req = app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0], target_author_dids="author-1")

    with pytest.raises(app_request.HTTPException) as exc_info:
        app_request.prediction._predict_with_entry(entry, req)

    assert exc_info.value.status_code == 422
    assert "expects a ranker request body" in str(exc_info.value.detail)
