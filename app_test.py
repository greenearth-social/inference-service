from unittest.mock import Mock

import pytest

from test_support import (
    DEFAULT_RANKER_AUTHOR_IDX_MAP_URI,
    SAMPLE_MANIFEST,
    _load_app_module,
    _set_author_idx_map,
    _write_manifest,
)


def test_predict_model_ranker_replaces_nan_with_zero_and_bounds_infinities(app_request, monkeypatch):
    monkeypatch.setattr(app_request.request_schemas, "GE_INFERENCE_MAX_BATCH", 4)
    entry = app_request.model_registry.LoadedModel(model_type="ranker")
    entry.module = Mock()
    entry.module.score_candidate_matrix.return_value = app_request.torch.Tensor(
        [[float("nan"), float("-inf"), 0.0, float("inf")]]
    )
    entry.device = app_request.torch.device("cpu")
    entry.max_history_len = 3
    monkeypatch.setattr(app_request.model_registry, "_get_entry_or_404", lambda _name: entry)
    req = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[],
        history_liked_at_times=[],
        candidate_post_embeddings=[[1.0, 2.0, 3.0] for _ in range(4)],
    )

    response = app_request.predict_model("ranker", req)

    assert response["outputs"] == [0.0, 0.0, 0.5, 1.0]
    # Non-finite model outputs must not prevent the whole response from being serialized.
    assert app_request.JSONResponse(response).status_code == 200


def test_user_only_prediction_retains_loaded_manifest_pair_across_revisions(tmp_path, monkeypatch):
    revisions = []
    for revision, post_uuid in [("old", "post-old"), ("new", "post-new")]:
        manifest = {
            **SAMPLE_MANIFEST,
            "post_tower_clearml_model_id": post_uuid,
        }
        app = _load_app_module(f"inference_service_pair_{revision}_tests", model_types="user-tower")
        monkeypatch.setenv("GE_INFERENCE_TWO_TOWER_MANIFEST_URI", _write_manifest(tmp_path, manifest))
        app.model_registry._init_registry()

        assert app.model_registry._models_init_error is None
        assert set(app.model_registry._models) == {"user-tower"}
        # The registry snapshot must survive a new manifest at the same URI. No
        # post tower loading or readiness lookup is needed to identify the pair.
        monkeypatch.setattr(app.prediction, "_predict_with_entry", lambda entry, req: [[1.0, 2.0]])
        revisions.append((app, post_uuid))

    for app, post_uuid in revisions:
        result = app.predict_model(
            "user-tower",
            req=app.request_schemas.UserTowerPredictRequest(history_embeddings=[[1.0, 2.0, 3.0]]),
        )
        assert result == {
            "outputs": [[1.0, 2.0]],
            "model_type": "user-tower",
            "model_uuid": "user-model-def456",
            "paired_post_model_uuid": post_uuid,
        }


@pytest.mark.parametrize("dimension", [None, True, 0, -1, 1.5, "128"])
def test_user_prediction_ignores_optional_manifest_output_dimension(tmp_path, monkeypatch, dimension):
    manifest = {key: value for key, value in SAMPLE_MANIFEST.items() if key != "output_embedding_dim"}
    if dimension is not None:
        manifest["output_embedding_dim"] = dimension
    app = _load_app_module("inference_service_pair_optional_dimension_tests", model_types="user-tower")
    monkeypatch.setenv("GE_INFERENCE_TWO_TOWER_MANIFEST_URI", _write_manifest(tmp_path, manifest))
    app.model_registry._init_registry()
    assert app.model_registry._models_init_error is None
    monkeypatch.setattr(app.prediction, "_predict_with_entry", lambda entry, req: [[1.0]])

    result = app.predict_model(
        "user-tower", req=app.request_schemas.UserTowerPredictRequest(history_embeddings=[[1.0, 2.0, 3.0]])
    )

    assert result["paired_post_model_uuid"] == "post-model-abc123"
    assert "output_embedding_dim" not in result


def test_ready_response_includes_model_uuid(monkeypatch):
    app = _load_app_module("inference_service_ready_uuid_tests")

    entry = app.model_registry.LoadedModel(model_type="post-tower", model_uuid="post-model-abc123")
    entry.module = object()
    entry.device = app.torch.device("cpu")
    monkeypatch.setattr(app.model_registry, "_models", {"post-tower": entry})
    monkeypatch.setattr(app.model_registry, "_models_initialized", True)
    monkeypatch.setattr(app.model_registry, "_models_init_error", None)
    monkeypatch.setattr(app.model_registry, "ensure_models_loaded", lambda: None)
    _set_author_idx_map(app, monkeypatch, {})
    monkeypatch.setattr(app.model_registry, "_author_idx_maps_init_error", None)

    response = app.ready()
    models_in_response = response.body if hasattr(response, "body") else None
    # Parse JSON body from JSONResponse
    import json
    body = json.loads(response.body)
    assert body["models"][0]["model_uuid"] == "post-model-abc123"
    assert body["author_idx_maps"]["two-tower"]["ready"] is True


def test_ready_response_reports_ranker_author_idx_map(monkeypatch):
    app = _load_app_module(
        "inference_service_ready_ranker_author_map_tests",
        author_idx_map_uri=None,
        ranker_author_idx_map_uri=DEFAULT_RANKER_AUTHOR_IDX_MAP_URI,
        model_types="ranker",
    )

    entry = app.model_registry.LoadedModel(model_type="ranker", model_uuid="ranker-model-abc123")
    entry.module = object()
    entry.device = app.torch.device("cpu")
    entry.max_history_len = 6
    monkeypatch.setattr(app.model_registry, "_models", {"ranker": entry})
    monkeypatch.setattr(app.model_registry, "_models_initialized", True)
    monkeypatch.setattr(app.model_registry, "_models_init_error", None)
    monkeypatch.setattr(app.model_registry, "ensure_models_loaded", lambda: None)
    _set_author_idx_map(app, monkeypatch, {"author-1": 7}, name="ranker")
    monkeypatch.setattr(app.model_registry, "_author_idx_maps_init_error", None)

    response = app.ready()

    import json
    body = json.loads(response.body)
    assert body["ready"] is True
    assert body["author_idx_maps"]["ranker"]["ready"] is True
    assert body["models"][0]["max_history_len"] == 6
    assert "two-tower" not in body["author_idx_maps"]


def test_predict_response_includes_model_uuid(app_request, monkeypatch):
    def post_model(post_embeddings, author_indices):
        return app_request.torch.Tensor([[2.0, 3.0]])

    _set_author_idx_map(app_request, monkeypatch, {})

    entry = app_request.model_registry.LoadedModel(model_type="post-tower", model_uuid="post-model-abc123")
    entry.module = post_model
    entry.device = app_request.torch.device("cpu")

    monkeypatch.setattr(app_request.model_registry, "_models_initialized", True)
    monkeypatch.setattr(app_request.model_registry, "_models_init_error", None)
    monkeypatch.setattr(app_request.model_registry, "_models", {"post-tower": entry})
    monkeypatch.setattr(app_request.model_registry, "ensure_models_loaded", lambda: None)

    result = app_request.predict_model(
        "post-tower",
        req=app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0]),
    )

    assert result["model_uuid"] == "post-model-abc123"
    assert result["model_type"] == "post-tower"
    assert "paired_post_model_uuid" not in result
    assert "output_embedding_dim" not in result


def test_health_reports_deployed_git_sha(app_request, monkeypatch):
    monkeypatch.setenv("GE_GIT_SHA", "e9f07f5")

    result = app_request.health()

    assert result == {"ok": True, "git_sha": "e9f07f5"}


def test_health_reports_no_git_sha_when_unstamped(app_request, monkeypatch):
    monkeypatch.delenv("GE_GIT_SHA", raising=False)

    result = app_request.health()

    assert result == {"ok": True, "git_sha": None}
