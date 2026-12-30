import os

import pytest

from test_support import (
    _install_fake_pyarrow,
    _load_app_module,
    _write_manifest,
    _write_ranker_manifest,
)


def test_records_missing_author_idx_map_uri_as_init_error():
    app = _load_app_module("inference_service_app_missing_author_map_tests", author_idx_map_uri=None)

    app.model_registry._ensure_author_idx_maps_loaded()

    assert app.model_registry._author_idx_maps_init_error is not None
    assert "GE_INFERENCE_TWO_TOWER_AUTHOR_MAP_URI" in app.model_registry._author_idx_maps_init_error
    assert app.model_registry._author_idx_maps_initialized is False


def test_author_idx_map_loads_from_configured_uri(tmp_path, monkeypatch):
    parquet_path = tmp_path / "author_idx.parquet"
    parquet_path.write_bytes(b"fake parquet")
    _install_fake_pyarrow(
        monkeypatch,
        [
            {"author_did": "did:plc:one", "author_idx": 2},
            {"author_did": "did:plc:two", "author_idx": 3},
        ],
    )
    app_author_map = _load_app_module(
        "inference_service_app_author_map_tests",
        author_idx_map_uri=str(parquet_path),
    )

    app_author_map.model_registry._ensure_author_idx_maps_loaded()

    author_idx_map = app_author_map.model_registry._author_idx_maps["two-tower"]
    assert author_idx_map.idx_by_did == {"did:plc:one": 2, "did:plc:two": 3}
    assert author_idx_map.resolved_path == str(parquet_path)
    assert author_idx_map.load_error is None
    assert app_author_map.model_registry._author_idx_maps_init_error is None
    assert app_author_map.model_registry._author_idx_maps_initialized is True


def test_author_idx_map_rejects_duplicate_author_did(tmp_path, monkeypatch):
    parquet_path = tmp_path / "author_idx.parquet"
    parquet_path.write_bytes(b"fake parquet")
    _install_fake_pyarrow(
        monkeypatch,
        [
            {"author_did": "did:plc:one", "author_idx": 2},
            {"author_did": "did:plc:one", "author_idx": 3},
        ],
    )
    app_author_map = _load_app_module(
        "inference_service_app_author_map_duplicate_tests",
        author_idx_map_uri=str(parquet_path),
    )

    app_author_map.model_registry._ensure_author_idx_maps_loaded()

    author_idx_map = app_author_map.model_registry._author_idx_maps["two-tower"]
    assert author_idx_map.idx_by_did is None
    assert "duplicate author_did" in author_idx_map.load_error
    assert app_author_map.model_registry._author_idx_maps_init_error is None
    assert app_author_map.model_registry._author_idx_maps_initialized is False


def test_ranker_author_idx_map_loads_from_configured_uri(tmp_path, monkeypatch):
    parquet_path = tmp_path / "ranker_author_idx.parquet"
    parquet_path.write_bytes(b"fake parquet")
    _install_fake_pyarrow(
        monkeypatch,
        [
            {"author_did": "did:plc:ranker-one", "author_idx": 12},
            {"author_did": "did:plc:ranker-two", "author_idx": 13},
        ],
    )
    app_author_map = _load_app_module(
        "inference_service_app_ranker_author_map_tests",
        author_idx_map_uri=None,
        ranker_author_idx_map_uri=str(parquet_path),
        model_types="ranker",
    )

    app_author_map.model_registry._ensure_author_idx_maps_loaded()

    assert "two-tower" not in app_author_map.model_registry._author_idx_maps
    author_idx_map = app_author_map.model_registry._author_idx_maps["ranker"]
    assert author_idx_map.idx_by_did == {"did:plc:ranker-one": 12, "did:plc:ranker-two": 13}
    assert author_idx_map.resolved_path == str(parquet_path)
    assert author_idx_map.load_error is None
    assert app_author_map.model_registry._author_idx_maps_init_error is None
    assert app_author_map.model_registry._author_idx_maps_initialized is True


def test_get_entry_or_404_returns_404_for_unknown_model(app_request, monkeypatch):
    monkeypatch.setattr(app_request.model_registry, "_models_initialized", True)
    monkeypatch.setattr(app_request.model_registry, "_models_init_error", None)
    monkeypatch.setattr(app_request.model_registry, "_models", {})

    with pytest.raises(app_request.HTTPException, match="Unknown model"):
        app_request.model_registry._get_entry_or_404("nope")


def test_get_entry_or_404_returns_500_when_registry_init_failed(app_request, monkeypatch):
    monkeypatch.setattr(app_request.model_registry, "_models_initialized", True)
    monkeypatch.setattr(app_request.model_registry, "_models_init_error", "boom")
    monkeypatch.setattr(app_request.model_registry, "_models", {})

    with pytest.raises(app_request.HTTPException, match="Model registry init failed"):
        app_request.model_registry._get_entry_or_404("user-tower")


def test_require_ready_raises_503_when_model_not_loaded(app_request, monkeypatch):
    entry = app_request.model_registry.LoadedModel(model_type="user-tower")
    monkeypatch.setattr(app_request.model_registry, "ensure_models_loaded", lambda: None)

    with pytest.raises(app_request.HTTPException) as exc_info:
        app_request.model_registry._require_ready(entry)

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["model_type"] == "user-tower"
    assert exc_info.value.detail["ready"] is False


# --- Manifest loading tests ---

def test_init_registry_fails_without_manifest_uri(tmp_path):
    app = _load_app_module("inference_service_no_manifest_tests")
    os.environ.pop("GE_INFERENCE_TWO_TOWER_MANIFEST_URI", None)
    os.environ["GE_INFERENCE_MODELS"] = "post-tower"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is not None
    assert "GE_INFERENCE_TWO_TOWER_MANIFEST_URI" in app.model_registry._models_init_error


def test_init_registry_sets_model_uuid_from_manifest(tmp_path):
    app = _load_app_module("inference_service_manifest_uuid_tests")
    os.environ["GE_INFERENCE_TWO_TOWER_MANIFEST_URI"] = _write_manifest(tmp_path)
    os.environ["GE_INFERENCE_MODELS"] = "post-tower,user-tower"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is None
    assert app.model_registry._models["post-tower"].model_uuid == "post-model-abc123"
    assert app.model_registry._models["user-tower"].model_uuid == "user-model-def456"
    assert app.model_registry._models["user-tower"].paired_post_model_uuid == "post-model-abc123"


def test_init_registry_sets_configured_model_uri_from_manifest(tmp_path):
    app = _load_app_module("inference_service_manifest_uri_tests")
    os.environ["GE_INFERENCE_TWO_TOWER_MANIFEST_URI"] = _write_manifest(tmp_path)
    os.environ["GE_INFERENCE_MODELS"] = "post-tower"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is None
    assert app.model_registry._models["post-tower"].configured_model_uri == "gs://fake-bucket/post_tower.pt"


def test_init_registry_does_not_require_ranker_manifest_without_ranker(tmp_path):
    app = _load_app_module("inference_service_manifest_no_ranker_tests")
    os.environ["GE_INFERENCE_TWO_TOWER_MANIFEST_URI"] = _write_manifest(tmp_path)
    os.environ.pop("GE_INFERENCE_RANKER_MANIFEST_URI", None)
    os.environ["GE_INFERENCE_MODELS"] = "post-tower,user-tower"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is None
    assert set(app.model_registry._models) == {"post-tower", "user-tower"}


def test_init_registry_requires_ranker_manifest_when_ranker_configured(tmp_path):
    app = _load_app_module("inference_service_missing_ranker_manifest_tests", model_types="ranker")
    os.environ["GE_INFERENCE_TWO_TOWER_MANIFEST_URI"] = _write_manifest(tmp_path)
    os.environ.pop("GE_INFERENCE_RANKER_MANIFEST_URI", None)
    os.environ["GE_INFERENCE_MODELS"] = "ranker"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is not None
    assert "GE_INFERENCE_RANKER_MANIFEST_URI" in app.model_registry._models_init_error


def test_init_registry_sets_ranker_metadata_from_manifest(tmp_path):
    app = _load_app_module("inference_service_ranker_manifest_tests", model_types="ranker")
    os.environ["GE_INFERENCE_TWO_TOWER_MANIFEST_URI"] = _write_manifest(tmp_path)
    os.environ["GE_INFERENCE_RANKER_MANIFEST_URI"] = _write_ranker_manifest(tmp_path)
    os.environ["GE_INFERENCE_MODELS"] = "ranker"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is None
    assert app.model_registry._models["ranker"].model_uuid == "ranker-model-ghi789"
    assert app.model_registry._models["ranker"].configured_model_uri == "gs://fake-bucket/ranker.pt"


def test_load_entry_accepts_ranker_with_matrix_scorer(monkeypatch):
    app = _load_app_module("inference_service_ranker_matrix_load_tests", model_types="ranker")

    class MatrixRanker:
        def __init__(self):
            self.eval_called = False

        def eval(self):
            self.eval_called = True
            return self

        def score_candidate_matrix(self, *args):
            return app.torch.Tensor([[0.5]])

    ranker = MatrixRanker()
    monkeypatch.setattr(app.model_registry, "_resolve_model_file", lambda _entry: ("ranker.pt", "ranker-id"))
    monkeypatch.setattr(app.torch.jit, "load", lambda *args, **kwargs: ranker)

    entry = app.model_registry.LoadedModel(model_type="ranker")
    app.model_registry._load_entry(entry)

    assert entry.module is ranker
    assert ranker.eval_called is True
    assert entry.max_history_len == app.model_registry._get_max_history_len("ranker")


def test_warmup_entry_ranker_uses_matrix_scorer(monkeypatch):
    monkeypatch.setenv("GE_INFERENCE_WARMUP", "1")
    app = _load_app_module("inference_service_ranker_warmup_matrix_tests", model_types="ranker")
    captured = {}

    class MatrixRanker:
        def score_candidate_matrix(self, *args):
            captured["matrix_args"] = [arg.value for arg in args]
            return app.torch.Tensor([[0.5]])

        def __call__(self, *args):
            raise AssertionError("ranker warmup should use score_candidate_matrix")

    entry = app.model_registry.LoadedModel(model_type="ranker")
    entry.module = MatrixRanker()
    entry.device = app.torch.device("cuda")
    entry.max_history_len = 6

    app.model_registry._warmup_entry(entry)

    assert captured["matrix_args"] == [
        (1, 6, app.GE_INFERENCE_CONTENT_EMBED_DIM),
        (1, 6),
        (1, 6),
        (1, app.GE_INFERENCE_CONTENT_EMBED_DIM),
        [[app.model_registry.AUTHOR_PAD_IDX] * 6],
        [app.model_registry.AUTHOR_UNK_IDX],
        (1, 6),
        (1,),
    ]


def test_load_entry_rejects_ranker_without_matrix_scorer(monkeypatch):
    app = _load_app_module("inference_service_ranker_forward_only_load_tests", model_types="ranker")

    class ForwardOnlyRanker:
        def eval(self):
            return self

        def __call__(self, *args):
            return app.torch.Tensor([0.5])

    monkeypatch.setattr(app.model_registry, "_resolve_model_file", lambda _entry: ("ranker.pt", "ranker-id"))
    monkeypatch.setattr(app.torch.jit, "load", lambda *args, **kwargs: ForwardOnlyRanker())

    entry = app.model_registry.LoadedModel(model_type="ranker")
    with pytest.raises(RuntimeError, match="score_candidate_matrix"):
        app.model_registry._load_entry(entry)


def test_load_entry_rejects_ranker_with_non_callable_matrix_scorer(monkeypatch):
    app = _load_app_module("inference_service_ranker_non_callable_matrix_load_tests", model_types="ranker")

    class BrokenMatrixRanker:
        score_candidate_matrix = None

        def eval(self):
            return self

    monkeypatch.setattr(app.model_registry, "_resolve_model_file", lambda _entry: ("ranker.pt", "ranker-id"))
    monkeypatch.setattr(app.torch.jit, "load", lambda *args, **kwargs: BrokenMatrixRanker())

    entry = app.model_registry.LoadedModel(model_type="ranker")
    with pytest.raises(RuntimeError, match="score_candidate_matrix"):
        app.model_registry._load_entry(entry)


def test_init_registry_fails_on_missing_manifest_keys(tmp_path):
    import json
    bad_manifest = {"post_tower_clearml_model_id": "abc"}  # missing post_tower_uri etc.
    path = tmp_path / "bad_manifest.json"
    path.write_text(json.dumps(bad_manifest))

    app = _load_app_module("inference_service_manifest_bad_key_tests")
    os.environ["GE_INFERENCE_TWO_TOWER_MANIFEST_URI"] = str(path)
    os.environ["GE_INFERENCE_MODELS"] = "post-tower"

    app.model_registry._models_initialized = False
    app.model_registry._init_registry()

    assert app.model_registry._models_init_error is not None
