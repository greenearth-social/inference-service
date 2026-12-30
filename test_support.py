"""Shared by the *_test.py files: a stub torch, a loader that builds a fresh app per environment, and manifests."""

import importlib.util
import math
import os
import sys
import types
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[0]
APP_PATH = REPO_ROOT / "app.py"
DEFAULT_AUTHOR_IDX_MAP_URI = "gs://test-bucket/author_idx.parquet"
DEFAULT_RANKER_AUTHOR_IDX_MAP_URI = "gs://test-bucket/ranker_author_idx.parquet"


def _install_stub_modules() -> None:
    if "clearml" not in sys.modules:
        clearml = types.ModuleType("clearml")

        class FakeModel:
            def __init__(self, model_id=None):
                self.model_id = model_id

            def get_local_copy(self):
                raise RuntimeError("ClearML not available in test environment")

        clearml.Model = FakeModel
        sys.modules["clearml"] = clearml

    if "torch" not in sys.modules:
        torch = types.ModuleType("torch")

        class DummyTensor:
            def __init__(self, value):
                self.value = value

            def _map(self, fn):
                def _apply(value):
                    if isinstance(value, list):
                        return [_apply(item) for item in value]
                    return fn(value)

                return DummyTensor(_apply(self.value))

            def numel(self):
                def _count(value):
                    if isinstance(value, list):
                        return sum(_count(item) for item in value)
                    return 1

                return _count(self.value)

            def nan_to_num(self, nan=0.0):
                return self._map(lambda value: nan if math.isnan(value) else value)

            def dim(self):
                def _dim(v):
                    if isinstance(v, list) and v:
                        return 1 + _dim(v[0])
                    if isinstance(v, list):
                        return 1
                    return 0

                return _dim(self.value)

            def unsqueeze(self, _dim):
                return DummyTensor([self.value])

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self.value

            def __getitem__(self, idx):
                return DummyTensor(self.value[idx])

        class DummyDevice:
            def __init__(self, kind):
                self.type = kind

        @contextmanager
        def inference_mode():
            yield

        torch.float32 = object()
        torch.int64 = object()
        torch.bool = object()
        torch.dtype = object
        torch.Tensor = DummyTensor
        torch.device = DummyDevice
        torch.tensor = lambda value, dtype=None, device=None: DummyTensor(value)
        torch.zeros = lambda shape, dtype=None, device=None: DummyTensor(shape)
        torch.sigmoid = lambda tensor: tensor._map(lambda value: 1.0 / (1.0 + math.exp(-value)))
        torch.ones = lambda shape, dtype=None, device=None: DummyTensor(shape)
        torch.inference_mode = inference_mode
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.jit = types.SimpleNamespace(ScriptModule=type("ScriptModule", (), {}), load=lambda *args, **kwargs: None)
        sys.modules["torch"] = torch


def _load_app_module(
    module_name: str,
    *,
    max_batch: int = 4,
    embed_dim: int = 3,
    max_history_len: int = 8,
    author_idx_map_uri: str | None = DEFAULT_AUTHOR_IDX_MAP_URI,
    ranker_author_idx_map_uri: str | None = None,
    ranker_max_history_len: int | None = 6,
    ranker_manifest_uri: str | None = None,
    model_types: str = "post-tower,user-tower",
):
    _install_stub_modules()

    os.environ["GE_INFERENCE_MAX_BATCH"] = str(max_batch)
    os.environ["GE_INFERENCE_CONTENT_EMBED_DIM"] = str(embed_dim)
    os.environ["GE_INFERENCE_TWO_TOWER_MAX_HISTORY_LEN"] = str(max_history_len)
    if ranker_max_history_len is None:
        os.environ.pop("GE_INFERENCE_RANKER_MAX_HISTORY_LEN", None)
    else:
        os.environ["GE_INFERENCE_RANKER_MAX_HISTORY_LEN"] = str(ranker_max_history_len)
    os.environ["GE_INFERENCE_MODELS"] = model_types
    os.environ.pop("GE_INFERENCE_EMBED_DIM", None)
    os.environ.pop("GE_INFERENCE_MAX_HISTORY_LEN", None)
    if author_idx_map_uri is None:
        os.environ.pop("GE_INFERENCE_TWO_TOWER_AUTHOR_MAP_URI", None)
    else:
        os.environ["GE_INFERENCE_TWO_TOWER_AUTHOR_MAP_URI"] = author_idx_map_uri
    if ranker_author_idx_map_uri is None:
        os.environ.pop("GE_INFERENCE_RANKER_AUTHOR_MAP_URI", None)
    else:
        os.environ["GE_INFERENCE_RANKER_AUTHOR_MAP_URI"] = ranker_author_idx_map_uri
    if ranker_manifest_uri is None:
        os.environ.pop("GE_INFERENCE_RANKER_MANIFEST_URI", None)
    else:
        os.environ["GE_INFERENCE_RANKER_MANIFEST_URI"] = ranker_manifest_uri
    os.environ.pop("GE_INFERENCE_AUTHOR_MAP_URI", None)

    spec = importlib.util.spec_from_file_location(module_name, APP_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _install_fake_pyarrow(monkeypatch, rows):
    pyarrow = types.ModuleType("pyarrow")
    parquet = types.ModuleType("pyarrow.parquet")

    class FakeColumn:
        def __init__(self, values):
            self._values = values

        def to_pylist(self):
            return self._values

    class FakeTable:
        def __init__(self, table_rows):
            self._columns = {
                "author_did": [row["author_did"] for row in table_rows],
                "author_idx": [row["author_idx"] for row in table_rows],
            }

        def __getitem__(self, name):
            return FakeColumn(self._columns[name])

    def read_table(_path, columns=None):
        assert columns == ["author_did", "author_idx"]
        return FakeTable(rows)

    parquet.read_table = read_table
    pyarrow.parquet = parquet
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)


def _set_author_idx_map(app, monkeypatch, idx_by_did, name="two-tower"):
    monkeypatch.setattr(
        app,
        "_author_idx_maps",
        {name: app.AuthorIdxMap(name=name, uri="gs://test-bucket/author_idx.parquet", idx_by_did=idx_by_did)},
    )


def _liked_at(hours_ago: float) -> datetime:
    return datetime(2026, 1, 1, 12, tzinfo=timezone.utc) - timedelta(hours=hours_ago)


def _freeze_app_now(app, monkeypatch, now=None) -> datetime:
    fixed_now = now or _liked_at(0)

    class FakeDatetime:
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed_now
            return fixed_now.astimezone(tz)

        @classmethod
        def fromtimestamp(cls, ts, tz=None):
            return datetime.fromtimestamp(ts, tz=tz)

    monkeypatch.setattr(app, "datetime", FakeDatetime)
    return fixed_now


SAMPLE_MANIFEST = {
    "post_tower_clearml_model_id": "post-model-abc123",
    "user_tower_clearml_model_id": "user-model-def456",
    "post_tower_uri": "gs://fake-bucket/post_tower.pt",
    "user_tower_uri": "gs://fake-bucket/user_tower.pt",
    "output_embedding_dim": 128,
    "clearml_task_id": "task-xyz",
}

SAMPLE_RANKER_MANIFEST = {
    "ranker_clearml_model_id": "ranker-model-ghi789",
    "ranker_uri": "gs://fake-bucket/ranker.pt",
    "clearml_task_id": "ranker-task-xyz",
}


def _write_manifest(tmp_path, manifest=None) -> str:
    import json
    path = tmp_path / "two_tower_serving_manifest.json"
    path.write_text(json.dumps(manifest or SAMPLE_MANIFEST))
    return str(path)


def _write_ranker_manifest(tmp_path, manifest=None) -> str:
    import json
    path = tmp_path / "ranker_serving_manifest.json"
    path.write_text(json.dumps(manifest or SAMPLE_RANKER_MANIFEST))
    return str(path)
