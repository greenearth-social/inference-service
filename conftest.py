import pytest

from test_support import _load_app_module


@pytest.fixture(scope="module")
def app_request():
    return _load_app_module("inference_service_app_request_tests", max_batch=3, embed_dim=3)


@pytest.fixture(scope="module")
def app_fixed_dim():
    return _load_app_module("inference_service_app_fixed_dim_tests", max_batch=4, embed_dim=3)
