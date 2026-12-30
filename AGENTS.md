# inference-service

FastAPI service that runs Green Earth's TorchScript recommendation models on Cloud Run. It has two
callers. The Green Earth API embeds a user's like history with `user-tower` and scores candidate
posts with `ranker`. ingex (`megastream_ingest`) embeds new posts with `post-tower`.

**Startup:** `app.py` calls `model_registry.ensure_models_loaded()` before the port opens. That
reads the serving manifests, downloads `gs://` files, loads the models, and loads the author maps
(author DID to index; the two towers share one, the ranker has its own).

**A prediction:** `request_schemas` validates the body, `prediction` maps DIDs to indices, pads the
history to a fixed length (`history_features`) and calls the model, and `app` returns the output
with the model's UUID.

## Where things live

Flat modules in the repo root. Imports go one way:
`serving_config`, `history_features` <- `request_schemas`, `model_registry` <- `prediction` <- `app`

- `app.py`: FastAPI app, API key check, endpoints
- `request_schemas.py`: request bodies and validation
- `model_registry.py`: loading, and all state that changes at runtime
- `prediction.py`: request to tensors to model output
- `history_features.py`: padding and shape checks, numpy only
- `serving_config.py`: settings and model types
- `scripts/`: GCP setup, deploy, rollback, ranker promotion

The [README](README.md) covers request shapes, configuration, deploys and rollbacks.

## Commands

```bash
pipenv run pytest                    # everything; this is all CI runs
pipenv run pytest prediction_test.py # one file
```

Or, in the shared dev environment, from `internal-tools/devenv`: `./devctl test inference`, and
`./devctl restart inference` to load a code change into the running service.

## Things that break easily

- Read registry state as `model_registry._models`, never `from model_registry import _models`.
  Loading rebinds the names, so an imported copy stays at its startup value.
- Import the repo's modules at the top of a file, not inside functions. The tests hold several
  copies of the app at once, and a late import would pick up another copy's module.
- Most settings are read when `serving_config` is imported, and `GE_INFERENCE_CONTENT_EMBED_DIM`
  must be set by then. Tests therefore build a fresh app per configuration with
  `test_support._load_app_module`. Add any new module that reads settings, holds
  state, or imports a module on the list there to that list.
- In tests, patch a name in the module that uses it, e.g. `app.prediction` or `app.model_registry`.
- The tests always use the stub torch in `test_support.py`. Run a change to a model call against
  real torch as well (`devctl up`).
- torch is not in the `Pipfile`. The Dockerfiles and the dev environment install it themselves.
- A failed load does not stop the process. `/health` still returns 200; `/ready` returns 503 and
  shows the error.
- The Dockerfiles copy `*.py` from the root only. Name test files so that `.dockerignore` and
  `.gcloudignore` match them (`*_test.py`, `test_*.py`, `conftest.py`).
- The history lengths and the embedding dimension must match what the models were trained with.
- The callers depend on the request and response shapes. The API reads `model_uuid`,
  `paired_post_model_uuid`, and the `post-tower` entry in `/ready`. ingex reads `outputs` and
  `model_uuid` from `post-tower`. Change them together with this repo, and deploy this one first
  when adding a field.
- Deploy only with `scripts/deploy.sh`, from a clean tree. It generates `requirements.txt`, which
  is not in git.
