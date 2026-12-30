from datetime import datetime

import pytest

from test_support import _liked_at


def test_accepts_empty_flat_history(app_request):
    app_request.request_schemas.UserTowerPredictRequest(history_embeddings=[], history_author_dids=[])


def test_accepts_empty_nested_history(app_request):
    app_request.request_schemas.UserTowerPredictRequest(history_embeddings=[[]], history_author_dids=[])


def test_accepts_single_history(app_request):
    app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        history_author_dids=["author-1", "author-2"],
    )


def test_accepts_single_history_without_author_dids(app_request):
    app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
    app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        history_author_dids=None,
    )


def test_accepts_batched_histories_with_empty_entries(app_request):
    app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[]]],
        history_author_dids=[[], ["author-1", "author-2"], []],
    )


def test_accepts_batched_histories_without_author_dids(app_request):
    app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[]]],
    )
    app_request.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[]]],
        history_author_dids=None,
    )


def test_rejects_single_history_author_dids_length_mismatch(app_request):
    with pytest.raises(ValueError, match="must match history length"):
        app_request.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            history_author_dids=["author-1"],
        )


def test_rejects_batched_history_author_dids_shape_mismatch(app_request):
    with pytest.raises(ValueError, match="must be a list of list of strings"):
        app_request.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]],
            history_author_dids=["author-1", "author-2"],
        )


def test_rejects_batched_history_author_dids_length_mismatch(app_request):
    with pytest.raises(ValueError, match="must match that user's history length"):
        app_request.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [[]]],
            history_author_dids=[[], ["author-1"], []],
        )


def test_rejects_batched_history_over_max_batch(app_request):
    with pytest.raises(ValueError, match="batch too large"):
        app_request.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[[1.0]], [[2.0]], [[3.0]], [[4.0]]],
            history_author_dids=[["author-1"], ["author-2"], ["author-3"], ["author-4"]],
        )


def test_rejects_single_history_with_mismatched_embedding_dimensions(app_request):
    with pytest.raises(ValueError, match="embedding dim must be 3"):
        app_request.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[1.0, 2.0], [3.0]],
            history_author_dids=["author-1", "author-2"],
        )


def test_rejects_single_history_with_mismatched_embedding_dimensions_without_author_dids(app_request):
    with pytest.raises(ValueError, match="embedding dim must be 3"):
        app_request.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[1.0, 2.0], [3.0]],
        )


def test_rejects_mixed_rank_batch_entry(app_request):
    with pytest.raises(ValueError, match="list of lists"):
        app_request.request_schemas._validate_batched_user_history([[[1.0, 2.0, 3.0]], [1.0, 2.0]])


def test_rejects_non_list_user_entry_in_batch(app_request):
    with pytest.raises(ValueError, match="each user's history must be a list"):
        app_request.request_schemas._validate_batched_user_history([[[1.0, 2.0, 3.0]], "bad-user"])


def test_accepts_histories_matching_fixed_embedding_dim(app_fixed_dim):
    app_fixed_dim.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[1.0, 2.0, 3.0]],
        history_author_dids=["author-1"],
    )
    app_fixed_dim.request_schemas.UserTowerPredictRequest(
        history_embeddings=[[[1.0, 2.0, 3.0]], []],
        history_author_dids=[["author-1"], []],
    )


def test_rejects_single_history_that_violates_fixed_embedding_dim(app_fixed_dim):
    with pytest.raises(ValueError, match="embedding dim must be 3"):
        app_fixed_dim.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[1.0, 2.0]],
            history_author_dids=["author-1"],
        )


def test_rejects_batched_history_that_violates_fixed_embedding_dim(app_fixed_dim):
    with pytest.raises(ValueError, match="embedding dim must be 3"):
        app_fixed_dim.request_schemas.UserTowerPredictRequest(
            history_embeddings=[[[1.0, 2.0, 3.0]], [[4.0, 5.0]]],
            history_author_dids=[["author-1"], ["author-2"]],
        )


def test_rejects_zero_width_embedding_row(app_fixed_dim):
    with pytest.raises(ValueError, match="greater than 0"):
        app_fixed_dim.request_schemas._validate_single_user_history([[]])


def test_post_tower_request_accepts_unbatched_and_batched(app_request):
    app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0], target_author_dids="author-1")
    app_request.request_schemas.PostTowerPredictRequest(
        post_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        target_author_dids=["author-1", "author-2"],
    )


def test_post_tower_request_accepts_missing_author_dids(app_request):
    app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0])
    app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0], target_author_dids=None)
    app_request.request_schemas.PostTowerPredictRequest(post_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    app_request.request_schemas.PostTowerPredictRequest(
        post_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        target_author_dids=None,
    )


def test_post_tower_request_rejects_ragged_batched_vectors(app_request):
    with pytest.raises(ValueError, match="same length"):
        app_request.request_schemas.PostTowerPredictRequest(
            post_embeddings=[[1.0, 2.0], [3.0]],
            target_author_dids=["author-1", "author-2"],
        )


def test_post_tower_request_rejects_author_did_shape_mismatch(app_request):
    with pytest.raises(ValueError, match="same length as the batch"):
        app_request.request_schemas.PostTowerPredictRequest(
            post_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            target_author_dids=["author-1"],
        )
    with pytest.raises(ValueError, match="single string"):
        app_request.request_schemas.PostTowerPredictRequest(
            post_embeddings=[1.0, 2.0, 3.0],
            target_author_dids=["author-1"],
        )


def test_post_tower_request_enforces_embed_dim(app_fixed_dim):
    app_fixed_dim.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0, 3.0], target_author_dids="author-1")
    with pytest.raises(ValueError, match="expected D=3"):
        app_fixed_dim.request_schemas.PostTowerPredictRequest(post_embeddings=[1.0, 2.0], target_author_dids="author-1")


def test_ranker_request_accepts_single_history_and_candidate_post(app_request):
    app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        history_author_dids=["author-1", "author-2"],
        history_liked_at_times=[_liked_at(1), _liked_at(2)],
        history_prior_cumulative_likes=[10, 20],
        candidate_post_embeddings=[7.0, 8.0, 9.0],
        candidate_author_dids="candidate-author",
        candidate_prior_cumulative_likes=30,
    )


def test_ranker_request_accepts_single_history_and_multiple_candidate_posts(app_request):
    app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[1.0, 2.0, 3.0]],
        history_author_dids=["author-1"],
        history_liked_at_times=[_liked_at(1)],
        history_prior_cumulative_likes=[10],
        candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        candidate_author_dids=["candidate-1", "candidate-2"],
        candidate_prior_cumulative_likes=[30, 40],
    )


def test_ranker_request_accepts_single_empty_history_and_multiple_candidate_posts(app_request):
    app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[],
        history_author_dids=[],
        history_liked_at_times=[],
        history_prior_cumulative_likes=[],
        candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        candidate_author_dids=["candidate-1", "candidate-2"],
    )


def test_ranker_request_accepts_nested_single_empty_history_and_multiple_candidate_posts(app_request):
    app_request.request_schemas.RankerPredictRequest(
        history_embeddings=[[]],
        history_author_dids=[],
        history_liked_at_times=[],
        history_prior_cumulative_likes=[],
        candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        candidate_author_dids=["candidate-1", "candidate-2"],
    )


def test_ranker_request_rejects_batched_histories(app_request):
    with pytest.raises(ValueError, match="Input should be a valid number"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[], [[1.0, 2.0, 3.0]], [[]]],
            history_author_dids=[[], ["author-1"], []],
            history_liked_at_times=[[], [_liked_at(1)], []],
            candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            candidate_author_dids=["candidate-1", "candidate-2"],
        )


def test_ranker_request_rejects_naive_liked_at_times(app_request):
    with pytest.raises(ValueError):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0]],
            history_liked_at_times=[datetime(2026, 1, 1, 12)],
            candidate_post_embeddings=[7.0, 8.0, 9.0],
        )


def test_ranker_request_rejects_single_history_liked_at_times_shape_mismatch(app_request):
    with pytest.raises(ValueError, match="Input should be a valid datetime"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0]],
            history_liked_at_times=[[_liked_at(1)]],
            candidate_post_embeddings=[7.0, 8.0, 9.0],
        )


def test_ranker_request_rejects_batched_history_liked_at_times_shape_mismatch(app_request):
    with pytest.raises(ValueError, match="Input should be a valid number"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]],
            history_liked_at_times=[_liked_at(1), _liked_at(2)],
            candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        )


def test_ranker_request_rejects_history_and_liked_at_batch_mismatch(app_request):
    with pytest.raises(ValueError, match="Input should be a valid number"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]],
            history_liked_at_times=[[_liked_at(1)]],
            candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
        )


def test_ranker_request_rejects_history_and_candidate_post_batch_mismatch(app_request):
    with pytest.raises(ValueError, match="Input should be a valid number"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]],
            history_liked_at_times=[[_liked_at(1)], [_liked_at(2)]],
            candidate_post_embeddings=[[7.0, 8.0, 9.0]],
        )


def test_ranker_request_rejects_candidate_author_dids_shape_mismatch(app_request):
    with pytest.raises(ValueError, match="same length as the batch"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0]],
            history_liked_at_times=[_liked_at(1)],
            candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            candidate_author_dids="candidate-author",
        )


def test_ranker_request_rejects_history_prior_cumulative_likes_length_mismatch(app_request):
    with pytest.raises(ValueError, match="History length \\(2\\) must match history prior cumulative likes length \\(1\\)"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            history_liked_at_times=[_liked_at(1), _liked_at(2)],
            history_prior_cumulative_likes=[10],
            candidate_post_embeddings=[7.0, 8.0, 9.0],
        )


def test_ranker_request_rejects_history_prior_cumulative_likes_shape_mismatch(app_request):
    with pytest.raises(ValueError, match="Input should be a valid integer"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0]],
            history_liked_at_times=[_liked_at(1)],
            history_prior_cumulative_likes=[[10]],
            candidate_post_embeddings=[7.0, 8.0, 9.0],
        )


def test_ranker_request_rejects_candidate_prior_cumulative_likes_length_mismatch(app_request):
    with pytest.raises(ValueError, match="Candidate prior cumulative likes length \\(1\\) must match number of candidates \\(2\\)"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0]],
            history_liked_at_times=[_liked_at(1)],
            candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            candidate_prior_cumulative_likes=[30],
        )


def test_ranker_request_rejects_single_candidate_prior_cumulative_likes_for_multiple_candidates(app_request):
    with pytest.raises(ValueError, match="Candidate prior cumulative likes is a single int but number of candidates is 2"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[1.0, 2.0, 3.0]],
            history_liked_at_times=[_liked_at(1)],
            candidate_post_embeddings=[[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]],
            candidate_prior_cumulative_likes=30,
        )


def test_ranker_request_rejects_liked_at_length_mismatch(app_request):
    with pytest.raises(ValueError, match="History length \\(2\\) must match history liked at times length \\(1\\)"):
        app_request.request_schemas.RankerPredictRequest(
            history_embeddings=[[9.0, 8.0, 7.0], [6.0, 5.0, 4.0]],
            history_liked_at_times=[_liked_at(1)],
            candidate_post_embeddings=[3.0, 2.0, 1.0],
        )


def _b64_rows(rows: list[list[float]]) -> list[str]:
    import base64
    import struct

    return [base64.b64encode(struct.pack(f"<{len(row)}f", *row)).decode() for row in rows]


def test_ranker_request_accepts_compact_embeddings_identically(app_request):
    history = [[0.5, -1.25, 3.0], [4.0, 5.5, -6.0]]
    candidates = [[7.0, 8.0, 9.0], [0.125, 11.0, 12.0]]
    common = dict(
        history_author_dids=["author-1", "author-2"],
        history_liked_at_times=[_liked_at(1), _liked_at(2)],
        candidate_author_dids=["candidate-1", "candidate-2"],
    )

    compact = app_request.request_schemas.RankerPredictRequest.model_validate(
        {
            **common,
            "history_embeddings_b64": _b64_rows(history),
            "candidate_post_embeddings_b64": _b64_rows(candidates),
        }
    )
    plain = app_request.request_schemas.RankerPredictRequest(
        history_embeddings=history, candidate_post_embeddings=candidates, **common
    )

    assert compact == plain


def test_user_tower_request_accepts_compact_history(app_request):
    history = [[0.5, -1.25, 3.0]]
    request = app_request.request_schemas.UserTowerPredictRequest.model_validate(
        {"history_embeddings_b64": _b64_rows(history), "history_author_dids": ["author-1"]}
    )

    assert request.history_embeddings == history


def test_predict_request_routes_compact_bodies_to_the_right_model(app_request):
    from pydantic import TypeAdapter

    adapter = TypeAdapter(app_request.request_schemas.PredictRequest)
    ranker = adapter.validate_python(
        {
            "history_embeddings_b64": [],
            "history_liked_at_times": [],
            "candidate_post_embeddings_b64": _b64_rows([[1.0, 2.0, 3.0]]),
        }
    )
    user_tower = adapter.validate_python({"history_embeddings_b64": _b64_rows([[1.0, 2.0, 3.0]])})

    assert isinstance(ranker, app_request.request_schemas.RankerPredictRequest)
    assert isinstance(user_tower, app_request.request_schemas.UserTowerPredictRequest)


def test_compact_request_rejects_both_encodings_of_one_field(app_request):
    with pytest.raises(ValueError, match="either history_embeddings or history_embeddings_b64"):
        app_request.request_schemas.UserTowerPredictRequest.model_validate(
            {
                "history_embeddings": [[1.0, 2.0, 3.0]],
                "history_embeddings_b64": _b64_rows([[1.0, 2.0, 3.0]]),
            }
        )


@pytest.mark.parametrize("rows", [["not base64!"], ["AAAA" + "AA=="], [1.0]])
def test_compact_request_rejects_malformed_rows(app_request, rows):
    with pytest.raises(ValueError, match="history_embeddings_b64"):
        app_request.request_schemas.UserTowerPredictRequest.model_validate({"history_embeddings_b64": rows})
