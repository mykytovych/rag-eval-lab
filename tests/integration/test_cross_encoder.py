from pathlib import Path

import pytest

from rag_eval_lab.retrieval.rerank import CrossEncoderReranker

MODEL_DIR = Path(__file__).parents[2] / "data/models/ms-marco-MiniLM-L6-v2"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "onnx/model.onnx").exists(),
    reason="reranker files not downloaded; run an experiment with the reranker once",
)


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker(MODEL_DIR)


def test_relevant_passage_scores_higher(reranker: CrossEncoderReranker) -> None:
    relevant, unrelated = reranker.score(
        "How do I return a 404 error?",
        [
            "Raise an HTTPException with status_code=404 to return a not found error.",
            "Docker images can be built with a multi-stage Dockerfile.",
        ],
    )
    assert relevant > unrelated


def test_scores_do_not_depend_on_batch_padding(reranker: CrossEncoderReranker) -> None:
    alone = reranker.score("query", ["short passage"])
    padded = reranker.score("query", ["short passage", "a much longer passage " * 30])
    assert alone[0] == pytest.approx(padded[0], abs=1e-4)


def test_overlong_passage_is_truncated_not_rejected(reranker: CrossEncoderReranker) -> None:
    assert reranker.score("query", ["word " * 2000]).shape == (1,)
