from pathlib import Path

import numpy as np
import pytest

from rag_eval_lab.embeddings import OnnxEmbedder

MODEL_DIR = Path(__file__).parents[2] / "data/models/bge-small-en-v1.5"

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "onnx/model.onnx").exists(),
    reason="model files not downloaded; run `rag-eval-lab ingest` once",
)


@pytest.fixture(scope="module")
def embedder() -> OnnxEmbedder:
    return OnnxEmbedder(MODEL_DIR)


def test_vectors_have_model_dimension_and_unit_norm(embedder: OnnxEmbedder) -> None:
    vectors = embedder.embed(["first text", "second text", "third"])
    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-5)


def test_related_texts_are_closer_than_unrelated(embedder: OnnxEmbedder) -> None:
    question, answer, unrelated = embedder.embed(
        [
            "How do I declare a request body?",
            "To declare a request body, use a Pydantic model as a parameter.",
            "Run several worker processes behind a load balancer in Docker.",
        ]
    )
    assert question @ answer > question @ unrelated + 0.1


def test_padding_in_a_batch_does_not_change_a_vector(embedder: OnnxEmbedder) -> None:
    alone = embedder.embed(["short text"])[0]
    batched = embedder.embed(["short text", "a much longer text " * 20])[0]
    np.testing.assert_allclose(alone, batched, atol=1e-5)


def test_token_spans_are_character_offsets(embedder: OnnxEmbedder) -> None:
    text = "🎉 FastAPI"  # the emoji is one character but four UTF-8 bytes
    begin = embedder.token_spans(text)[1][0]
    assert text[begin:].startswith("Fast")


def test_text_over_the_limit_is_rejected(embedder: OnnxEmbedder) -> None:
    with pytest.raises(ValueError, match="tokens"):
        embedder.embed(["word " * 600])
