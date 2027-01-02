from pathlib import Path

import numpy as np
import pytest
from fakes import FakeEmbedder, FakeLLM

from rag_eval_lab.cache import CachedLLM, SqliteCache, content_key, embed_cached
from rag_eval_lab.llm import Reply, UnfinishedReplyError


@pytest.fixture
def cache(tmp_path: Path) -> SqliteCache:
    return SqliteCache(tmp_path / "cache" / "test.sqlite")


def test_keys_depend_on_where_the_parts_are_split() -> None:
    assert content_key("ab", "c") != content_key("a", "bc")


def test_entries_survive_reopening_and_can_be_replaced(tmp_path: Path) -> None:
    SqliteCache(tmp_path / "c").put({"a": b"1", "b": b"2"})
    SqliteCache(tmp_path / "c").put({"b": b"3"})
    assert SqliteCache(tmp_path / "c").get(["a", "b", "x"]) == {"a": b"1", "b": b"3"}


def test_an_identical_request_is_answered_from_the_cache(cache: SqliteCache) -> None:
    llm = FakeLLM(lambda system, user: "Yes, it works.")

    first = CachedLLM(llm, cache).complete("s", "u")
    second = CachedLLM(llm, cache).complete("s", "u")

    assert len(llm.calls) == 1
    assert first == Reply("Yes, it works.", 2, 3, cached=False)
    assert second == Reply("Yes, it works.", 2, 3, cached=True)


def test_another_prompt_model_or_setting_is_another_request(cache: SqliteCache) -> None:
    llm = FakeLLM(lambda system, user: "ok")
    CachedLLM(llm, cache).complete("s", "u")
    CachedLLM(llm, cache).complete("s", "u2")
    CachedLLM(llm, cache).complete("s2", "u")
    llm.settings = {"think": False}
    CachedLLM(llm, cache).complete("s", "u")
    assert len(llm.calls) == 4

    other = FakeLLM(lambda system, user: "ok", model_id="other")
    assert not CachedLLM(other, cache).complete("s", "u").cached


def test_an_unfinished_reply_is_not_cached(cache: SqliteCache) -> None:
    def reply(system: str, user: str) -> str:
        raise UnfinishedReplyError("too long")

    llm = FakeLLM(reply)
    for _ in range(2):
        with pytest.raises(UnfinishedReplyError):
            CachedLLM(llm, cache).complete("s", "u")
    assert len(llm.calls) == 2


def test_only_new_texts_are_embedded_and_order_is_kept(cache: SqliteCache) -> None:
    embed_cached(FakeEmbedder(), ["a", "b"], cache)

    embedder = FakeEmbedder()
    vectors, hits = embed_cached(embedder, ["c", "b", "a", "c"], cache)

    assert embedder.embedded == ["c"]  # the repeated text is embedded once
    assert hits == 3
    np.testing.assert_array_equal(vectors, FakeEmbedder().embed(["c", "b", "a", "c"]))


def test_vectors_of_another_model_are_not_used(cache: SqliteCache) -> None:
    embed_cached(FakeEmbedder(), ["a"], cache)
    assert embed_cached(FakeEmbedder("other"), ["a"], cache)[1] == 0
