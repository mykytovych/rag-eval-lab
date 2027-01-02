from typing import Any

import pytest

from rag_eval_lab.report import format_report, percentiles


def record(
    total: float, tokens: int = 100, cached: bool = False, error: str | None = None
) -> dict[str, Any]:
    return {
        "seconds": {"retrieve": 1.0, "generate": total - 1, "total": total},
        "prompt_tokens": 1000,
        "completion_tokens": tokens,
        "cached": cached,
        "error": error,
        "cost_usd": 0.0 if cached else 0.002,
    }


def test_percentiles_by_hand() -> None:
    # 1..5: the median is 3; p95 is at position 0.95 * 4 = 3.8, so 4 + 0.8 * (5 - 4).
    assert percentiles([5, 1, 4, 2, 3]) == pytest.approx((3.0, 4.8))


def test_report_by_hand() -> None:
    records = [record(10), record(20), record(30, error="too long"), record(2, cached=True)]
    records.append(record(1, tokens=0, error="cannot reach Ollama"))

    lines = format_report(records).splitlines()

    assert lines[0] == "requests: 5 (3 sent to the model, 1 from the cache, 1 without a reply)"
    assert lines[1] == "unfinished replies: 1"
    assert lines[2] == "cache hit rate: 25%"  # 1 of the 4 that got a reply
    totals = [line.split() for line in lines if line.startswith("total")]
    assert totals == [["total", "20.00s", "29.00s"], ["total", "2.00s", "2.00s"]]
    # 3 * 0.002 over 4 replies = 0.0015 each.
    assert any("$1.50 per 1000 requests, $0.0060 for these 4" in line for line in lines)


def test_report_without_any_reply() -> None:
    lines = format_report([record(1, tokens=0, error="cannot reach Ollama")]).splitlines()
    assert lines[0].endswith("1 without a reply)")
    assert len(lines) == 2
