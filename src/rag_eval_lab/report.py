"""Latency, tokens, cost and cache hit rate of a set of request traces."""

from collections.abc import Sequence
from typing import Any

import numpy as np

STAGES = ("retrieve", "rerank", "generate", "total")


def percentiles(values: Sequence[float]) -> tuple[float, float]:
    """p50 and p95, interpolated linearly between the nearest values."""
    p50, p95 = np.percentile(values, [50, 95])
    return float(p50), float(p95)


def format_report(records: Sequence[dict[str, Any]]) -> str:
    # A request without tokens never got a reply (Ollama is down, for example): its latency and
    # cost say nothing about the system.
    replied = [r for r in records if r["completion_tokens"] > 0]
    cached = [r for r in replied if r["cached"]]
    generated = [r for r in replied if not r["cached"]]
    unfinished = sum(r["error"] is not None for r in replied)

    lines = [
        f"requests: {len(records)} ({len(generated)} sent to the model, {len(cached)} from the "
        f"cache, {len(records) - len(replied)} without a reply)",
        f"unfinished replies: {unfinished}",
    ]
    if not replied:
        return "\n".join(lines)
    lines.append(f"cache hit rate: {len(cached) / len(replied):.0%}")

    for title, group in (("sent to the model", generated), ("from the cache", cached)):
        if not group:
            continue
        lines += ["", f"{title:<20}{'p50':>10}{'p95':>10}"]
        for name in STAGES:
            seconds = [r["seconds"][name] for r in group if name in r["seconds"]]
            if seconds:
                p50, p95 = percentiles(seconds)
                label = f"  {name}" if name == "rerank" else name  # a part of retrieve
                lines.append(f"{label:<20}{p50:>9.2f}s{p95:>9.2f}s")

    if generated:
        lines.append("")
        for name, key in (
            ("prompt tokens", "prompt_tokens"),
            ("reply tokens", "completion_tokens"),
        ):
            p50, p95 = percentiles([r[key] for r in generated])
            lines.append(f"{name:<20}{p50:>10.0f}{p95:>10.0f}")

    cost = sum(r["cost_usd"] for r in replied)
    lines += [
        "",
        f"estimated cost: ${1000 * cost / len(replied):.2f} per 1000 requests, "
        f"${cost:.4f} for these {len(replied)}",
        "(at a hosted list price, see ADR-022; running locally costs nothing)",
    ]
    return "\n".join(lines)
