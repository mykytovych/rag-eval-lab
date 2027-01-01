"""One JSON line per request: chunks, prompt, answer, tokens, stage times, cost (ADR-021, 022)."""

import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

# Requests are free here. This is what the tokens would cost at IBM's list price for
# granite-4h-small on watsonx.ai, read on 2027-01-02 (ADR-022).
USD_PER_MILLION_INPUT = 0.0636
USD_PER_MILLION_OUTPUT = 0.265

_seconds: ContextVar[dict[str, float] | None] = ContextVar("seconds", default=None)


@contextmanager
def record_stages(seconds: dict[str, float]) -> Iterator[None]:
    """Collect the times of the stages that run inside the block into `seconds`."""
    token = _seconds.set(seconds)
    try:
        yield
    finally:
        _seconds.reset(token)


@contextmanager
def stage(name: str) -> Iterator[None]:
    """Time a block, also if it fails. Does nothing outside `record_stages`."""
    started = time.perf_counter()
    try:
        yield
    finally:
        seconds = _seconds.get()
        if seconds is not None:
            seconds[name] = time.perf_counter() - started


@dataclass
class Trace:
    question: str
    model: str
    system: str
    time: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    chunks: list[dict[str, object]] = field(default_factory=list)
    prompt: str = ""
    answer: str = ""
    error: str | None = None
    cached: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # "total" holds "retrieve" and "generate"; "rerank" is a part of "retrieve".
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float:
        """The estimated price of the tokens; a cached reply uses none."""
        if self.cached:
            return 0.0
        return (
            self.prompt_tokens * USD_PER_MILLION_INPUT
            + self.completion_tokens * USD_PER_MILLION_OUTPUT
        ) / 1_000_000


def append_trace(path: Path, trace: Trace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {**asdict(trace), "cost_usd": trace.cost_usd}
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record) + "\n")
