"""The LLM interface and its Ollama implementation (ADR-001, ADR-014)."""

import json
import urllib.error
import urllib.request
from typing import Protocol
from urllib.parse import urlsplit

DEFAULT_URL = "http://127.0.0.1:11434"
_LOCAL_HOSTS = {"127.0.0.1", "localhost"}
# Ollama silently truncates prompts longer than its context window, so it is set explicitly:
# room for the instructions, five chunks of up to 510 tokens and the answer.
NUM_CTX = 8192


class LLM(Protocol):
    model_id: str

    def complete(self, system: str, user: str) -> str:
        """Return the model's reply to one system message and one user message."""
        ...


class OllamaLLM:
    """A model served by a local Ollama, called through `/api/chat` without streaming."""

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_URL,
        timeout: float = 600.0,
        think: bool | None = None,
    ) -> None:
        """`think` switches a reasoning model's thinking on or off; None keeps its default."""
        parts = urlsplit(base_url)
        if parts.scheme != "http" or parts.hostname not in _LOCAL_HOSTS:
            raise ValueError(f"Ollama must run on http://127.0.0.1 or localhost, not {base_url}")
        self.model_id = model
        self._url = base_url.rstrip("/") + "/api/chat"
        self._timeout = timeout
        self._think = think

    def complete(self, system: str, user: str) -> str:
        body: dict[str, object] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": 0, "seed": 0, "num_ctx": NUM_CTX},
        }
        if self._think is not None:
            body["think"] = self._think
        request = urllib.request.Request(  # noqa: S310 - the URL is checked to be local above
            self._url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310
                reply = json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Ollama returned {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"cannot reach Ollama at {self._url} ({error.reason}); is the container running?"
            ) from error
        return str(reply["message"]["content"])
