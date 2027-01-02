"""The LLM interface and its Ollama implementation (ADR-001, ADR-014)."""

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlsplit

DEFAULT_URL = "http://127.0.0.1:11434"
# "ollama" is the service name inside the compose network (ADR-026).
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "ollama"}
# When the context overflows, Ollama silently drops part of the prompt and keeps generating.
# Prompts are at most about 2000 tokens, so capping the reply prevents that (ADR-018).
NUM_CTX = 6144
MAX_REPLY_TOKENS = 4096  # thinking included

GENERATOR_MODEL = "granite4.2:3b"  # ADR-018
JUDGE_MODEL = "qwen3:4b"  # ADR-019


@dataclass(frozen=True)
class Reply:
    text: str
    prompt_tokens: int
    completion_tokens: int  # thinking included
    cached: bool = False


class LLMError(RuntimeError):
    """The model gave no usable reply."""


class LLMTimeoutError(LLMError):
    """The model did not reply in time."""


class UnfinishedReplyError(LLMError):
    """The model reached the reply limit before it finished. The tokens were still used."""

    def __init__(self, message: str, prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class LLM(Protocol):
    model_id: str
    settings: Mapping[str, object]  # what else, besides the messages, can change a reply

    def complete(self, system: str, user: str) -> Reply:
        """Return the model's reply to one system message and one user message.

        Raises UnfinishedReplyError if the model does not finish within its reply limit.
        """
        ...


class OllamaLLM:
    """A model served by a local Ollama, called through `/api/chat` without streaming."""

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_URL,
        timeout: float = 600.0,
        think: bool | None = None,
        gpu_layers: int | None = None,
        num_ctx: int = NUM_CTX,
        max_reply_tokens: int = MAX_REPLY_TOKENS,
    ) -> None:
        """`think` switches a reasoning model's thinking on or off; None keeps its default.

        `gpu_layers` is how many layers go to the GPU; None lets Ollama decide, cautiously.
        The prompt and `max_reply_tokens` together must fit into `num_ctx`.
        """
        parts = urlsplit(base_url)
        if parts.scheme != "http" or parts.hostname not in _LOCAL_HOSTS:
            raise ValueError(f"Ollama must run on http://127.0.0.1 or localhost, not {base_url}")
        self.model_id = model
        self._url = base_url.rstrip("/") + "/api/chat"
        self._timeout = timeout
        self._max_reply_tokens = max_reply_tokens
        options = {
            "temperature": 0,
            "seed": 0,
            "num_ctx": num_ctx,
            "num_predict": max_reply_tokens,
        }
        if gpu_layers is not None:
            options["num_gpu"] = gpu_layers
        thinking = {} if think is None else {"think": think}
        self.settings: Mapping[str, object] = {"options": options, **thinking}

    def complete(self, system: str, user: str) -> Reply:
        body = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            **self.settings,
        }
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
            raise LLMError(f"Ollama returned {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise LLMError(
                f"cannot reach Ollama at {self._url} ({error.reason}); is the container running?"
            ) from error
        except TimeoutError as error:
            raise LLMTimeoutError(
                f"{self.model_id} did not reply within {self._timeout:.0f} seconds"
            ) from error
        prompt_tokens, completion_tokens = reply["prompt_eval_count"], reply["eval_count"]
        if reply["done_reason"] == "length":
            raise UnfinishedReplyError(
                f"{self.model_id} did not finish within {self._max_reply_tokens} tokens",
                prompt_tokens,
                completion_tokens,
            )
        return Reply(reply["message"]["content"], prompt_tokens, completion_tokens)
