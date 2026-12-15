"""Embedding providers for the index step.

An embedder turns texts into L2-normalized float32 vectors, so a dot product is the cosine
similarity. The index uses BAAI's bge-m3 (1024 dimensions, multilingual) on Cloudflare Workers AI,
called over its REST API. Another provider only has to follow `Embedder`.
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Optional, Protocol, Sequence

import numpy as np

from podcast_skill.config import section

DEFAULT_MODEL = "@cf/baai/bge-m3"
DEFAULT_ACCOUNT_ENV = "CLOUDFLARE_ACCOUNT_ID"
DEFAULT_API_TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
API_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
# Network failures worth retrying: resets and drops (ConnectionError, URLError), timeouts (socket.timeout is
# not a TimeoutError before Python 3.10) and a response cut off mid-read (http.client.HTTPException).
NETWORK_ERRORS = (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout, http.client.HTTPException)


class Embedder(Protocol):
    model: str
    dimensions: Optional[int]   # None = the model's native size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dim), rows L2-normalized."""
        ...


def normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


Post = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


class CloudflareAPIError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Cloudflare Workers AI returned HTTP {status}: {message}")
        self.status = status


def _http_post(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 60) -> dict[str, Any]:
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:500]
        raise CloudflareAPIError(error.code, body) from None


class CloudflareEmbedder:
    """Workers AI text embeddings (`@cf/baai/bge-m3` by default) through the REST API.

    Needs the account ID and an API token with the "Workers AI" permission, read from the
    environment (or .env). bge-m3 uses no query/passage prefixes, so questions and chunks are
    embedded the same way.
    """

    dimensions: Optional[int] = None   # bge-m3 is always 1024; Workers AI cannot shrink it

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        account_env: str = DEFAULT_ACCOUNT_ENV,
        api_token_env: str = DEFAULT_API_TOKEN_ENV,
        batch_size: int = 32,
        retries: int = 5,
        post: Optional[Post] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.batch_size = batch_size
        self.retries = retries
        self._account_env = account_env
        self._api_token_env = api_token_env
        self._post = post or _http_post
        self._sleep = sleep

    def _credentials(self) -> tuple[str, str]:
        account = os.environ.get(self._account_env)
        token = os.environ.get(self._api_token_env)
        missing = [name for name, value in ((self._account_env, account), (self._api_token_env, token)) if not value]
        if missing:
            raise RuntimeError(
                f"Environment variable(s) {', '.join(missing)} not set. Put your Cloudflare account ID and an "
                f"API token with the Workers AI permission in .env: {self._account_env}=... {self._api_token_env}=..."
            )
        return account, token

    def _embed_batch(self, url: str, headers: dict[str, str], batch: list[str]) -> list[list[float]]:
        for attempt in range(self.retries + 1):
            try:
                body = self._post(url, headers, {"text": batch})
                break
            except (CloudflareAPIError, *NETWORK_ERRORS) as error:
                status = getattr(error, "status", None)
                if attempt == self.retries or (status is not None and status not in RETRY_STATUSES):
                    raise
                self._sleep(min(60, 2 * 2 ** attempt))
        if not body.get("success", True):
            raise RuntimeError(f"Cloudflare Workers AI error: {body.get('errors')}")
        data = (body.get("result") or {}).get("data")
        if not isinstance(data, list) or len(data) != len(batch):
            raise RuntimeError(f"Cloudflare returned {len(data or [])} embeddings for {len(batch)} texts")
        return data

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        account, token = self._credentials()
        url = API_URL.format(account=account, model=self.model)
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(url, headers, list(texts[start:start + self.batch_size])))
        return normalize(np.array(vectors, dtype=np.float32))


def build_embedder(config: dict[str, Any], model: Optional[str] = None) -> Embedder:
    cfg = section(config, "index")
    return CloudflareEmbedder(
        model=model or cfg.get("embedding_model") or DEFAULT_MODEL,
        account_env=cfg.get("account_id_env") or DEFAULT_ACCOUNT_ENV,
        api_token_env=cfg.get("api_token_env") or DEFAULT_API_TOKEN_ENV,
        batch_size=int(cfg.get("batch_size") or 32),
    )
