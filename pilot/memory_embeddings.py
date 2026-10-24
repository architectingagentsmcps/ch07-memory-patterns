"""Consent-gated Azure embeddings; no lexical, hash-vector or fixture fallback."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
import re
import time
from typing import Protocol
from urllib.parse import quote, urlsplit

import httpx


class EmbeddingError(ValueError):
    pass


@dataclass(frozen=True)
class EmbeddingSpec:
    provider: str
    deployment: str
    revision: str
    api_version: str
    dimensions: int
    origin: str

    @property
    def identity(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


class EmbeddingProvider(Protocol):
    spec: EmbeddingSpec

    def embed(self, texts: list[str]) -> list[list[float]]: ...


def normalize(vector, dimensions):
    if (not isinstance(vector, list) or len(vector) != dimensions
            or any(type(value) not in (int, float) for value in vector)):
        raise EmbeddingError("EMBEDDING_VECTOR_INVALID")
    try:
        values = [float(value) for value in vector]
    except (ValueError, OverflowError) as error:
        raise EmbeddingError("EMBEDDING_VECTOR_INVALID") from error
    if not all(math.isfinite(value) for value in values):
        raise EmbeddingError("EMBEDDING_VECTOR_INVALID")
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise EmbeddingError("EMBEDDING_VECTOR_INVALID")
    return [value / norm for value in values]


class AzureEmbeddings:
    def __init__(self, *, allow_provider=False, max_requests=20):
        if allow_provider is not True:
            raise EmbeddingError("EXPLICIT_EMBEDDING_CONSENT_REQUIRED")
        if type(max_requests) is not int or not 1 <= max_requests <= 20:
            raise EmbeddingError("EMBEDDING_BUDGET_INVALID")
        names = ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION",
                 "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "AZURE_OPENAI_EMBEDDING_REVISION",
                 "AZURE_OPENAI_EMBEDDING_DIMENSIONS")
        values = [os.environ.get(name, "").strip() for name in names]
        if not all(values):
            raise EmbeddingError("EMBEDDING_CONFIGURATION_REQUIRED")
        endpoint, key, api, deployment, revision, dimensions = values
        try:
            url = urlsplit(endpoint)
            valid = (url.scheme == "https" and bool(url.hostname) and url.port in (None, 443)
                     and not url.username and not url.password and not url.query
                     and not url.fragment and url.path in ("", "/"))
        except ValueError:
            valid = False
        if (not valid or not re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:-preview)?", api)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", deployment)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", revision)
                or not re.fullmatch(r"[1-9][0-9]{0,3}", dimensions)
                or not 1 <= int(dimensions) <= 3072
                or any(ord(character) < 33 or ord(character) > 126 for character in key)):
            raise EmbeddingError("EMBEDDING_CONFIGURATION_INVALID")
        self.spec = EmbeddingSpec("azure-openai", deployment, revision, api, int(dimensions),
                                  endpoint.rstrip("/"))
        self._key = key
        self._url = self.spec.origin + "/openai/deployments/" + quote(deployment, safe="") + "/embeddings"
        self.requests, self.max_requests, self.usage = 0, max_requests, []
        self.deadline = time.monotonic() + 30

    def embed(self, texts):
        if (not isinstance(texts, list) or not 1 <= len(texts) <= 32
                or any(not isinstance(text, str) or not text.strip() or len(text) > 1600 for text in texts)):
            raise EmbeddingError("EMBEDDING_INPUT_INVALID")
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise EmbeddingError("EMBEDDING_TIMEOUT")
        if self.requests >= self.max_requests:
            raise EmbeddingError("EMBEDDING_REQUEST_BUDGET")
        self.requests += 1
        try:
            with httpx.Client(timeout=min(5, remaining), trust_env=False, follow_redirects=False) as client:
                with client.stream("POST", self._url, params={"api-version": self.spec.api_version},
                                   headers={"api-key": self._key},
                                   json={"input": texts, "dimensions": self.spec.dimensions,
                                         "encoding_format": "float"}) as response:
                    if not 200 <= response.status_code < 300:
                        raise EmbeddingError("EMBEDDING_PROVIDER_UNAVAILABLE")
                    body = bytearray()
                    for block in response.iter_bytes():
                        body.extend(block)
                        if len(body) > 4 * 1024 * 1024:
                            raise EmbeddingError("EMBEDDING_RESPONSE_LIMIT")
                        if time.monotonic() >= self.deadline:
                            raise EmbeddingError("EMBEDDING_TIMEOUT")
            if time.monotonic() >= self.deadline:
                raise EmbeddingError("EMBEDDING_TIMEOUT")
            envelope = json.loads(body)
            data = envelope["data"]
            if (not isinstance(data, list) or len(data) != len(texts)
                    or any(not isinstance(row, dict) or type(row.get("index")) is not int for row in data)
                    or {row["index"] for row in data} != set(range(len(texts)))):
                raise EmbeddingError("EMBEDDING_RESPONSE_INVALID")
            vectors = [normalize(row["embedding"], self.spec.dimensions)
                       for row in sorted(data, key=lambda row: row["index"])]
            usage = envelope.get("usage")
            self.usage.append({"prompt_tokens": usage["prompt_tokens"]}
                              if isinstance(usage, dict) and type(usage.get("prompt_tokens")) is int
                              and usage["prompt_tokens"] >= 0 else {"status": "unavailable"})
            return vectors
        except httpx.TimeoutException as error:
            raise EmbeddingError("EMBEDDING_TIMEOUT") from error
        except httpx.HTTPError as error:
            raise EmbeddingError("EMBEDDING_PROVIDER_UNAVAILABLE") from error
        except (KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as error:
            raise EmbeddingError("EMBEDDING_RESPONSE_INVALID") from error


class FixtureEmbeddings:
    """Explicit plumbing fixture, never semantic-model quality evidence."""

    spec = EmbeddingSpec("synthetic-fixture", "fixed-vectors", "1", "fixture", 3, "local-no-inference")

    def embed(self, texts):
        return [[0.0, 1.0, 0.0] if text == "unrelated" else [1.0, 0.0, 0.0] for text in texts]
