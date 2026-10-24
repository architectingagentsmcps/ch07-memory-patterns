from dataclasses import replace
import json

import httpx
from httpx import Client as HTTPClient
import pytest
from sqlalchemy import create_engine, select, update

from pilot.memory_context import MemoryBank, Owner, vectors
from pilot.memory_embeddings import AzureEmbeddings, EmbeddingError, FixtureEmbeddings, normalize


@pytest.fixture
def configured(monkeypatch):
    for name, value in {
        "AZURE_OPENAI_ENDPOINT": "https://example.invalid",
        "AZURE_OPENAI_API_KEY": "synthetic-key",
        "AZURE_OPENAI_API_VERSION": "2024-10-21",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT": "synthetic-embedding",
        "AZURE_OPENAI_EMBEDDING_REVISION": "synthetic-revision-1",
        "AZURE_OPENAI_EMBEDDING_DIMENSIONS": "3",
    }.items():
        monkeypatch.setenv(name, value)


def transport(monkeypatch, handler):
    monkeypatch.setattr("pilot.memory_embeddings.httpx.Client",
                        lambda **kwargs: HTTPClient(transport=httpx.MockTransport(handler), **kwargs))


def envelope(count=1):
    return {"data": [{"index": index, "embedding": [3.0, 4.0, 0.0]} for index in range(count)],
            "usage": {"prompt_tokens": 4}}


@pytest.mark.parametrize("value", [[0, 0, 0], [1, 2], [True, 0, 0], ["1", 0, 0],
                                  [float("nan"), 0, 0], [float("inf"), 0, 0], [10 ** 400, 0, 0]])
def test_invalid_vectors_fail_explicitly(value):
    with pytest.raises(EmbeddingError, match="VECTOR_INVALID"):
        normalize(value, 3)


def test_no_consent_before_config_or_transport(monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.setattr("pilot.memory_embeddings.httpx.Client", lambda **_: pytest.fail("Network client constructed"))
    with pytest.raises(EmbeddingError, match="EXPLICIT_EMBEDDING_CONSENT_REQUIRED"):
        AzureEmbeddings()


@pytest.mark.parametrize("name,value", [
    ("AZURE_OPENAI_ENDPOINT", "http://example.invalid"),
    ("AZURE_OPENAI_ENDPOINT", "https://user:secret@example.invalid"),
    ("AZURE_OPENAI_ENDPOINT", "https://example.invalid/path"),
    ("AZURE_OPENAI_API_VERSION", "latest"),
    ("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "../other"),
    ("AZURE_OPENAI_EMBEDDING_REVISION", ""),
    ("AZURE_OPENAI_EMBEDDING_DIMENSIONS", "0"),
    ("AZURE_OPENAI_EMBEDDING_DIMENSIONS", "3073"),
])
def test_invalid_configuration_is_not_used(configured, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(EmbeddingError, match="CONFIGURATION"):
        AzureEmbeddings(allow_provider=True)


def test_native_wire_request_order_normalization_usage_and_no_proxy(configured, monkeypatch):
    seen = []
    def handler(request):
        seen.append(request)
        body = json.loads(request.content)
        assert body == {"input": ["one", "two"], "dimensions": 3, "encoding_format": "float"}
        payload = envelope(2)
        payload["data"].reverse()
        return httpx.Response(200, json=payload)
    transport(monkeypatch, handler)
    provider = AzureEmbeddings(allow_provider=True)
    assert provider.embed(["one", "two"]) == [[0.6, 0.8, 0.0], [0.6, 0.8, 0.0]]
    assert seen[0].url.path == "/openai/deployments/synthetic-embedding/embeddings"
    assert seen[0].headers["api-key"] == "synthetic-key"
    assert provider.usage == [{"prompt_tokens": 4}]
    assert "synthetic-key" not in repr(provider.spec)


@pytest.mark.parametrize("payload", [
    {}, {"data": []}, {"data": [{"index": True, "embedding": [1, 0, 0]}]},
    {"data": [{"index": 1, "embedding": [1, 0, 0]}]},
    {"data": [{"index": 0, "embedding": [1, 0]}]},
    {"data": [{"index": 0, "embedding": [0, 0, 0]}]},
    {"data": [{"index": 0, "embedding": ["1", 0, 0]}]},
])
def test_bad_provider_output_never_falls_back(configured, monkeypatch, payload):
    transport(monkeypatch, lambda _: httpx.Response(200, json=payload))
    with pytest.raises(EmbeddingError):
        AzureEmbeddings(allow_provider=True).embed(["query"])


@pytest.mark.parametrize("status", [302, 401, 429, 500])
def test_provider_errors_and_redirects_are_explicit(configured, monkeypatch, status):
    transport(monkeypatch, lambda _: httpx.Response(status, headers={"location": "https://untrusted.invalid"}))
    with pytest.raises(EmbeddingError, match="PROVIDER_UNAVAILABLE"):
        AzureEmbeddings(allow_provider=True).embed(["query"])


def test_request_budget_and_deadline_prevent_another_request(configured, monkeypatch):
    transport(monkeypatch, lambda _: httpx.Response(200, json=envelope()))
    provider = AzureEmbeddings(allow_provider=True, max_requests=1)
    provider.embed(["query"])
    with pytest.raises(EmbeddingError, match="REQUEST_BUDGET"):
        provider.embed(["query"])
    provider.deadline = 0
    with pytest.raises(EmbeddingError, match="TIMEOUT"):
        provider.embed(["query"])
    assert provider.requests == 1


def test_missing_usage_is_not_zero(configured, monkeypatch):
    payload = envelope()
    payload.pop("usage")
    transport(monkeypatch, lambda _: httpx.Response(200, json=payload))
    provider = AzureEmbeddings(allow_provider=True)
    provider.embed(["query"])
    assert provider.usage == [{"status": "unavailable"}]


def test_oversized_response_and_timeout(configured, monkeypatch):
    transport(monkeypatch, lambda _: httpx.Response(200, content=b"x" * (4 * 1024 * 1024 + 1)))
    with pytest.raises(EmbeddingError, match="RESPONSE_LIMIT"):
        AzureEmbeddings(allow_provider=True).embed(["query"])
    def timeout(request):
        raise httpx.ReadTimeout("synthetic", request=request)
    transport(monkeypatch, timeout)
    with pytest.raises(EmbeddingError, match="TIMEOUT"):
        AzureEmbeddings(allow_provider=True).embed(["query"])


def test_duplicate_batch_indices_rejected(configured, monkeypatch):
    payload = envelope(2)
    payload["data"][1]["index"] = 0
    transport(monkeypatch, lambda _: httpx.Response(200, json=payload))
    with pytest.raises(EmbeddingError, match="RESPONSE_INVALID"):
        AzureEmbeddings(allow_provider=True).embed(["one", "two"])


def test_real_adapter_flows_into_memory_context_without_hosted_inference(configured, monkeypatch):
    requests = []
    def handler(request):
        texts = json.loads(request.content)["input"]
        requests.extend(texts)
        return httpx.Response(200, json=envelope(len(texts)))
    transport(monkeypatch, handler)
    engine = create_engine("sqlite:///:memory:")
    try:
        store = MemoryBank(engine, Owner("synthetic", "learner"),
                           embedding_provider=AzureEmbeddings(allow_provider=True))
        row = approve(store)
        result = data(store, query="How can I keep layer-two traffic apart?")
        assert result["memories"][0]["id"] == row["id"]
        assert result["embedding"]["provider"] == "azure-openai"
        assert result["embedding"]["fixture_only"] is False
        assert requests == ["How can I keep layer-two traffic apart?",
                            "vlan\nBroadcast domains divide traffic."]
    finally:
        engine.dispose()


class ControlledEmbeddings(FixtureEmbeddings):
    def __init__(self):
        self.calls = []
        self.spec = replace(FixtureEmbeddings.spec, dimensions=2)

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[0.0, 1.0] if "literal-repeat" in text else [1.0, 0.0] for text in texts]


@pytest.fixture
def bank():
    engine = create_engine("sqlite:///:memory:")
    provider = ControlledEmbeddings()
    store = MemoryBank(engine, Owner("tenant", "learner"), embedding_provider=provider)
    yield store, provider
    engine.dispose()


def approve(store, content="Broadcast domains divide traffic.", topic="vlan"):
    row = store.propose({"kind": "semantic", "topic": topic, "content": content,
                         "source": "synthetic-note", "ttl_seconds": 300})
    return store.approve(row["id"], 1)


def data(store, query="segmentation", **kwargs):
    return json.loads(store.context(query, **kwargs)["content"])


def test_cosine_not_word_overlap_controls_ranking_and_threshold(bank):
    store, _ = bank
    semantic = approve(store)
    approve(store, content="segmentation literal-repeat", topic="segmentation")
    result = data(store)
    assert [row["id"] for row in result["memories"]] == [semantic["id"]]
    assert result["memories"][0]["cosine_similarity"] == 1.0
    assert result["retrieval"] == "embedding-cosine"
    assert result["embedding"]["fixture_only"] is True
    assert "lexical_score" not in result["memories"][0]
    assert len(data(store, min_similarity=0)["memories"]) == 2


def test_approved_vectors_cached_but_queries_reembedded_and_model_change_reindexes(bank):
    store, provider = bank
    row = approve(store)
    data(store)
    assert len(provider.calls) == 2
    data(store)
    assert len(provider.calls) == 3
    provider.spec = replace(provider.spec, revision="2")
    data(store)
    assert len(provider.calls) == 5
    with store.engine.connect() as connection:
        indexed = connection.execute(select(vectors)).mappings().one()
    assert indexed["contract"] == provider.spec.identity and indexed["version"] == row["version"]


def test_unapproved_expired_and_foreign_text_never_sent(bank):
    store, provider = bank
    store.propose({"kind": "episodic", "topic": "secret", "content": "unapproved",
                   "source": "synthetic", "ttl_seconds": 300})
    assert data(store)["memories"] == [] and provider.calls == []
    approve(store)
    other = MemoryBank(store.engine, Owner("tenant", "other"), embedding_provider=provider)
    assert data(other)["memories"] == [] and provider.calls == []
    store.clock = lambda: 10 ** 12
    assert data(store)["memories"] == [] and provider.calls == []


def test_forgetting_also_deletes_source_and_derived_vectors(bank):
    store, _ = bank
    row = approve(store)
    summary = store.summarize([row["id"]])
    store.approve(summary["id"], 1)
    data(store)
    with store.engine.connect() as connection:
        assert len(connection.execute(select(vectors)).all()) == 2
    store.forget(row["id"], 2)
    with store.engine.connect() as connection:
        assert connection.execute(select(vectors)).all() == []


def test_corrupt_cached_vectors_fail_instead_of_lexical_fallback(bank):
    store, _ = bank
    row = approve(store)
    data(store)
    with store.engine.begin() as connection:
        connection.execute(update(vectors).where(vectors.c.memory_id == row["id"]).values(embedding=[0, 0]))
    with pytest.raises(EmbeddingError, match="VECTOR_INVALID"):
        data(store)


def test_expiry_during_embedding_does_not_restore_or_return_memory(bank):
    store, provider = bank
    approve(store)
    original = provider.embed
    def expire_after_response(texts):
        response = original(texts)
        store.clock = lambda: 10 ** 12
        return response
    provider.embed = expire_after_response
    assert data(store)["memories"] == []
    assert len(provider.calls) == 1
    with store.engine.connect() as connection:
        assert connection.execute(select(vectors)).all() == []


@pytest.mark.parametrize("threshold", [True, float("nan"), 1.01, -1.01])
def test_invalid_threshold_is_rejected(bank, threshold):
    with pytest.raises(ValueError, match="INVALID_RETRIEVAL"):
        data(bank[0], min_similarity=threshold)


def test_cli_requires_consent_and_fixture_is_explicit(monkeypatch, capsys):
    from pilot.memory_context import main
    monkeypatch.setattr("sys.argv", ["memory_context"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["reason_code"] == "EXPLICIT_EMBEDDING_CONSENT_REQUIRED"
    monkeypatch.setattr("sys.argv", ["memory_context", "--embedding-provider", "fixture"])
    main()
    assert json.loads(capsys.readouterr().out)["after"]["embedding"]["fixture_only"] is True


def test_no_mock_flag_uses_actual_azure_adapter(configured, monkeypatch, capsys):
    from pilot.memory_context import main
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=envelope(len(json.loads(request.content)["input"])))
    transport(monkeypatch, handler)
    monkeypatch.setattr("pilot.memory_context.FixtureEmbeddings",
                        lambda: pytest.fail("Live mode selected the fixture"))
    monkeypatch.setattr("sys.argv", ["memory_context", "--no-mock"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["embedding_provider"]["provider"] == "azure-openai"
    assert report["after"]["embedding"]["fixture_only"] is False
    assert len(requests) == 3
    assert all(request.url.path == "/openai/deployments/synthetic-embedding/embeddings"
               for request in requests)


@pytest.mark.parametrize("arguments", [
    ["--no-mock", "--embedding-provider", "fixture"],
    ["--embedding-provider", "fixture", "--no-mock"],
])
def test_no_mock_cannot_be_combined_with_fixture(monkeypatch, capsys, arguments):
    from pilot.memory_context import main
    monkeypatch.setattr("sys.argv", ["memory_context", *arguments])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


def test_no_mock_provider_failure_never_falls_back(configured, monkeypatch, capsys):
    from pilot.memory_context import main
    transport(monkeypatch, lambda _: httpx.Response(503))
    monkeypatch.setattr("pilot.memory_context.FixtureEmbeddings",
                        lambda: pytest.fail("Provider failure fell back to fixture"))
    monkeypatch.setattr("sys.argv", ["memory_context", "--no-mock"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["reason_code"] == "EMBEDDING_PROVIDER_UNAVAILABLE"


def test_no_mock_missing_config_does_not_return_mock_results(configured, monkeypatch, capsys):
    from pilot.memory_context import main
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT")
    monkeypatch.setattr("pilot.memory_embeddings.httpx.Client",
                        lambda **_: pytest.fail("HTTP client constructed before configuration validation"))
    monkeypatch.setattr("sys.argv", ["memory_context", "--no-mock"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert json.loads(capsys.readouterr().out)["reason_code"] == "EMBEDDING_CONFIGURATION_REQUIRED"
