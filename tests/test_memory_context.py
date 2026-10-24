import json

import pytest
from pydantic import ValidationError
from sqlalchemy import create_engine

from pilot.memory_context import MemoryBank, MemoryError, Owner
from pilot.memory_embeddings import FixtureEmbeddings


@pytest.fixture
def bank():
    engine = create_engine("sqlite:///:memory:")
    clock = [100.0]
    value = MemoryBank(engine, Owner("tenant-a", "learner"), lambda: clock[0],
                       embedding_provider=FixtureEmbeddings())
    yield value, clock
    engine.dispose()


def propose(bank, **changes):
    return bank.propose({"kind": "episodic", "topic": "vlan", "content": "I practiced VLAN isolation.",
                         "source": "synthetic-1", "ttl_seconds": 100, **changes})


def memories(bank, **kwargs):
    return json.loads(bank.context("vlan", **kwargs)["content"])


def test_proposal_approval_and_user_data_boundary(bank):
    store, _ = bank
    row = propose(store)
    assert memories(store)["memories"] == []
    store.approve(row["id"], 1)
    message = store.context("vlan")
    assert message["role"] == "user"
    chosen = memories(store)["memories"][0]
    assert chosen["source"] == "synthetic-1" and chosen["version"] == 2
    assert len(chosen["content_sha256"]) == 64


@pytest.mark.parametrize("owner", [Owner("tenant-a", "other"), Owner("tenant-b", "learner")])
def test_scope_cannot_read_approve_or_delete(bank, owner):
    store, _ = bank
    row = propose(store)
    store.approve(row["id"], 1)
    other = MemoryBank(store.engine, owner, embedding_provider=FixtureEmbeddings())
    assert memories(other)["memories"] == []
    for action in (other.approve, other.forget):
        with pytest.raises(MemoryError, match="NOT_FOUND"):
            action(row["id"], 2)


@pytest.mark.parametrize("version", [True, 0, 2])
def test_stale_or_invalid_approval(bank, version):
    store, _ = bank
    row = propose(store)
    with pytest.raises(MemoryError):
        store.approve(row["id"], version)


@pytest.mark.parametrize("changes", [{"ttl_seconds": True}, {"ttl_seconds": 0}, {"kind": "instruction"},
                                   {"topic": " "}, {"content": " "}, {"source": " "},
                                   {"content": "x" * 241}, {"extra": "unknown"}])
def test_invalid_proposals(bank, changes):
    with pytest.raises(ValidationError):
        propose(bank[0], **changes)


def test_expiry_blocks_approval_and_context(bank):
    store, clock = bank
    expired, active = propose(store), propose(store)
    store.approve(active["id"], 1)
    clock[0] = 200
    assert memories(store)["memories"] == []
    with pytest.raises(MemoryError):
        store.approve(expired["id"], 1)


def test_summary_requires_approved_sources_and_separate_approval(bank):
    store, _ = bank
    row = propose(store)
    with pytest.raises(MemoryError):
        store.summarize([row["id"]])
    store.approve(row["id"], 1)
    summary = store.summarize([row["id"]])
    assert len(memories(store)["memories"]) == 1
    store.approve(summary["id"], 1)
    assert len(memories(store)["memories"]) == 2
    with pytest.raises(MemoryError):
        store.summarize([summary["id"]])
    deleted = store.forget(row["id"], 2)
    assert deleted["derived_deleted"] == 1 and memories(store)["memories"] == []
    with pytest.raises(MemoryError):
        store.approve(summary["id"], 2)


def test_expiring_parent_invalidates_summary(bank):
    store, clock = bank
    row = propose(store)
    store.approve(row["id"], 1)
    summary = store.summarize([row["id"]])
    store.approve(summary["id"], 1)
    clock[0] = 201
    assert memories(store)["memories"] == []


def test_budget_and_no_matches_are_explicit(bank):
    store, _ = bank
    row = propose(store)
    store.approve(row["id"], 1)
    result = memories(store, max_chars=1)
    assert result["memories"] == [] and result["omitted_matches"] == 1
    assert json.loads(store.context("unrelated")["content"])["memories"] == []


def test_disagreeing_semantic_recollections_are_not_collapsed(bank):
    store, _ = bank
    for content in ("My VLAN note says A.", "My VLAN note says not A."):
        row = propose(store, kind="semantic", content=content)
        store.approve(row["id"], 1)
    result = memories(store)
    assert len(result["memories"]) == 2 and "disagree" in result["conflicts"]


@pytest.mark.parametrize("identities", [[], ["missing"], ["same", "same"], [1]])
def test_bad_summary_sources(bank, identities):
    with pytest.raises(MemoryError):
        bank[0].summarize(identities)


@pytest.mark.parametrize("query,options", [("", {}), ("vlan", {"limit": True}),
                                        ("vlan", {"max_chars": 4001})])
def test_invalid_retrieval(bank, query, options):
    with pytest.raises(MemoryError):
        bank[0].context(query, **options)


def test_delete_requires_current_revision(bank):
    store, _ = bank
    row = propose(store)
    store.approve(row["id"], 1)
    with pytest.raises(MemoryError, match="CONFLICT"):
        store.forget(row["id"], 1)
    assert len(memories(store)["memories"]) == 1
