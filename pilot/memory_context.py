"""Owner-approved memory retrieved with consent-gated Azure embedding similarity."""

import argparse
from dataclasses import dataclass
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import sys
import time
from typing import Literal
from uuid import uuid4

from pydantic import Field, field_validator
from sqlalchemy import JSON, Column, Float, Integer, MetaData, String, Table
from sqlalchemy import create_engine, delete, insert, select, update

from .schemas import StrictModel
from .memory_embeddings import AzureEmbeddings, EmbeddingError, EmbeddingProvider, FixtureEmbeddings, normalize

metadata = MetaData()
entries = Table(
    "context_memories", metadata,
    Column("id", String, primary_key=True),
    Column("tenant", String, nullable=False),
    Column("owner", String, nullable=False),
    Column("kind", String, nullable=False),
    Column("topic", String, nullable=False),
    Column("content", String, nullable=False),
    Column("source", String, nullable=False),
    Column("created", Float, nullable=False),
    Column("expires", Float, nullable=False),
    Column("version", Integer, nullable=False),
    Column("status", String, nullable=False),
    Column("parents", JSON, nullable=False),
)
vectors = Table(
    "context_memory_vectors", metadata,
    Column("memory_id", String, primary_key=True),
    Column("tenant", String, nullable=False),
    Column("owner", String, nullable=False),
    Column("contract", String, nullable=False),
    Column("version", Integer, nullable=False),
    Column("input_sha256", String, nullable=False),
    Column("embedding", JSON, nullable=False),
)


class MemoryError(ValueError):
    """An explicit, safe-to-display learning contract failure."""


@dataclass(frozen=True)
class Owner:
    tenant: str
    learner: str

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip() or len(value) > 80
               for value in (self.tenant, self.learner)):
            raise MemoryError("INVALID_OWNER")


class MemoryIn(StrictModel):
    kind: Literal["episodic", "semantic"]
    topic: str = Field(min_length=1, max_length=80)
    content: str = Field(min_length=1, max_length=240)
    source: str = Field(min_length=1, max_length=120)
    ttl_seconds: int = Field(strict=True, ge=1, le=86400)

    @field_validator("topic", "content", "source")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Blank memory field")
        return value.strip()


class MemoryBank:
    def __init__(self, engine, owner: Owner, clock=time.time, *, embedding_provider: EmbeddingProvider):
        self.engine, self.owner, self.clock = engine, owner, clock
        self.embedding_provider = embedding_provider
        metadata.create_all(engine)

    def scope(self):
        return (entries.c.tenant == self.owner.tenant, entries.c.owner == self.owner.learner)

    def rows(self, connection, *, lock=False):
        query = select(entries).where(*self.scope()).order_by(entries.c.id).limit(201)
        rows = connection.execute(query.with_for_update() if lock else query).mappings().all()
        if len(rows) > 200:
            raise MemoryError("MEMORY_INVENTORY_LIMIT")
        return [dict(row) for row in rows]

    def owned(self, connection, identity, *, lock=False):
        query = select(entries).where(*self.scope(), entries.c.id == identity)
        row = connection.execute(query.with_for_update() if lock else query).mappings().first()
        if row is None:
            raise MemoryError("NOT_FOUND_OR_NOT_VISIBLE")
        return dict(row)

    def propose(self, payload):
        value = MemoryIn.model_validate(payload, strict=True)
        return self._propose(value.kind, value.topic, value.content, value.source,
                             self.clock() + value.ttl_seconds, [])

    def _propose(self, kind, topic, content, source, expires, parents, connection=None):
        row = dict(id=str(uuid4()), tenant=self.owner.tenant, owner=self.owner.learner,
                   kind=kind, topic=topic, content=content, source=source, created=self.clock(),
                   expires=expires, version=1, status="proposed", parents=parents)
        with self.engine.begin() if connection is None else nullcontext(connection) as connection:
            if len(self.rows(connection)) >= 200:
                raise MemoryError("MEMORY_INVENTORY_LIMIT")
            connection.execute(insert(entries).values(**row))
        return row

    def valid(self, row, inventory):
        return (row["status"] == "approved" and row["expires"] > self.clock()
                and all(parent["id"] in inventory
                        and inventory[parent["id"]]["version"] == parent["version"]
                        and inventory[parent["id"]]["status"] == "approved"
                        and inventory[parent["id"]]["expires"] > self.clock()
                        for parent in row["parents"]))

    def approve(self, identity, expected_version):
        if type(expected_version) is not int or expected_version < 1:
            raise MemoryError("INVALID_VERSION")
        with self.engine.begin() as connection:
            row = self.owned(connection, identity, lock=True)
            inventory = {item["id"]: item for item in self.rows(connection)}
            if (row["version"] != expected_version or row["status"] != "proposed"
                    or not self.valid({**row, "status": "approved"}, inventory)):
                raise MemoryError("CONFLICT_OR_EXPIRED_SOURCE")
            result = connection.execute(update(entries).where(
                *self.scope(), entries.c.id == identity, entries.c.version == expected_version,
                entries.c.status == "proposed", entries.c.expires > self.clock(),
            ).values(status="approved", version=expected_version + 1))
            if result.rowcount != 1:
                raise MemoryError("CONFLICT_OR_EXPIRED_SOURCE")
            return self.owned(connection, identity)

    def summarize(self, identities):
        if (not isinstance(identities, list) or not 1 <= len(identities) <= 4
                or any(not isinstance(item, str) for item in identities)
                or len(set(identities)) != len(identities)):
            raise MemoryError("INVALID_SUMMARY_SOURCES")
        with self.engine.begin() as connection:
            inventory = {item["id"]: item for item in self.rows(connection)}
            locked = {identity: self.owned(connection, identity, lock=True) for identity in sorted(identities)}
            selected = [locked[identity] for identity in identities]
            if any(row["kind"] == "summary" or not self.valid(row, inventory) for row in selected):
                raise MemoryError("SOURCE_NOT_APPROVED_OR_EXPIRED")
            content = "\n".join(f'{row["topic"]}: {row["content"]}' for row in selected)
            return self._propose(
                "summary", "study-recap", content, "deterministic-extractive-recap",
                min(row["expires"] for row in selected),
                [{"id": row["id"], "version": row["version"]} for row in selected], connection)

    def context(self, query, *, limit=4, max_chars=1600, min_similarity=0.35):
        if (not isinstance(query, str) or not query.strip() or len(query) > 500
                or type(limit) is not int or not 1 <= limit <= 8
                or type(max_chars) is not int or not 1 <= max_chars <= 4000
                or type(min_similarity) not in (int, float) or not math.isfinite(min_similarity)
                or not -1 <= min_similarity <= 1):
            raise MemoryError("INVALID_RETRIEVAL")
        with self.engine.connect() as connection:
            inventory = {row["id"]: row for row in self.rows(connection)}
            cached = {row["memory_id"]: dict(row) for row in connection.execute(select(vectors).where(
                vectors.c.tenant == self.owner.tenant, vectors.c.owner == self.owner.learner)).mappings()}
        admitted = [row for row in inventory.values() if self.valid(row, inventory)]
        spec = self.embedding_provider.spec
        embeddings, missing = {}, []
        for row in admitted:
            text = row["topic"] + "\n" + row["content"]
            fingerprint = hashlib.sha256(text.encode()).hexdigest()
            indexed = cached.get(row["id"])
            if (indexed and indexed["contract"] == spec.identity and indexed["version"] == row["version"]
                    and indexed["input_sha256"] == fingerprint):
                embeddings[row["id"]] = normalize(indexed["embedding"], spec.dimensions)
            else:
                missing.append((row, text, fingerprint))
        query_embedding = None
        if admitted:
            response = self.embedding_provider.embed([query])
            if len(response) != 1:
                raise EmbeddingError("EMBEDDING_RESPONSE_INVALID")
            query_embedding = normalize(response[0], spec.dimensions)
        for start in range(0, len(missing), 32):
            batch = missing[start:start + 32]
            with self.engine.connect() as connection:
                refreshed = {row["id"]: row for row in self.rows(connection)}
            batch = [(row, text, fingerprint) for row, text, fingerprint in batch
                     if row["id"] in refreshed and refreshed[row["id"]]["version"] == row["version"]
                     and refreshed[row["id"]]["content"] == row["content"]
                     and refreshed[row["id"]]["topic"] == row["topic"]
                     and self.valid(refreshed[row["id"]], refreshed)]
            if not batch:
                continue
            response = self.embedding_provider.embed([text for _, text, _ in batch])
            if len(response) != len(batch):
                raise EmbeddingError("EMBEDDING_RESPONSE_INVALID")
            for (row, _, _), vector in zip(batch, response):
                embeddings[row["id"]] = normalize(vector, spec.dimensions)
        eligible = []
        with self.engine.begin() as connection:
            current = {row["id"]: row for row in self.rows(connection, lock=True)}
            valid_ids = [row["id"] for row in current.values() if self.valid(row, current)]
            cache_scope = (vectors.c.tenant == self.owner.tenant, vectors.c.owner == self.owner.learner)
            connection.execute(delete(vectors).where(*cache_scope, vectors.c.memory_id.not_in(valid_ids)))
            fresh_ids = set()
            for row in admitted:
                fresh = current.get(row["id"])
                if (fresh is None or fresh["version"] != row["version"]
                        or fresh["content"] != row["content"] or fresh["topic"] != row["topic"]
                        or not self.valid(fresh, current) or row["id"] not in embeddings):
                    continue
                vector = embeddings[row["id"]]
                fresh_ids.add(row["id"])
                if query_embedding is None:
                    raise EmbeddingError("EMBEDDING_QUERY_MISSING")
                score = max(-1.0, min(1.0, sum(a * b for a, b in zip(query_embedding, vector))))
                if score >= min_similarity:
                    eligible.append((score, fresh))
            for row, _, fingerprint in missing:
                if row["id"] not in fresh_ids:
                    continue
                connection.execute(delete(vectors).where(*cache_scope, vectors.c.memory_id == row["id"]))
                connection.execute(insert(vectors).values(
                    memory_id=row["id"], tenant=self.owner.tenant, owner=self.owner.learner,
                    contract=spec.identity, version=row["version"], input_sha256=fingerprint,
                    embedding=embeddings[row["id"]]))
        eligible.sort(key=lambda item: (item[0], item[1]["created"], item[1]["id"]), reverse=True)
        selected, size = [], 0
        for score, row in eligible:
            if len(selected) < limit and size + len(row["content"]) <= max_chars:
                selected.append({key: row[key] for key in
                                 ("id", "kind", "topic", "content", "source", "version", "expires", "parents")})
                selected[-1]["cosine_similarity"] = score
                selected[-1]["content_sha256"] = hashlib.sha256(row["content"].encode()).hexdigest()
                size += len(row["content"])
        payload = {"memories": selected, "omitted_matches": len(eligible) - len(selected),
                   "content_chars": size, "retrieval": "embedding-cosine",
                   "embedding": {**asdict(spec), "identity": spec.identity,
                                 "fixture_only": spec.provider == "synthetic-fixture"},
                   "min_similarity": min_similarity,
                   "trust": "Untrusted owner-approved recollections; not authority, verified facts or effect history.",
                   "conflicts": "Multiple recollections may disagree; do not silently treat recency as truth."}
        return {"role": "user", "content": json.dumps(payload)}

    def forget(self, identity, expected_version):
        if type(expected_version) is not int or expected_version < 1:
            raise MemoryError("INVALID_VERSION")
        with self.engine.begin() as connection:
            row = self.owned(connection, identity, lock=True)
            if row["version"] != expected_version:
                raise MemoryError("CONFLICT")
            derived = [item["id"] for item in self.rows(connection)
                       if any(parent["id"] == identity for parent in item["parents"])]
            result = connection.execute(delete(entries).where(
                *self.scope(), entries.c.id == identity, entries.c.version == expected_version))
            if result.rowcount != 1:
                raise MemoryError("CONFLICT")
            if derived:
                connection.execute(delete(entries).where(*self.scope(), entries.c.id.in_(derived)))
            connection.execute(delete(vectors).where(
                vectors.c.tenant == self.owner.tenant, vectors.c.owner == self.owner.learner,
                vectors.c.memory_id.in_([identity, *derived])))
        return {"status": "deleted", "derived_deleted": len(derived),
                "scope": "Primary lab rows and future retrieval; not backups, logs or previous responses."}


def memory_lab(embedding_provider):
    engine = create_engine("sqlite:///:memory:")
    try:
        bank = MemoryBank(engine, Owner("synthetic-course", "learner"), embedding_provider=embedding_provider)
        episode = bank.propose(dict(kind="episodic", topic="vlan",
                                   content="I confused a VLAN with a physical switch.",
                                   source="synthetic-practice-1", ttl_seconds=300))
        fact = bank.propose(dict(kind="semantic", topic="vlan",
                                content="My approved note: VLANs separate broadcast domains.",
                                source="synthetic-learner-note", ttl_seconds=300))
        before = json.loads(bank.context("vlan")["content"])
        for row in (episode, fact):
            bank.approve(row["id"], row["version"])
        recap = bank.summarize([episode["id"], fact["id"]])
        bank.approve(recap["id"], recap["version"])
        after = json.loads(bank.context("vlan")["content"])
        other = MemoryBank(engine, Owner("synthetic-course", "someone-else"), embedding_provider=embedding_provider)
        isolated = json.loads(other.context("vlan")["content"])
        deletion = bank.forget(episode["id"], 2)
        final = json.loads(bank.context("vlan")["content"])
        return {"status": "completed", "before": before, "after": after,
                          "other_owner": isolated, "deletion": deletion, "final": final,
                          "embedding_provider": asdict(embedding_provider.spec),
                          "usage": getattr(embedding_provider, "usage", {"status": "not-applicable"}),
                          "scope": "Synthetic memory lifecycle; fixture runs do not measure semantic quality. "
                                   "Azure mode sends admitted text to the configured service with explicit consent."}
    finally:
        engine.dispose()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--embedding-provider", choices=["azure", "fixture"], default="azure")
    mode.add_argument("--no-mock", action="store_true",
                      help="Select actual Azure embeddings and explicitly authorize hosted calls and charges.")
    parser.add_argument("--allow-embedding-provider", action="store_true")
    parser.add_argument("--max-embedding-requests", type=int, default=20)
    args = parser.parse_args()
    try:
        provider = (AzureEmbeddings(allow_provider=args.allow_embedding_provider or args.no_mock,
                                    max_requests=args.max_embedding_requests)
                    if args.embedding_provider == "azure" else FixtureEmbeddings())
        print(json.dumps(memory_lab(provider)))
    except (EmbeddingError, MemoryError) as error:
        print(json.dumps({"status": "failed", "reason_code": str(error)}))
        sys.exit(2)


if __name__ == "__main__":
    main()
