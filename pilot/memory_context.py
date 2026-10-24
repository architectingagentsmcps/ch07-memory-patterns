"""Bounded, owner-approved episodic and semantic memory; no model or external writes."""

from dataclasses import dataclass
from contextlib import nullcontext
import hashlib
import json
import re
import time
from typing import Literal
from uuid import uuid4

from pydantic import Field, field_validator
from sqlalchemy import JSON, Column, Float, Integer, MetaData, String, Table
from sqlalchemy import create_engine, delete, insert, select, update

from .schemas import StrictModel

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
    def __init__(self, engine, owner: Owner, clock=time.time):
        self.engine, self.owner, self.clock = engine, owner, clock
        metadata.create_all(engine)

    def scope(self):
        return (entries.c.tenant == self.owner.tenant, entries.c.owner == self.owner.learner)

    def rows(self, connection):
        rows = connection.execute(select(entries).where(*self.scope()).limit(201)).mappings().all()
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

    def context(self, query, *, limit=4, max_chars=1600):
        if (not isinstance(query, str) or not query.strip() or len(query) > 500
                or type(limit) is not int or not 1 <= limit <= 8
                or type(max_chars) is not int or not 1 <= max_chars <= 4000):
            raise MemoryError("INVALID_RETRIEVAL")
        terms = set(re.findall(r"\w+", query.casefold()))
        with self.engine.connect() as connection:
            inventory = {row["id"]: row for row in self.rows(connection)}
        eligible = []
        for row in inventory.values():
            score = len(terms & set(re.findall(r"\w+", (row["topic"] + " " + row["content"]).casefold())))
            if score and self.valid(row, inventory):
                eligible.append((score, row))
        eligible.sort(key=lambda item: (item[0], item[1]["created"], item[1]["id"]), reverse=True)
        selected, size = [], 0
        for score, row in eligible:
            if len(selected) < limit and size + len(row["content"]) <= max_chars:
                selected.append({key: row[key] for key in
                                 ("id", "kind", "topic", "content", "source", "version", "expires", "parents")})
                selected[-1]["lexical_score"] = score
                selected[-1]["content_sha256"] = hashlib.sha256(row["content"].encode()).hexdigest()
                size += len(row["content"])
        payload = {"memories": selected, "omitted_matches": len(eligible) - len(selected),
                   "content_chars": size, "retrieval": "lexical-overlap-not-embeddings",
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
        return {"status": "deleted", "derived_deleted": len(derived),
                "scope": "Primary lab rows and future retrieval; not backups, logs or previous responses."}


def main():
    engine = create_engine("sqlite:///:memory:")
    try:
        bank = MemoryBank(engine, Owner("synthetic-course", "learner"))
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
        other = MemoryBank(engine, Owner("synthetic-course", "someone-else"))
        isolated = json.loads(other.context("vlan")["content"])
        deletion = bank.forget(episode["id"], 2)
        final = json.loads(bank.context("vlan")["content"])
        print(json.dumps({"status": "completed", "before": before, "after": after,
                          "other_owner": isolated, "deletion": deletion, "final": final,
                          "scope": "Synthetic local memory; no autonomous factual learning or production qualification."}))
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
