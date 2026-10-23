"""Approved, scoped memory. Local bearer capabilities are not production login."""

import hashlib
import secrets
import time
from typing import Literal
from uuid import UUID, uuid4

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, field_validator
from sqlalchemy import Column, Integer, MetaData, String, Table, UniqueConstraint
from sqlalchemy import delete, insert, select, update
from sqlalchemy.exc import IntegrityError

from .schemas import ErrorOut, StrictModel


MCP_TOOLS = []
metadata = MetaData()
learners = Table("memory_learners", metadata,
                 Column("id", String(36), primary_key=True),
                 Column("display_name", String(40), nullable=False),
                 Column("token_sha256", String(64), nullable=False, unique=True),
                 Column("expires_at", Integer, nullable=False))
memories = Table("approved_memories", metadata,
                 Column("id", String(36), primary_key=True),
                 Column("learner_id", String(36), nullable=False, index=True),
                 Column("topic_id", String(80), nullable=False),
                 Column("note", String(240), nullable=False),
                 Column("source_sha256", String(64), nullable=False),
                 Column("expires_at", Integer, nullable=False),
                 Column("revision", Integer, nullable=False),
                 UniqueConstraint("learner_id", "topic_id"))


def now():
    return int(time.time())


def initialize(store):
    metadata.create_all(store.engine)


class LearnerIn(StrictModel):
    display_name: str = Field(min_length=1, max_length=40)

    @field_validator("display_name")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Display name must not be blank")
        return value.strip()


class LearnerOut(StrictModel):
    id: str
    display_name: str
    token: str
    expires_at: int
    qualification: Literal["local-lab-capability-not-production-login"]


class MemoryIn(StrictModel):
    topic_id: str = Field(min_length=1, max_length=80)
    note: str = Field(min_length=1, max_length=240)
    approved: bool = Field(strict=True)
    ttl_seconds: int = Field(
        default=86400, strict=True, ge=5, le=2592000,
        description="Recommendation-use lifetime; expired rows stay owner-visible until forgotten/reset.")

    @field_validator("approved")
    @classmethod
    def consent_required(cls, value):
        if not value:
            raise ValueError("Explicit learner approval is required")
        return value

    @field_validator("note")
    @classmethod
    def nonblank(cls, value):
        if not value.strip():
            raise ValueError("Memory note must not be blank")
        return value.strip()


class EditIn(MemoryIn):
    expected_revision: int = Field(strict=True, ge=1)


class MemoryOut(StrictModel):
    id: str
    topic_id: str
    note: str
    expires_at: int
    revision: int
    source_sha256: str
    status: Literal["active", "expired", "source-changed"]


class MemoryList(StrictModel):
    learner_id: str
    memories: list[MemoryOut]


class Recommendation(StrictModel):
    topic_id: str
    title: str
    basis: Literal["learner-approved-active-memory"]


class Recommendations(StrictModel):
    learner_id: str
    recommendations: list[Recommendation]
    qualification: str


class ResetOut(StrictModel):
    deleted: int


def register(app, database, compare_handler, feature_tools):
    bearer = HTTPBearer(auto_error=False)
    errors = {401: {"model": ErrorOut}, 404: {"model": ErrorOut},
              409: {"model": ErrorOut}, 503: {"model": ErrorOut}}

    def principal(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
        if (credentials is None or credentials.scheme.casefold() != "bearer"
                or len(credentials.credentials) > 128):
            raise HTTPException(401, "LOCAL_CAPABILITY_REQUIRED")
        digest = hashlib.sha256(credentials.credentials.encode()).hexdigest()
        with database().engine.connect() as connection:
            row = connection.execute(select(learners).where(
                learners.c.token_sha256 == digest, learners.c.expires_at > now())).mappings().first()
        if row is None:
            raise HTTPException(401, "LOCAL_CAPABILITY_INVALID_OR_EXPIRED")
        return row["id"]

    def topics():
        return {d["id"]: d for d in database().snapshot()["documents"] if d["kind"] == "lesson"}

    def owned(identifier, owner, connection):
        row = connection.execute(select(memories).where(
            memories.c.id == str(identifier), memories.c.learner_id == owner)).mappings().first()
        if row is None:
            raise HTTPException(404, "MEMORY_NOT_FOUND")
        return row

    def public(row, sources):
        source = sources.get(row["topic_id"])
        status = ("expired" if row["expires_at"] <= now() else "source-changed"
                  if source is None or source["source_sha256"] != row["source_sha256"] else "active")
        return {key: row[key] for key in
                ("id", "topic_id", "note", "expires_at", "revision", "source_sha256")} | {"status": status}

    @app.post("/learners", response_model=LearnerOut, responses=errors)
    def create_learner(request: LearnerIn):
        """Mint a local demo capability. No client-supplied owner ID is authoritative."""
        identifier, token, expires = str(uuid4()), secrets.token_urlsafe(32), now() + 2678400
        with database().engine.begin() as connection:
            connection.execute(insert(learners).values(
                id=identifier, display_name=request.display_name,
                token_sha256=hashlib.sha256(token.encode()).hexdigest(), expires_at=expires))
        return {"id": identifier, "display_name": request.display_name, "token": token,
                "expires_at": expires, "qualification": "local-lab-capability-not-production-login"}

    @app.get("/memory", response_model=MemoryList, responses=errors)
    def list_memory(owner: str = Depends(principal)):
        sources = topics()
        with database().engine.connect() as connection:
            rows = connection.execute(select(memories).where(
                memories.c.learner_id == owner).order_by(memories.c.topic_id)).mappings().all()
        return {"learner_id": owner, "memories": [public(row, sources) for row in rows]}

    @app.post("/memory", response_model=MemoryOut, responses=errors)
    def remember(request: MemoryIn, owner: str = Depends(principal)):
        sources = topics()
        if request.topic_id not in sources:
            raise HTTPException(422, "UNKNOWN_LESSON")
        row = {"id": str(uuid4()), "learner_id": owner, "topic_id": request.topic_id,
               "note": request.note, "source_sha256": sources[request.topic_id]["source_sha256"],
               "expires_at": now() + request.ttl_seconds, "revision": 1}
        try:
            with database().engine.begin() as connection:
                connection.execute(insert(memories).values(**row))
        except IntegrityError as exc:
            raise HTTPException(409, "TOPIC_ALREADY_REMEMBERED") from exc
        return public(row, sources)

    @app.get("/memory/{memory_id}", response_model=MemoryOut, responses=errors)
    def get_memory(memory_id: UUID, owner: str = Depends(principal)):
        sources = topics()
        with database().engine.connect() as connection:
            row = owned(memory_id, owner, connection)
        return public(row, sources)

    @app.put("/memory/{memory_id}", response_model=MemoryOut, responses=errors)
    def edit(memory_id: UUID, request: EditIn, owner: str = Depends(principal)):
        sources = topics()
        if request.topic_id not in sources:
            raise HTTPException(422, "UNKNOWN_LESSON")
        with database().engine.begin() as connection:
            row = owned(memory_id, owner, connection)
            if request.topic_id != row["topic_id"]:
                raise HTTPException(409, "TOPIC_ID_IMMUTABLE")
            result = connection.execute(update(memories).where(
                memories.c.id == row["id"], memories.c.learner_id == owner,
                memories.c.revision == request.expected_revision).values(
                    note=request.note, expires_at=now() + request.ttl_seconds,
                    source_sha256=sources[request.topic_id]["source_sha256"],
                    revision=request.expected_revision + 1))
            if result.rowcount != 1:
                raise HTTPException(409, "STALE_REVISION")
            updated = owned(memory_id, owner, connection)
        return public(updated, sources)

    @app.delete("/memory/{memory_id}", response_model=ResetOut, responses=errors)
    def forget(memory_id: UUID, owner: str = Depends(principal)):
        with database().engine.begin() as connection:
            owned(memory_id, owner, connection)
            result = connection.execute(delete(memories).where(
                memories.c.id == str(memory_id), memories.c.learner_id == owner))
        return {"deleted": result.rowcount}

    @app.delete("/memory", response_model=ResetOut, responses=errors)
    def reset(owner: str = Depends(principal)):
        with database().engine.begin() as connection:
            result = connection.execute(delete(memories).where(memories.c.learner_id == owner))
        return {"deleted": result.rowcount}

    @app.get("/recommendations", response_model=Recommendations, responses=errors)
    def recommendations(owner: str = Depends(principal)):
        sources = topics()
        result = list_memory(owner)
        return {"learner_id": owner, "recommendations": [
            {"topic_id": row["topic_id"], "title": sources[row["topic_id"]]["title"],
             "basis": "learner-approved-active-memory"}
            for row in result["memories"] if row["status"] == "active"],
            "qualification": "Approved preferences only; no diagnosis, mastery score or exam prediction."}
