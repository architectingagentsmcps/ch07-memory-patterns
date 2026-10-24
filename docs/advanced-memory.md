# From approved notes to bounded memory context

Imagine a learner returning after yesterday's VLAN exercise. The application
should remember an approved difficulty, not silently turn every conversation
into a permanent fact. This extension distinguishes an **episode** ("I mixed up
these concepts") from a **semantic recollection** ("my retained explanation").
Neither is verified truth or permission to act.

The original Chapter lab and its API are unchanged. This additional Python-only
exercise uses its own SQLAlchemy table and an ephemeral SQLite database; it does
not need Docker, a model key, a neighboring repository or a paid service.

## Run the complete lifecycle

From the Chapter 7 repository, use Python 3.12 and the existing dependency lock.
For a new environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pilot.memory_context
.venv/bin/python -m pytest -q tests/test_memory_context.py
```

The JSON result follows five observations:

1. `before.memories` is empty: a proposal is not yet usable memory.
2. `after.memories` contains an approved episode, an approved semantic note and
   an independently approved extractive recap.
3. `other_owner.memories` is empty. Matching a tenant is insufficient; the
   learner must also match.
4. `deletion.derived_deleted` is `1`: forgetting the episode also removes its
   recap, rather than leaving its content in a derived primary row.
5. `final.memories` retains only the independent semantic note.

The example does not persist between runs. Application code can construct
`MemoryBank` with a configured SQLAlchemy engine for retained storage. That
requires deployment-specific authentication, encryption, migrations, retention
and backup controls; the lab's `Owner` is a caller-supplied synthetic identity,
not proof of a logged-in user.

## Follow the admission and retrieval boundaries

Read `pilot/memory_context.py`: `MemoryIn`, `MemoryBank.propose`, `approve`,
`summarize`, `context` and `forget`. Every read and mutation includes tenant and
owner predicates. Approval uses the expected revision and a conditional update.
Approved records are immutable through this interface; a correction requires
forgetting and proposing/approving a replacement.

Retrieval matches lexical terms, orders matches deterministically, and applies
record/count/content-character budgets. This is **not embedding-based semantic
search**: "semantic" describes the stored recollection, not the ranking method.
The default context limit is four memories and 1,600 content characters;
`omitted_matches` explains budget exclusions. A bank is limited to 200 rows.
Expired and proposed records never enter context.

`context` produces a JSON-encoded **user-data message**, not a system message.
Pass that message alongside fixed application instructions when building a
model request; do not splice its contents into system instructions. The lab
prints the actual resulting message payload but makes no model call. Content,
source, version, expiry, hashes and parent references travel together. Conflicting
notes remain visible as recollections; recency does not make one true.

## Consolidate without silently inventing knowledge

`summarize` creates a deterministic extractive recap from at most four approved
raw entries. It does not call a summarizing model, infer new facts, or recursively
summarize summaries. The recap is a new proposal requiring its own approval.
Its lifetime cannot exceed its earliest-expiring parent. Every retrieval and
approval rechecks the parent IDs and versions.

Try reducing the source TTL, changing the owner, approving a stale revision,
or requesting a one-character context budget. The tests make each boundary
measurable. Add a conflicting semantic note and inspect both entries rather
than assuming "newest wins."

Forgetting removes the primary entry and direct derived recaps. It cannot erase
previous responses, exported contexts, logs, replicas or backups. A real
deletion workflow must enumerate those stores separately. This example is not
autonomous learning, autobiographical intelligence or a production memory service.
