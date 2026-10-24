# From approved notes to bounded memory context

Imagine a learner returning after yesterday's VLAN exercise. The application
should remember an approved difficulty, not silently turn every conversation
into a permanent fact. This extension distinguishes an **episode** ("I mixed up
these concepts") from a **semantic recollection** ("my retained explanation").
Neither is verified truth or permission to act.

The original Chapter lab and its API are unchanged. This additional Python-only
exercise uses SQLAlchemy memory/vector tables and an ephemeral SQLite database.
Its semantic retrieval backend is **Azure OpenAI embeddings**, with explicit
consent before hosted calls. It needs no Docker or neighboring repository.
An explicitly selected vector fixture supports offline plumbing tests; it is
not a trained embedding model or evidence of semantic quality.

## Run the complete lifecycle

From the Chapter 7 repository, use Python 3.12 and the existing dependency lock.
For a new environment:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m pilot.memory_context --embedding-provider fixture
.venv/bin/python -m pytest -q tests/test_memory_context.py tests/test_memory_embeddings.py
```

The offline fixture result follows five observations:

1. `before.memories` is empty: a proposal is not yet usable memory.
2. `after.memories` contains an approved episode, an approved semantic note and
   an independently approved extractive recap.
3. `other_owner.memories` is empty. Matching a tenant is insufficient; the
   learner must also match.
4. `deletion.derived_deleted` is `1`: forgetting the episode also removes its
   recap, rather than leaving its content in a derived primary row.
5. `final.memories` retains only the independent semantic note.

The example does not persist between runs. Application code can construct
`MemoryBank` with a configured SQLAlchemy engine and an explicit
`embedding_provider` for retained storage. That
requires deployment-specific authentication, encryption, migrations, retention
and backup controls; the lab's `Owner` is a caller-supplied synthetic identity,
not proof of a logged-in user.

## Configure actual Azure embeddings

Run `python -m pilot.memory_context` without consent and expect exit `2` with
`EXPLICIT_EMBEDDING_CONSENT_REQUIRED`, before credentials are read or an HTTP
client is created. There is no automatic lexical, token-hash or fixture fallback.

With authorization to send admitted memory text and queries to Azure and incur
charges, supply these through your private shell environment:

- `AZURE_OPENAI_ENDPOINT`: an HTTPS resource origin, with no credentials or path.
- `AZURE_OPENAI_API_KEY`: a private key; never put it in source or a report.
- `AZURE_OPENAI_API_VERSION`: a supported API revision.
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`: an approved embedding deployment, separate
  from the chapter's chat-proposer deployment.
- `AZURE_OPENAI_EMBEDDING_REVISION`: your reviewed model/version identifier.
- `AZURE_OPENAI_EMBEDDING_DIMENSIONS`: its configured vector size, for example
  `1536` for a compatible `text-embedding-3-small` deployment.

The CLI reads the process environment, not the Compose `.env` automatically.
The example configuration lists names only; export values through your approved
secret-handling workflow. Then run:

```bash
.venv/bin/python -m pilot.memory_context \
  --no-mock --max-embedding-requests 20
```

`--no-mock` selects the real Azure adapter and is explicit authorization for
hosted calls and charges. It is equivalent to the longer
`--embedding-provider azure --allow-embedding-provider` form. It cannot be
combined with `--embedding-provider fixture`; conflicting modes are rejected.
Missing configuration and provider failures exit `2`, never return a synthetic
answer. The normal runtime does not install the HTTP mocks used by unit tests.

The adapter sends real Azure `/embeddings` requests with the requested dimensions
and float encoding. It validates batch indices, dimensions, finite nonzero
vectors and response limits, and normalizes vectors before cosine scoring.
There are no redirects, inherited proxies, retries or error fallbacks. A run
is limited to 20 requests, 32 texts per batch, 1,600 characters per text, a
30-second overall embedding deadline and at most five seconds per request.
These are resource controls, not a monetary spending guarantee. Usage is
reported when available; missing usage is not zero cost.

## Retrieve and maintain the vector index

The ordering is **owner/tenant admission → approval/expiry checks → embedding
query and admitted documents → cosine ranking → bounded user-data context**.
Proposed, foreign-owner, expired and invalid-derived memories are excluded
before document embedding. Only the query is re-embedded on repeated retrieval;
document vectors are cached. The application rechecks sources before sending
each document batch and before retaining vectors or returning results.
Revocation cannot unsend a request already in flight.

The cache binds each vector to the memory ID, approved revision, embedding-input
hash, and embedding identity. That identity includes endpoint, deployment,
configured revision, API version and dimensions. A mismatch re-embeds admitted
documents; a corrupt vector fails explicitly. Never mix vectors from different
models or dimensions. The configured revision is an operator-maintained stamp,
not proof of the model behind an alias: update it whenever the deployment
changes, and retain the corresponding cloud configuration evidence.

`context` returns `retrieval: embedding-cosine`, embedding identity,
`cosine_similarity` per selected memory, and the configured threshold (default
`0.35`). Tune that threshold with representative, authorized evaluation data;
there is no universally correct value. Model-dependent hit counts may differ
from the fixture's five observations.

For a live semantic check, retain a note such as "VLANs separate broadcast
domains" and query "How can I keep layer-two traffic apart?" Inspect whether the
relevant note ranks ahead of unrelated approved memories despite different
wording. This is a test to perform, not a claimed live result. The automated
suite verifies cosine-driven ranking with controlled vectors and the real
adapter's request/response contract using mocked HTTP; no paid call or live
semantic-quality measurement is asserted.

## Follow the admission and retrieval boundaries

Read `pilot/memory_context.py`: `MemoryIn`, `MemoryBank.propose`, `approve`,
`summarize`, `context` and `forget`. Every read and mutation includes tenant and
owner predicates. Approval uses the expected revision and a conditional update.
Approved records are immutable through this interface; a correction requires
forgetting and proposing/approving a replacement.

Retrieval ranks embedding cosine scores, using creation time and ID only as
deterministic tie-breakers, and applies record/count/content-character budgets.
The default context limit is four memories and 1,600 content characters;
`omitted_matches` explains budget exclusions. A bank is limited to 200 rows.
Expired and proposed records never enter context.

`context` produces a JSON-encoded **user-data message**, not a system message.
Pass that message alongside fixed application instructions when building a
model request; do not splice its contents into system instructions. The lab
prints the actual resulting message payload; Azure mode makes embedding calls,
not chat/completion calls. Content,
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

Forgetting removes the primary entry, direct derived recaps and their cached
vectors. Expiry excludes records from retrieval and a subsequent context read
purges their cached vectors; it is not immediate physical deletion. Treat
embeddings as sensitive derived data, not anonymized text. Forgetting cannot erase
previous responses, exported contexts, logs, replicas or backups. A real
deletion workflow must enumerate those stores separately. This example is not
autonomous learning, autobiographical intelligence or a production memory service.
