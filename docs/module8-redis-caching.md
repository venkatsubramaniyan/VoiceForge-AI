# Module 8: Redis retrieval caching

## 1. Objectives and implementation status

Module 8 provides an independently testable, opt-in exact-match cache around the
existing `AzureSearchRetrievalService`. It caches structured retrieved evidence,
not generated insurance answers. The existing source still performs embedding
generation and hybrid Azure AI Search with mandatory ACL prefiltering.

**This is not a production authorization or document-publication system.**
Repository inspection found an injectable Module 7 authenticator, but no real
authorization-revision service, authoritative published-document manifest, or
publication-revision service. Consequently, neither the existing voice pipeline
nor `MemoryRuntime` / `MemoryConversationAdapter` is wired to this wrapper.
Mem0, Qdrant, conversation behavior and source retrieval are unchanged.

Implemented and verified locally:

- Evidence JSON serialization, TTL and exact cache-aside lookup.
- Tenant, customer, policy, principal, authorization-revision, publication-revision
  and source-profile separation.
- Explicit allowed document/version manifest checks.
- Fail-closed handling of unavailable or changing trusted metadata.
- Redis availability fallback to normal authorized source retrieval.
- Bounded lock waiting, ownership-checked release and fenced cache writes.
- Retired-scope physical cleanup without changing authoritative publication state.
- Unit/SDK-mocked tests and real local Redis integration tests.

A genuine Azure Search/OpenAI/Redis test is implemented, opt-in, and **passed**
using the configured approved Module 6 test principal. The final combined run
completed with **157 passed, 1 skipped**. See sections 11-13 for the measured
results and the distinction between controlled fixtures and production services.

## 2. Architecture

```text
application-authenticated operation
  -> trusted backend scope resolver (NOT implemented here)
     tenant/customer/policy + validated ACL principals
     authorization revision + publication revision
     allowed published (document_id, blob_version_id) manifest
     source profile identity
  -> normalize exact question + top_k
  -> versioned Redis evidence lookup
     hit -> strict JSON validation -> re-resolve scope -> verify versions -> return
     miss/corrupt -> distributed lock
       owner -> double-check cache -> existing authorized hybrid retrieval
             -> validate evidence + re-resolve scope
             -> atomic store only while still owning lock, with TTL
             -> owner-checked release -> final scope check -> return
       waiter -> bounded polling + fresh scope checks
              -> hit, acquire expired/released lock, or authorized source fallback
     Redis unavailable -> authorized source, without unowned writes
```

Relevant implementation:

- [Redis client and settings](../src/voiceforge/cache/redis_cache.py)
- [Trusted-scope contract and key construction](../src/voiceforge/cache/retrieval_keys.py)
- [Cache-aside retrieval wrapper](../src/voiceforge/cache/cached_retrieval.py)
- [Unchanged hybrid retrieval](../src/voiceforge/rag/retrieval.py)
- [Unchanged mandatory ACL builder](../src/voiceforge/rag/acl.py)
- [Module 7 integration boundary](module7-memory.md)

`RetrievalSource` and `RetrievalCache` are structural typing contracts for the
real services and test doubles. They do not create an alternate authorization
path. There is deliberately no resolver that trusts HTTP fields, speech, model
output, customer-supplied identity strings, or hardcoded production revisions.

## 3. Redis setup and configuration

Reuse the existing Docker Redis instance. No new cloud resources are needed.
For a machine without Redis, this is a local-only example; do not start a second
instance on an occupied port:

```powershell
docker run --name voiceforge-redis -p 127.0.0.1:6379:6379 -d redis:8-alpine
uv sync --locked
```

`RedisSettings` reads the project-root `.env` explicitly, regardless of current
working directory. Environment variables retain the normal BaseSettings override
precedence. Deployment-specific values and credentials stay outside Git.
`pydantic-settings` is now an explicit dependency instead of relying on its
transitive installation; the Redis dependency and lockfile are included.

| Setting | Default | Purpose |
| --- | --- | --- |
| `REDIS_HOST` | `localhost` | Existing Redis host |
| `REDIS_PORT` | `6379` | Existing port |
| `REDIS_DB` | `0` | Logical database |
| `REDIS_CACHE_TTL_SECONDS` | `3600` | Positive evidence TTL |
| `REDIS_SOCKET_TIMEOUT_SECONDS` | `5` | Positive connect and socket-operation timeout |
| `REDIS_LOCK_TTL_SECONDS` | `30` | Positive lock lease, minimum one millisecond |
| `REDIS_LOCK_WAIT_SECONDS` | `1` | Nonnegative polling budget |
| `REDIS_LOCK_POLL_SECONDS` | `0.05` | Positive polling interval |
| `REDIS_SSL` | `false` | Enable TLS for non-local Redis |
| `REDIS_USERNAME` | unset | Optional Redis ACL user |
| `REDIS_PASSWORD` | unset | Optional secret; excluded from settings repr |

Invalid limits and nonfinite durations are rejected. Explicit Redis retry count
is zero; request processing does not inherit long default connection retries.
Both connect and socket timeouts are configured. Select shorter timeouts in
`.env` after measuring the intended voice deployment; these defaults are not a
voice-latency service-level guarantee.

For production, Redis must be a protected trusted backend with private
connectivity, least-privilege ACLs, TLS and appropriate retention. Hashed key
components are not encryption: cached evidence contains source text. Untrusted
writers could forge schema-valid payloads; this implementation does not sign
payloads or independently reauthorize every cached chunk against Search.

## 4. Cache-aside and evidence serialization

`CachedRetrievalService.retrieve(question, top_k=5)` validates the query and scope
before Redis access. A miss calls the existing source with the resolver's ACL
principals. A Pydantic `TypeAdapter(list[RetrievedEvidence])` serializes and
restores chunk/document IDs, document name, blob version, pages and content.

Source results must validate and belong to the resolved document/version
manifest. More than `top_k` results are rejected. Errors, invalid evidence,
out-of-scope versions and empty source results are not cached. A cache hit must
pass strict JSON validation, current-scope comparison and manifest checks.
Returned lists are independently deserialized; caller mutation does not alter
the Redis payload.

Malformed JSON or invalid model fields are logged, deleted when possible and
reloaded from the authorized source. Valid JSON containing an unauthorized or
obsolete document version is a security failure, not an availability bypass.
Resolver errors are outside the cache-deserialization exception handler: in
particular, a resolver `ValueError` during a hit cannot silently become a source
request using the old scope.

## 5. L1 exact-match caching

The v2 key structure is:

```text
voiceforge:rag:retrieval:v2:<isolation-hash>:<scope-revision-hash>:<query-hash>
```

- Isolation hash: tenant, customer, policy and source profile.
- Revision hash: authorization revision, publication revision, canonical ACL
  principals and sorted published-document versions.
- Query hash: normalized exact question and `top_k`.

Whitespace is trimmed and collapsed identically for the key and source query.
Unlike the earlier experiment, case is preserved to avoid conflating
case-sensitive identifiers. Paraphrases do not share entries. ACL principal
ordering and manifest ordering do not change the key. `source_id` must identify
the backend/index, embedding deployment/dimensions and retrieval configuration;
the trusted application must change it when retrieval semantics change.

The v2 format intentionally does not reuse older v1 experimental keys. Existing
v1 entries can expire through their TTL; no broad Redis flush is performed.

## 6. Experimental L2 semantic caching

The existing [learning experiments](../learning/redis/) are preserved and are not
imported or activated by the live runtime or this wrapper.

Embedding similarity alone previously produced unsafe insurance-question false
positives: negation, inclusion/exclusion, maternity versus hospitalization,
network status and submission versus settlement deadlines are materially
different. Conservative GPT validation improved precision on a small fixture
set, but does not establish a safe production threshold.

The earlier operator-reported embedding-plus-validation observation was roughly
**18.3 seconds**. It was not remeasured for this implementation. The existing
latency comparison also uses a previous candidate similarity and simulated
source delays, not a measured live Redis vector search or Azure Search benchmark.
No new accuracy percentage, API-cost estimate or production precision claim is
made here.

Semantic lookup incurs embedding calls and potentially additional LLM tokens and
round trips. L1 avoids these entirely on a hit. L2 remains learning-only; there
is no automatic GPT validation on every voice request and no semantic promotion
into the application's exact cache.

## 7. Authorization-aware isolation

`RetrievalCacheScope` is immutable metadata, **not an authentication credential**.
A real backend resolver must:

1. Authenticate the request independently of customer text.
2. Resolve current tenant, customer, policy and effective Search principals.
3. Supply current authorization/publication revisions and allowed immutable
   document versions.
4. Bind this information to the correct Search/index configuration.
5. Fail explicitly if current metadata cannot be obtained.

All identifiers/revisions must be nonempty; principals must be a nonempty tuple
of valid strings. The manifest must be a nonempty tuple with one nonempty blob
version per allowed document. Invalid, missing or unavailable scope fails closed
before cache reuse. It does not fall back using guessed principals.

The resolver is consulted on every operation, around source retrieval, while
waiting, and before returning cached evidence. State changes cause an explicit
error requiring a fresh operation. Redis outages do not suppress those checks.
Changing authorization revision, effective principals or isolation fields makes
old entries ineligible even if physical deletion has not completed.

The source's mandatory ACL filter remains intact. The additional manifest check
rejects source evidence outside the intended policy/document set. Because the
unchanged source query only prefilters ACLs, an index containing mixed
publications may return old or irrelevant versions and cause rejection; the
wrapper does not silently drop them or claim a correct published-only ranking.

## 8. Document-version handling

Every cached and newly retrieved item must match a `(document_id,
blob_version_id)` in the current trusted manifest. A revision string alone is not
sufficient: a new namespace must not be filled with an old indexed blob.

The authoritative publication system must keep the previous version active
until the replacement is fully indexed and validated. It must atomically advance
the manifest and revision only after successful publication. An ingestion failure
must leave that state unchanged. This lifecycle is a Module 20 dependency, not a
new registry fabricated by Module 8.

Cache/source scope rechecks reduce in-flight stale-return windows but are not an
atomic transaction with an external publication service. Strong linearizable
publication-versus-response guarantees, revision non-reuse and in-flight fencing
need an authoritative protocol. Those guarantees are not claimed here.

## 9. Invalidation foundation and Module 20 events

`RedisCacheService.invalidate_scope(retired_scope)` scans only that exact hashed
v2 evidence namespace and deletes obsolete entries. It excludes lock keys and
does not touch unrelated experiments, other tenants or the current revision.
Repeated or delayed cleanup of the same retired scope is safe. Failures propagate
so an event consumer can report them and retry; they are not reported as success.

Logical invalidation is immediate for operations resolving a changed trusted
scope: current lookups cannot address the old namespace. Physical cleanup is
secondary and can be retried without advancing or rolling back publication.
TTL also limits residual entries.

Module 20 must integrate:

1. Stage and index a replacement without activating it.
2. Verify indexing success, chunk completeness, embeddings and ACL metadata.
3. Atomically publish the approved manifest with a fresh non-reused revision.
4. Durably emit publication/permission/deletion events (for example via an
   outbox and the existing event-driven ingestion infrastructure).
5. Resolve all affected retired scopes, including affected customer/principal
   combinations, and call physical cleanup with bounded retry/backoff.
6. Handle duplicate and out-of-order events without reusing retired revisions or
   restoring old active state.
7. Retain tombstones for deletions/revocations, reconcile missed events and
   address in-flight writes after a cleanup scan.

No reverse document-to-cache-scope registry or durable event consumer is added
here. A scope scan may miss a late old-owner write; changed revisions still make
it ineligible, but physical removal then requires another cleanup or TTL expiry.
Cleanup must run outside the voice request path.

## 10. Redis resilience, locking and stampede prevention

- Read/connection/timeouts and invalid UTF-8 cache bytes are logged and bypassed.
- Write failure does not discard successfully authorized source evidence.
- Lock acquisition failure uses normal authorized source retrieval.
- Each owner uses a random per-attempt token and an expiring `SET NX PX` lease.
- The owner double-checks the cache after acquiring the lock.
- A Lua compare-and-delete script releases only the owner's token.
- A separate Lua compare-and-set script stores evidence and TTL only if the
  writer still owns the lease. Expired owners cannot overwrite newer results.
- Release failure is reported without masking source/security exceptions.
- Waiters poll within the configured budget and retry lock acquisition after
  expiry/release. On timeout, they retrieve authorized evidence without writing
  an unowned cache entry.
- Scope is rechecked after lock release as well as around source retrieval.

This is best-effort stampede reduction, not exactly-once source execution.
Slow retrieval beyond the lease, Redis failure or exhausted wait budgets can
produce multiple authorized source calls. There is no lease renewal or global
source concurrency limiter yet.

The wait budget bounds polling/sleeping, not the entire request: individual Redis
connect/socket operations and source retrieval have separate timeout costs.
This synchronous implementation targets the repository's existing sync source.
The two-key Lua write assumes a single Redis instance; Redis Cluster hash-slot
support has not been implemented or certified.

## 11. Real Azure AI Search integration

The [opt-in live test](../tests/cache/test_cache_live_azure.py) reuses the configured
Azure OpenAI endpoint/deployment, Azure Search endpoint/index, local Redis and
`DefaultAzureCredential` Entra authentication. It does not use or print API keys,
create Azure resources, mutate indexed documents, open Qdrant, or change the
conversation pipeline.

Required project-root `.env` settings:

| Setting | Verification status on 2026-11-03 |
| --- | --- |
| `AZURE_OPENAI_ENDPOINT` | Configured; value not disclosed |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Configured |
| `AZURE_SEARCH_ENDPOINT` | Configured |
| `AZURE_SEARCH_INDEX_NAME` | Configured |
| `MEMORY_TEST_TENANT_ID` | Configured operator fixture |
| `MEMORY_TEST_CUSTOMER_ID` | Configured operator fixture |
| `MEMORY_TEST_PRINCIPALS_JSON` | Configured approved Module 6 principal; live verification passed |

`MEMORY_TIMEOUT_SECONDS` is reused when present (otherwise 60 seconds).
`CACHE_LIVE_QUESTION` is optional; the default is a synthetic hospitalization
coverage question. Redis uses the settings in section 3. A working Entra identity
needs Search query access and embedding-deployment inference permission.
The final live run successfully exercised Entra authentication, actual embedding
inference and ACL-filtered hybrid Search retrieval. Earlier token acquisition
had one transient OpenAI failure followed by a successful retry; no automatic
retry was added to the test to hide failures.

The user supplies backend-approved test principals locally; an Entra identity
does not by itself establish the customer's `allowed_principals` authorization.
The principal was already declared in the existing Module 6 ACL integration
fixture and included in ingestion configuration. Read-only live verification
confirmed 30 ACL-visible chunks for the existing Event Grid test PDF and that
the Module 8 question retrieves that document. No production ACLs were changed,
and the test never enumerates document ACLs to invent authorization.

Once configured, the test:

1. Calls real ACL-filtered hybrid retrieval to obtain an observed fixture
   document/version snapshot.
2. Creates a unique isolated test scope with explicitly fixture-only revisions.
3. Executes a cache miss through real Search and OpenAI and stores actual
   Pydantic evidence in real Redis with TTL.
4. Repeats an equivalent exact question, verifies complete evidence equality,
   and asserts no additional source/embedding call.
5. Reports miss/hit timings without evidence, identities or secrets.
6. Injects a Redis connection error and verifies another genuine authorized
   Azure retrieval. This is an injected Redis outage, not a stopped Redis server.
7. Verifies empty principals fail before another source call.
8. Cleans up only that run's fixture scope.

The observed snapshot is **not** an authoritative publication registry. These
fixture revisions must never be copied into production integration. The test
requires a stable fixture index during its run; changed or mixed blob versions
fail assertions rather than silently relaxing evidence checks.

## 12. Performance and observability

The real-Redis integration with a **simulated 20 ms source** measured:

| Path | One observed run |
| --- | --- |
| Miss, including simulated source and real Redis | 36.670 ms |
| Hit, real Redis and evidence validation | 2.264 ms |

These are local single observations, not live Azure timings or p50/p95
benchmarks. They do not include a production authorization/publication resolver.
The concurrent real-Redis fixture test used six simultaneous requests and
asserted one simulated source call with consistent evidence.

The final combined run also measured genuine Azure Search/OpenAI + Redis:

| Path | One observed run |
| --- | --- |
| Authorized cache miss, including embeddings, hybrid Search and Redis write | 646.887 ms |
| Exact cache hit, Redis and evidence validation | 1.994 ms |

Five evidence items round-tripped identically. The wrapper made one source call
for the miss and none for the hit; injecting a Redis connection failure caused
one further successful genuine Azure source call. A separate initial fixture
snapshot also made one source call. The miss therefore used warmed Azure
clients, not a cold authentication/startup path. An earlier standalone live run
also passed (622.148 ms miss, 3.449 ms hit). Neither run establishes a latency
distribution, production resolver overhead or a voice-request service-level
guarantee.

The wrapper logs hit, miss/bypass, corruption, lease-loss, lock timeout and
Redis failure event names plus total retrieval latency. It does not log query
text, evidence, keys containing identities, tokens or endpoints. Aggregated
production counters, traces and latency histograms remain future observability
work; the existing cache metrics experiments are educational, not telemetry
infrastructure.

## 13. Validation commands and results

Run from the repository root using the existing uv/pytest conventions:

```powershell
# Credential-free units and mocked SDK contracts; external tests visibly skip.
uv run --locked pytest tests\cache -q

# Includes real configured local Redis; Azure remains an explicit skip.
uv run --locked pytest tests\cache --run-cache-redis -q

# Real Azure Search + OpenAI + Redis; incurs API usage; fail on missing fixture.
uv run --locked pytest tests\cache\test_cache_live_azure.py --run-cache-live -q

# Final combined release validation, including Module 8 live Azure.
uv run --locked pytest tests\cache tests\memory tests\memory_integration tests\test_rag_acl.py tests\test_rag_models.py tests\test_module5_conversation.py tests\test_module5_llm.py tests\test_module5_sessions.py --run-cache-redis --run-cache-live -q

# Module 7 and existing conversation/RAG regression coverage.
uv run --locked pytest tests\memory tests\memory_integration tests\test_rag_acl.py tests\test_rag_models.py tests\test_module5_conversation.py tests\test_module5_llm.py tests\test_module5_sessions.py -q

uv lock --check
```

Verification on 2026-11-03:

| Category | Result |
| --- | --- |
| Original Module 8 baseline | 6 passed before changes |
| Updated cache unit and SDK-mocked cases | 70 passed |
| Genuine local Redis, simulated source | 5 passed |
| Module 8 cases in final combined run | **76 passed**: 70 unit/SDK-mocked, 5 real Redis/simulated source, 1 genuine Azure/Redis |
| Module 7, local Mem0/Qdrant, conversation and RAG | **81 passed, 1 skipped** (Module 7 live Azure opt-in) |
| Final combined cache and regression run | **157 passed, 1 skipped in 43.33 seconds** (only Module 7 live Azure opt-in skipped) |
| Explicit Module 8 live Azure command | **1 passed in 24.68 seconds** |
| Lockfile consistency | Passed |
| Pylance cache-source diagnostics | No diagnostics in the three implementation files |
| Pylance cache-source syntax validation | Passed after supplying explicit workspace root |

Earlier live attempts failed at the empty-principal fixture precondition before
Azure requests. After the approved existing Module 6 fixture was configured, the
standalone live test and final combined live-enabled suite passed without
weakening assertions or bypassing authorization. Earlier failures and the
remaining Module 7 live opt-in skip are not counted as passes. The live test
does not silently skip missing configuration when enabled.
The local Mem0/Qdrant test uses real local storage and mocked model calls;
neither it nor the SDK-mocked retrieval contract test is live Azure validation.
The first combined collection exposed a duplicate live-test module basename
with Module 7. The newly added cache test was given a unique basename, without
changing Module 7, and the complete combined command then passed.

Coverage includes evidence round trips and mutation isolation; normalized exact
hits and misses; case/top-k separation; tenant/customer/policy/source/principal
isolation; authorization/publication changes; missing/invalid resolver state;
revocation during a hit, retrieval, waiting or lock release; old/unapproved
source versions; corrupt JSON/model data; Redis read/decode/write/release
failures; source errors and empty results; real TTL expiry; concurrent misses;
bounded waiting; expired owners and successor fencing; delayed duplicate cleanup;
and the unchanged Azure hybrid ACL prefilter contract through mocked SDKs.

## 14. Remaining work and release gate

Before any production cache wiring:

- Implement and verify the real identity, authorization-revision and publication
  services described above; do not substitute the learning fixtures.
- Integrate Module 20's atomic publication, permission/deletion events,
  reconciliation, non-reused revisions, cleanup indexing and in-flight fencing.
- Decide on a published-only source filtering/ranking contract without weakening
  the existing mandatory ACL.
- Validate production Redis TLS/ACLs, timeout budgets, source overload protection,
  payload trust and retention.
- Extend the completed live fixture validation to a representative authorized
  corpus under load, with latency distributions and production resolver costs.

The earlier live prerequisite blocker is resolved. Passing this controlled
integration does not supply production authorization/publication services or
justify hardcoded production revisions, expensive semantic validation on every
request, or a production-readiness claim.

The `.env` and local Qdrant/history paths were checked as ignored; no
high-confidence credential patterns were found in the intended Python files.
The release stages only Module 8 source, tests, preserved learning experiments,
dependency updates and this documentation. This is a targeted hygiene check,
not a comprehensive security certification.
