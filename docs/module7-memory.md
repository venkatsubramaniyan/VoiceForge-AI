# Module 7: persistent customer memory

## Architecture and trust boundaries

This is an opt-in subsystem. It does not replace the existing single-request
voice pipeline or change the semantic-memory reference experiments.

```text
confirmed STT text + backend credential
  -> MemoryConversationAdapter / Authenticator
  -> tenant/customer-bound ConversationSession
  -> structured preferences + scoped semantic and episodic Mem0 retrieval
  -> bounded incremental summary + recent conversation turns
  -> existing authorized AzureSearchRetrievalService (policy questions)
  -> Azure structured response + existing RagQualityEvaluator
  -> SpeechOutput (Azure TTS or application adapter)
completed call
  -> one structured extraction
  -> explicit preferences, useful semantic facts, at most one consolidated episode
  -> Mem0 infer=False -> existing persistent local Qdrant collection
```

### Source separation

| Source | Treatment |
| --- | --- |
| Customer semantic memory | Untrusted, customer-reported facts; never policy authority |
| Customer preferences | Structured state resolved per key by occurrence timestamp |
| Episodic memory | Historical customer reports with time, type, status-at-that-time and optional case reference |
| Conversation summaries | Ephemeral, untrusted, session-scoped context |
| Approved procedures | Trusted operator JSON in the project-root `.env` only |
| Insurance policy knowledge | Existing RAG retrieval using principals supplied by the authenticator |
| Current claim records | No source is implemented; claim-status requests explicitly abstain |

Preference resolution scans structured preference records independently of vector
search. Each preference key is resolved separately. Tamil -> Hindi -> Tamil
therefore resolves to Tamil even if a newer unrelated claim memory exists or an
old preference has a higher similarity score. Equal-time contradictions are
omitted and marked as conflicts. Expired latest preferences do not revive older
values. Deleting a preference erases that key's history to avoid revival.

Semantic and episodic search use separate kind filters, a configurable relevance
threshold, tenant/customer filters, independent returned-row validation, expiry
checks and a shared compact-context budget. Context does not include full
customer history. Legacy experiment records are deliberately not imported:
they lack the required tenant scope, provenance and structured metadata.

## Identity and application integration

**Production authentication is not implemented.** Supply an `Authenticator`
that validates your application's credential and returns a `CustomerIdentity`
containing trusted tenant ID, customer subject, authorized RAG principals and
persistent-memory consent. Do not construct it from STT text, extracted slots,
unverified request parameters, or a customer-provided identity claim.

The adapter authenticates on every operation and checks session ownership.
Application code should keep it behind its authentication boundary. Its
`intent` parameter is a backend routing decision, not a customer authorization
field. The default is the safer `policy_question` route.

```python
from voiceforge.memory.config import MemorySettings
from voiceforge.memory.runtime import MemoryRuntime, project_root

# authenticator must be your real backend implementation.
# credential comes from your authenticated application transport, not speech.
with MemoryRuntime(MemorySettings.from_env(project_root())) as runtime:
    adapter = runtime.adapter(authenticator)
    session_id = adapter.open(credential)
    try:
        result = adapter.respond(
            credential, session_id, confirmed_stt_text,
            intent="policy_question", speak=True,
        )
        stored_ids = adapter.finish(credential, session_id)
    finally:
        adapter.close(credential, session_id)
```

`SpeechOutput.speak(text)` is injectable, so an application can use an existing
TTS sink instead of the included Azure speech adapter. `respond(..., speak=False)`
allows independent text validation. The existing `ConversationManager`,
`IntentSlotManager`, RAG retrieval, citation models and quality evaluator are
reused. The old voice entry point is unchanged.

Summaries preserve key reported facts, unresolved issues, decisions and
commitments. Only an over-budget prefix is summarized, using the previous
summary incrementally. Recent turns are retained when the budget allows.
Repeated compaction without new over-budget history makes no new model call.
Oversized turns and overlong model summaries are rejected, not silently cut.

## Configuration

All deployment-specific values remain in the project-root `.env`. Existing
values are not overwritten. The loader reads that file explicitly rather than
relying on whichever directory the process was started in.

Existing settings reused:

- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_CHAT_DEPLOYMENT`,
  `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`
- `MEM0_AZURE_OPENAI_API_VERSION`, `MEM0_EMBEDDING_DIMENSIONS`
- `MEM0_QDRANT_PATH`, `MEM0_QDRANT_COLLECTION`
- `AZURE_SEARCH_ENDPOINT`, `AZURE_SEARCH_INDEX_NAME`
- `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`

The runtime uses Microsoft Entra `DefaultAzureCredential` for its Azure clients,
following the RAG experiments. The Mem0 Azure providers also use their existing
credential behavior (including any explicitly configured provider environment
credentials). No new keys or cloud resources are created.

New settings:

| Setting | Initial value / purpose |
| --- | --- |
| `MEMORY_RETENTION_DAYS` | `90`; logical expiry and explicit cleanup |
| `MEMORY_SCAN_LIMIT` | `1000`; fail explicitly rather than silently truncate preference history |
| `MEMORY_SEARCH_LIMIT` | `12` per semantic/episodic query |
| `MEMORY_MIN_SCORE` | `0.4`; relevance threshold, not recency |
| `MEMORY_CONTEXT_TOKENS` | `768`; compact persistent memory budget |
| `MEMORY_TOTAL_CONTEXT_TOKENS` | `8192`; estimated input budget, output is separate |
| `MEMORY_SUMMARY_TOKENS` | `384` |
| `MEMORY_RECENT_TURNS` | `6`; maximum retained when compacting |
| `MEMORY_MAX_TURN_TOKENS` | `768`; individual input/response limit |
| `MEMORY_OUTPUT_TOKENS` | `2048`; Azure structured completion limit, including reasoning tokens |
| `MEMORY_TIMEOUT_SECONDS` | `60`; new runtime OpenAI clients |
| `MEMORY_TOKEN_ENCODING` | `cl100k_base`; configurable estimation encoding |
| `MEMORY_APPROVED_PROCEDURES_JSON` | `[]`; operator-approved instructions, no invented insurance rules |
| `MEMORY_TTS_VOICE` | Existing voice selection moved into new adapter configuration |
| `MEMORY_TEST_TENANT_ID` | Empty; explicitly selected local fixture only |
| `MEMORY_TEST_CUSTOMER_ID` | Empty; explicitly selected local fixture only |
| `MEMORY_TEST_PRINCIPALS_JSON` | `[]`; approved fixture RAG principals |
| `MEMORY_TEST_CONSENT` | `false`; set `true` only for consenting test subjects |

The English spaCy model, `mem0ai[nlp]` and fastembed were already added during
the prerequisite experiment fix. This implementation adds no dependencies.

## Local commands

```powershell
uv sync --locked
uv run python -m voiceforge.memory check
uv run pytest tests\memory -q
uv run pytest tests\memory_integration -q
```

The local integration test uses real Mem0 and a temporary real Qdrant store
with fake Azure embeddings/LLM. It verifies persistence after close/reopen,
metadata filtering, scope isolation, search and deletion. It may download
public NLP/BM25 assets on a fresh machine; no customer data or credentials are
required. The Azure test is skipped by default.

### Implementation verification

The focused validation run completed with **81 passed, 1 skipped**: 60 new
credential-free unit tests, one real local Mem0/Qdrant integration test and
20 existing conversation/RAG regression tests. The live Azure integration test
was intentionally skipped. The root configuration check, lockfile consistency,
new Python syntax checks and tracked-diff whitespace checks passed.

### Guided live validation (explicit operator fixture)

Set the four `MEMORY_TEST_*` settings to a consenting **test** tenant/customer
and authorized RAG principals. These settings are fixtures, not a login system.
Stop other experiments using the same local Qdrant directory first.

```powershell
uv run python -m voiceforge.memory --operator-test-fixture preference --key preferred_language --value Tamil --event-id call-one-language
uv run python -m voiceforge.memory --operator-test-fixture preference --key preferred_language --value Hindi --event-id call-two-language
uv run python -m voiceforge.memory --operator-test-fixture preference --key preferred_language --value Tamil --event-id call-three-language
uv run python -m voiceforge.memory --operator-test-fixture episode --text "Customer reported a delayed claim and requested an update." --topic claim --type claim_enquiry --status pending --event-id call-three-claim
uv run python -m voiceforge.memory --operator-test-fixture retrieve --query "Follow up on the delayed claim"
uv run python -m voiceforge.memory --operator-test-fixture chat --intent general
uv run python -m voiceforge.memory --operator-test-fixture chat --intent policy_question
uv run python -m voiceforge.memory --operator-test-fixture chat --intent claim_status --speak
```

In chat, `/finish` performs one consolidated extraction and persists useful
memories; `/cancel` discards session context without extraction. If a persistence
step fails, the reusable adapter's `finish` can be retried while the session
remains open. Do not retry by creating a new session and assuming exactly-once
delivery. The CLI surfaces errors and closes resources; use the adapter/API to
exercise retries in a controlled harness.

For deletion, use a returned memory ID:

```powershell
uv run python -m voiceforge.memory --operator-test-fixture delete --memory-id <returned-id> --confirm-delete
uv run python -m voiceforge.memory --operator-test-fixture purge-expired --confirm-delete
uv run python -m voiceforge.memory --operator-test-fixture erase-customer --confirm-delete
```

`erase-customer` deletes only the selected fixture's structured Module 7
records, not legacy experiment records or other tenants. There is no global
collection deletion or reset.

Opt-in live Azure/Qdrant smoke test (writes and cleans up one synthetic episode):

```powershell
uv run pytest tests\memory_integration --run-memory-live -q
```

## Controls, failure behavior and operational limits

- Tenant and customer are hashed together into the Mem0 user scope. Backend
  queries also constrain tenant and schema, and every returned record is checked.
- Customer memories never become procedural instructions or verified claim data.
  Prompts separate trusted rules from JSON data. No model tools can change
  identity or read another customer. Unknown/omitted citations fail validation.
  Supported policy answers also pass the existing independent RAG quality check.
- Common emails and long numbers are redacted before persistence; obvious
  secrets/instruction payloads are rejected. This is **not comprehensive PII,
  PHI, multilingual-injection or regulatory compliance detection**. The extractor
  is instructed to minimize sensitive details. Stronger organization-specific
  DLP, consent policy and human review remain production prerequisites.
- Session text may be processed by the configured Azure OpenAI deployment.
  Summaries/raw turns are not persisted by this subsystem.
- Structured records persist in the existing local Qdrant directory. Mem0's
  duplicate history database is deliberately ephemeral (`:memory:`). Existing
  experiment history is untouched. `.gitignore` excludes the existing Qdrant
  directory and historical experiment DB.
- Logical expiry is enforced on reads. Physical cleanup requires
  `purge_expired` per authenticated customer or an application-scheduled job.
  No scheduler, tenant enumeration or background service is installed.
- Deletion verifies absence from the active vector store. It is not
  cryptographic erasure of filesystem pages, backups or pre-existing experiment
  audit databases. Ephemeral SDK history is released when the runtime closes.
- Backend outages raise `MemoryUnavailable`. A response may continue with an
  explicit unavailable indicator and a content-free warning; writes fail
  explicitly. Scope violations, malformed data, capacity limits, knowledge,
  model and TTS errors do not silently degrade into success.
- Model failure rolls back the tentative session turn. Extraction occurs at
  call completion, at most one episode per call. Stable event IDs make
  same-process persistence retries idempotent. Multi-record writes are not
  atomic and there is no durable cross-process outbox.
- One runtime/process owns the configured local Qdrant path. Do not run
  experiments and the runtime against it simultaneously. This is not a
  distributed/multi-worker deployment; remote Qdrant, encryption, RBAC and
  concurrency hardening require a later deployment design.
- Token counts use the configured tokenizer and include instruction/schema
  reservations. They are estimates, not the model's exact server-side
  accounting. `AzureMemoryModel.measurements` captures actual reported usage
  and latency for response, summary and extraction calls (unknown usage is
  `None`). It excludes embeddings and the reused RAG evaluator's usage.
  `TurnResult` reports estimated data-context tokens and response-processing
  latency before TTS playback. Measurements contain no customer text and are
  bounded to the last 100 model calls.
- LLM summarization, extraction and grounding remain probabilistic. Unit tests
  prove boundaries and deterministic logic, not perfect model faithfulness or
  immunity to all prompt injection.
- The configured TTS voice must support the requested spoken language; automatic
  voice/locale routing is not implemented. Existing-collection compatibility and
  real Azure/STT/TTS behavior still require the guided live validation.

## Suggested manual scenarios

1. Perform three calls changing language Tamil -> Hindi -> Tamil; create a
   later claim episode and confirm only Tamil is the active preference.
2. Restart the runtime and retrieve the delayed-claim episode. Confirm its
   status is explicitly historical, not a current verified claim status.
3. Use a second test tenant/customer and confirm no earlier memories appear.
4. Enter a long multi-turn call; verify incremental summaries and recent
   turns via the adapter payload and model-call measurements.
5. Ask a policy question with and without authorized evidence; verify citations,
   independent evidence checks and abstention.
6. Ask for current claim approval/payment status; verify explicit refusal to
   claim live access, even if an old memory says a claim was approved.
7. Interrupt backend/model availability, then retry. Verify explicit failure,
   no duplicate finalized records and no cross-session context reuse.
8. Delete the latest language preference and confirm old languages do not
   reappear. Exercise expiry with injected aware timestamps in a test harness.
9. Try instruction injection and spoken customer-ID spoofing. Confirm the
   trusted identity and approved procedures are unchanged.
10. Only after text checks pass, enable `--speak` and feed real confirmed STT
    text through the authenticated adapter.
