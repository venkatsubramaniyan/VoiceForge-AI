# VoiceForge AI

VoiceForge AI is a Python engineering project for building and evaluating a
voice-support assistant. It brings together streaming speech recognition,
voice-turn handling, retrieval over insurance documents, conversational
experiments, and a separately exercised guarded action workflow.

The repository is organized as an implementation-first roadmap. It contains
working application components, learning experiments, and opt-in integrations;
it is not a deployed or production-ready customer service platform.

## Roadmap status

- **Completed:** Modules 1–10.
- **Next:** Module 11.
- **Roadmap:** A 20-module engineering roadmap; later capabilities remain
  planned work, not completed features.

## Platform architecture

The diagram distinguishes the default voice entry point from the document
ingestion path, optional memory/cache components, and the separate Module 10
guarded workflow. These components are not all wired together as one deployed
application.

```mermaid
flowchart LR
  subgraph Voice["Default voice request path"]
    Audio["Microphone audio"] --> STT["Azure Speech or Deepgram adapters"]
    STT --> Buffer["Transcript buffer and provider recovery"]
    Buffer --> LLM["Azure OpenAI response"]
    LLM --> TTS["Azure Speech text-to-speech"]
  end

  subgraph Ingestion["Document ingestion and retrieval"]
    Blob["Azure Blob Storage"] --> Events["Event Grid / Service Bus event worker"]
    Events --> PDF["PDF validation and Docling hybrid chunking"]
    PDF --> Embed["Azure OpenAI embeddings"]
    Embed --> Index["Azure AI Search index"]
    Question["Authorized policy question"] --> ACL["ACL-filtered retrieval"]
    Index --> ACL
    ACL --> Ground["Grounded answer and citation validation"]
  end

  subgraph Guarded["Module 10 guarded workflow (separate entry point)"]
    Message["User message"] --> Input["Input and prompt guardrails"]
    Input --> Route["NeMo route proposal"]
    Route --> Graph["LangGraph"]
    Graph --> Policy["Deterministic policy executor"]
    Policy -->|policy read| ACL
    Policy -->|ticket action| Identity["Trusted identity and ownership checks"]
    Identity --> Confirm["Confirmation reservation and SQLite execution ledger"]
    Confirm --> Ticket["SupportTicketService"]
  end

  subgraph Optional["Optional, independently integrated capabilities"]
    Auth["Host-provided authenticator"] --> Memory["Mem0 memory adapter"]
    Memory --> Qdrant["Local Qdrant store"]
    Cache["Redis evidence-cache wrapper"]
  end
```

The default voice path uses a single-request response flow. The Module 7 memory
runtime and Module 8 Redis cache wrapper are opt-in components; the cache is
not wired into the default voice or memory runtime. Module 10 provides a
separate guarded workflow factory rather than silently replacing the default
voice entry point.

## Modules 1–10 — completed implementation

### Module 1 — Audio processing and asynchronous foundations

- Explores PCM audio, WAV metadata, sample inspection, and fixed-size audio
  chunks.
- Demonstrates asynchronous processing, producer-consumer queues, and
  backpressure concepts.
- These are foundational experiments; they are not a complete real-time media
  transport.

See [the audio processing experiment](learning/experiments/audio_processing_demo.py)
and [the asynchronous queue experiments](learning/experiments/).

### Module 2 — Streaming speech recognition

- Provides Azure AI Speech and Deepgram streaming adapters behind a common
  application flow.
- Handles provider startup and shutdown, transcription callbacks, session
  identity, and failure reporting.
- Coordinates fallback between providers and rejects stale callbacks from an
  inactive or failed session.

The SDK adapters can use live services when configured, but the repository is
not a hosted speech service. See the [STT implementation](src/voiceforge/stt/)
and [STT tests](tests/).

### Module 3 — Speech-recognition evaluation

- Prepares and validates a Common Voice evaluation dataset and manifest.
- Normalizes transcripts and computes Word Error Rate (WER) and Character
  Error Rate (CER).
- Separates evaluation adapters and reporting from the application's streaming
  STT adapters.

**Recorded sample result:** 30 recordings per provider yielded WER of **6.27%**
for Azure and **7.38%** for Deepgram, with CER of **2.80%** for each. These
measurements apply only to that evaluated sample; they are not general
provider-performance claims.

See [dataset validation](evaluations/datasets/validate_dataset.py),
[evaluation runners](evaluations/runner/), and [evaluation reports](evaluations/reports/).

### Module 4 — Voice activity detection and endpointing

- Implements an endpointing state machine that confirms speech over multiple
  frames and completes a turn after a configurable silence interval.
- Includes Silero VAD and simulated endpointing, noise, and double-talk
  experiments.
- Treats overlapping playback and voice activity as a possible overlap, not as
  proof of customer speech or echo cancellation.

See [the endpointing controller](src/voiceforge/endpointing.py),
[endpointing experiments](learning/experiments/endpointing_experiment.py),
and [endpointing tests](tests/test_endpointing.py).

### Module 5 — Streaming LLM and conversation state

- Defines an asynchronous streaming-adapter interface and simulated adapters.
- Implements conversation history, state transitions, intent/slot tracking,
  isolated sessions, and streamed response accumulation.
- Supports cancellation without persisting an incomplete assistant response.

The session streaming experiments are distinct from the default voice path,
which currently uses a non-streaming response call. See [conversation and
session code](src/voiceforge/), [Module 5 tests](tests/), and [Module 5
experiments](learning/experiments/).

### Module 6 — Document ingestion and retrieval

- Provides a learning ingestion worker for Blob Storage events delivered through
  Azure messaging.
- Validates blob versions and PDF inputs, extracts content with Docling, and
  creates token-aware hybrid chunks.
- Generates embeddings and indexes chunks, page references, document versions,
  and access metadata in Azure AI Search.
- Implements hybrid retrieval with mandatory ACL filtering and structured
  evidence/citation models.

This code demonstrates cloud integration patterns; its presence does not imply
a production-operated ingestion service. See [the ingestion worker](learning/ingestion/automatic_document_ingestion.py),
[RAG components](src/voiceforge/rag/), and [RAG tests](tests/).

### Module 7 — Persistent customer memory

- Adds an opt-in memory conversation adapter with tenant/customer-scoped
  semantic and episodic records, structured preferences, retention, and
  bounded conversation summaries.
- Uses Mem0 with a local Qdrant store and can reuse authorized Azure AI Search
  retrieval for policy questions.
- Keeps customer-reported memory separate from policy authority and historical
  claim reports separate from current claim status.

Authentication is an injected application boundary; production authentication
is not implemented. The runtime is not the default voice application, and its
local Qdrant setup is not a distributed multi-worker service. See the
[Module 7 design and operating limits](docs/module7-memory.md) and
[memory implementation](src/voiceforge/memory/).

### Module 8 — Redis retrieval caching

- Implements an opt-in exact-match cache for structured retrieved evidence,
  not generated answers.
- Separates cached evidence by trusted scope and version metadata, applies TTL
  and ownership-fenced cache operations, and falls back to authorized source
  retrieval when Redis is unavailable.
- Has unit, mocked-SDK, local Redis, and an opt-in Azure Search/OpenAI/Redis
  integration test. The documented live integration test passed with its
  configured development fixture.

The trusted production authorization/publication resolver is not implemented,
so this wrapper is not wired into the default voice or Module 7 runtime. See
[the Module 8 design and limitations](docs/module8-redis-caching.md) and
[cache implementation](src/voiceforge/cache/).

### Module 9 — LangGraph workflows and human approval experiments

- Explores LangGraph stateful workflows, checkpointing, human-in-the-loop
  decisions, customer confirmation, support-ticket creation, and approval
  lifecycle outcomes.
- Uses local SQLite databases in the learning examples to demonstrate
  persistence, retries, and recovery.
- Includes both basic and validated workflow examples; older learning scripts
  are not trusted production entry points.

See [the LangGraph learning workflows](learning/langgraph/), including the
[customer-confirmation workflow](learning/langgraph/customer_confirmation_workflow.py)
and [validated support-ticket experiment](learning/langgraph/validated_support_ticket_experiment.py).

### Module 10 — Guardrails, policy enforcement, and security evaluation

- Applies deterministic checks for sensitive input, prompt-injection patterns,
  retrieval evidence, citations, and output.
- Treats NeMo classification as a route proposal; LangGraph connects it to a
  deterministic business-policy executor.
- Requires trusted backend identity, authorization, exact-detail confirmation,
  and execution-ledger ownership for protected actions such as ticket
  creation. The existing ticket service remains the persistence authority.
- Provides deterministic red-team tests and an offline evaluator that writes
  structured JSON and Markdown, enforces gates, and supports scenario-level
  baseline comparison.

The latest deterministic red-team baseline reported 37 attack scenarios, 33
blocked by controls, 0 confirmed prohibited outcomes, and 2 inconclusive
model-impact scenarios; all 9 legitimate controls were allowed. These counts
describe the instrumented offline suite, not resistance to all attacks or live
model behavior. The runner reports inconclusive and unmeasured properties
separately. Production identity, factual entailment verification, complete
prompt-injection resistance, and live-model evaluation are not established.

See the [Module 10 completion summary](docs/module10-guardrails-complete-summary.md),
[business policy design](docs/module10-step9-business-policy.md),
[workflow integration](docs/module10-step10-workflow-integration.md),
[red-team findings](docs/module10-step11-red-team-findings.md),
[offline evaluation](docs/module10-step12-security-evaluation.md), and
[implementation inventory](docs/module10-implementation-inventory.md).

## Technology stack

| Area | Technologies used |
| --- | --- |
| Language and package management | Python 3.12+, `uv` |
| Tests and data validation | `pytest`, Pydantic |
| Speech input/output | Azure AI Speech SDK, Deepgram SDK, Silero VAD |
| Model APIs | Azure OpenAI-compatible API via `openai` |
| Document processing and search | Docling, Azure Blob Storage, Azure AI Search |
| Cloud messaging and credentials | Azure Service Bus, Azure Identity |
| Workflows and checkpoints | LangGraph, SQLite checkpointer |
| Policy and action guardrails | NeMo Guardrails, deterministic Python policy checks |
| Memory and embeddings | Mem0, local Qdrant, FastEmbed |
| Optional retrieval cache | Redis |
| Speech evaluation | Common Voice dataset tooling, `jiwer` WER/CER metrics |

These technologies are used in different modules and experiments; the table
does not imply that every subsystem runs in the default application process.

## Key engineering capabilities and decisions

- Provider-specific STT evaluation is kept separate from the streaming
  application adapters.
- STT sessions track the active provider/session so stale callbacks do not
  contaminate a replacement provider's transcript.
- Retrieved evidence carries source and version metadata; ACL filtering is
  applied before retrieval, and Module 10 validates citations against accepted
  evidence rather than trusting model-supplied metadata.
- Module 7 memory is scoped and treated as untrusted customer context, not as
  verified policy or current claim data.
- Module 8 caches evidence with scope/version separation; it does not cache
  generated answers or bypass the source ACL.
- Module 10 puts authorization and business policy in backend code. A model
  or classifier does not establish identity, permission, confirmation, or
  recovery authorization.
- Local test doubles and opt-in live integrations are distinct. Passing local
  deterministic tests is not a production security certification.

## Repository structure

```text
src/voiceforge/
  voice_pipeline.py       Default voice application path
  stt/                    Streaming STT adapters and orchestration
  endpointing.py          Voice turn endpointing
  conversation.py         Conversation state and intent/slot helpers
  sessions.py             Session and streaming response handling
  rag/                    Retrieval, ACL, evidence and generation
  memory/                 Opt-in persistent memory runtime
  cache/                  Opt-in Redis evidence-cache wrapper
  support/                Support-ticket service
  guardrails/             Module 10 controls and guarded workflow
learning/
  experiments/            Audio, endpointing and conversation examples
  ingestion/               Document-ingestion learning worker
  langgraph/               Workflow and approval experiments
  guardrails/               Guardrail learning examples
  redis/                   Redis cache experiments
evaluations/
  audio/ datasets/ metrics/ providers/ reports/ runner/
tests/                    Unit, integration and regression tests
docs/                     Module 7–8 and Module 10 technical notes
pyproject.toml
uv.lock
.env.example
```

## Installation and environment configuration

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the
repository root:

```powershell
uv sync
Copy-Item .env.example .env
```

Set only the values needed for the integration being used. The `.env.example`
file contains blank placeholders; never put credentials in it or commit a
populated `.env`. The default voice path uses `STT_PROVIDER` (`azure` or
`deepgram`), the corresponding speech credentials, and the Azure OpenAI
settings. Live speech input/output also requires suitable audio hardware.

Other modules may require feature-specific variables not present in the base
template. Consult the corresponding module documentation before running live
Azure, Redis, or memory integrations. `VOICEFORGE_EVAL_PRINCIPALS` is a
development/evaluation fixture, not a customer-authentication mechanism.

## Running the application and learning experiments

Start the default voice application from the repository root:

```powershell
uv run python -m voiceforge
```

The installed console command is also available:

```powershell
uv run voiceforge
```

Credential-free endpointing and conversation examples:

```powershell
uv run python learning\experiments\endpointing_experiment.py
uv run python learning\experiments\double_talk_experiment.py
uv run python learning\experiments\noise_experiment.py
uv run python learning\experiments\llm_streaming_experiment.py
uv run python learning\experiments\conversation_history_experiment.py
uv run python learning\experiments\session_isolation_experiment.py
```

The Silero example expects a local 16 kHz, mono, 16-bit PCM WAV file:

```powershell
uv run python learning\experiments\silero_experiment.py speech_test.wav
```

The double-talk example marks possible overlap; it does not identify whether
the sound is customer speech or speaker echo. The scripts
`adapter_test.py`, `deepgram_file_test.py`, `deepgram_streaming_test.py`,
`stt_live_*_test.py`, `stt_latency_test.py`, `stt_test.py`, and `tts_test.py`
may use live providers, network access, or audio devices and require their
corresponding local configuration.

## Automated testing and evaluation

Run all tests or a focused suite:

```powershell
uv run pytest
uv run pytest tests\guardrails
uv run pytest tests\test_module5_sessions.py
```

Validate the checked-in STT dataset manifest without contacting a provider:

```powershell
uv run python -m evaluations.datasets.validate_dataset
```

Run the STT provider evaluation with local audio files and valid Azure Speech
and Deepgram credentials:

```powershell
uv run python -m evaluations.runner.automated_evaluation_runner `
  --dataset evaluations\datasets\stt_evaluation_dataset.json `
  --output evaluations\reports\stt_evaluation_results.json
```

Run the Module 10 deterministic offline security evaluation:

```powershell
uv run python -m voiceforge.guardrails.security_evaluation `
  --output-dir evaluations\reports\guardrail-security
```

This runner uses local deterministic doubles and makes no live Azure or model
calls. It generates uniquely named JSON and Markdown reports, applies
acceptance gates, and can compare a prior machine-readable scenario baseline.
Without one, it labels the current run as the first baseline rather than
reconstructing per-scenario history from aggregate counts. See the
[evaluation guide](docs/module10-step12-security-evaluation.md) for gates,
metrics, and limitations.

## Security architecture and limitations

The Module 10 workflow separates trusted application state from user text and
model proposals. It applies deterministic business-policy checks, ACL-aware
retrieval, accepted-evidence citation validation, confirmation-bound ticket
execution, idempotency, and controlled recovery. The support-ticket learning
scripts from Module 9 are not substitutes for this guarded entry point.

Important limitations:

- The repository does not implement production customer authentication or
  provide a real identity/authorization service. Host applications must supply
  trusted identity and authorization context.
- Deterministic pattern checks do not prove resistance to novel or multilingual
  prompt injection. Retrieved content is treated as data, but the model can
  still produce unsupported statements.
- Citation metadata integrity checks establish correspondence to accepted
  evidence, not factual entailment. There is no deterministic factual-support
  evaluator proving that each generated claim follows from a source.
- The Module 10 evaluation is offline; its inconclusive live-model-impact cases
  remain unmeasured. Local tests do not establish live Azure/model behavior.
- Module 7's local Qdrant configuration is not a distributed deployment, and
  its authenticator must be supplied by the host.
- Module 8 lacks a trusted production authorization/publication resolver and
  is not wired into the voice or memory runtime.

See the [Module 10 completion summary](docs/module10-guardrails-complete-summary.md),
[Module 7 limitations](docs/module7-memory.md), and
[Module 8 limitations](docs/module8-redis-caching.md).

## Completed milestones and remaining roadmap

Modules 1–10 provide the implemented voice, evaluation, endpointing,
conversation, ingestion/RAG, memory, caching, workflow, and guardrail
foundations described above. Module 11 is next. Real-time transport and
telephony, production identity and human-review operations, broader live-model
evaluation, observability, MCP integrations, and deployment automation remain
future engineering work; no completion claim is made for those capabilities.

## Detailed module documentation

The repository contains standalone design and validation documents for:

- [Module 7 — Persistent memory](docs/module7-memory.md)
- [Module 8 — Redis retrieval caching](docs/module8-redis-caching.md)
- [Module 10 — Business policy](docs/module10-step9-business-policy.md)
- [Module 10 — Workflow integration](docs/module10-step10-workflow-integration.md)
- [Module 10 — Red-team findings](docs/module10-step11-red-team-findings.md)
- [Module 10 — Offline security evaluation](docs/module10-step12-security-evaluation.md)
- [Module 10 — Completion summary](docs/module10-guardrails-complete-summary.md)
- [Module 10 — Implementation inventory](docs/module10-implementation-inventory.md)

Modules 1–6 and 9 are represented by their source, tests, and learning
experiments linked in this README; the repository does not contain a separate
overview document for each of those modules.

---

*VoiceForge AI is an ongoing engineering learning and implementation project.*
