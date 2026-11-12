# VoiceForge AI

VoiceForge AI is a Python engineering project for building and evaluating a
voice-support assistant. It brings together streaming speech recognition,
voice-turn handling, retrieval over insurance documents, conversational
experiments, incremental text-to-speech playback, and a separately exercised
guarded action workflow.

The repository is organized as an implementation-first roadmap. It contains
working application components, learning experiments, and opt-in integrations;
it is not a deployed or production-ready customer service platform.

## Roadmap status

- **Completed:** Modules 1–10.
- **Module 11:** Azure-primary implementation and minimum evaluation completed
  with documented limitations: Azure live benchmarking and submitted listening
  ratings exist; transcription-derived intelligibility is **NOT VERIFIED**.
  Second-provider live/cost comparison is **DEFERRED**. This scoped milestone
  does not mean full original-roadmap acceptance.
- **Module 12:** Local browser prototype acceptance **COMPLETE**. Manual local
  browser validation on November 11, 2026 verified Azure Speech transcription,
  Azure OpenAI responses, Azure TTS playback, interruption and reconnect.
  Production identity, shared session storage and production readiness remain
  out of scope; see the Module 12 guide.
- **Module 13:** Full-duplex local prototype acceptance **COMPLETE**.
  User-reported live browser validation passed normal conversation, natural
  and repeated barge-in, manual reconnect, automatic WebSocket recovery and
  microphone restoration. General noise/AEC performance and measured
  end-to-end barge-in latency remain **NOT VERIFIED**; see the Module 13 guide.
- **Next:** Module 14.
- **Roadmap:** A 20-module engineering roadmap; later capabilities remain
  planned work, not completed features.

## Platform architecture

The diagram distinguishes the default voice entry point from the document
ingestion path, optional memory/cache components, and the separate Module 10
guarded workflow. Legacy complete-response Azure speech remains the default.
Module 11 desktop incremental streaming is opt-in; Module 12 is a separate,
local-only browser path that reuses its streaming TTS components. Module 13
adds a backend RMS gate to that browser path. These components are not one
deployed application.

```mermaid
flowchart LR
  subgraph Voice["Default voice request path"]
    Audio["Microphone audio"] --> STT["Azure Speech or Deepgram adapters"]
    STT --> Buffer["Transcript buffer and provider recovery"]
    Buffer --> LLM["Azure OpenAI response"]
    LLM --> TTS["Default: complete answer then legacy Azure Speech"]
    TTS --> Speaker["Speaker"]
  end

  subgraph BrowserVoice["Module 12 opt-in local browser voice"]
    Browser["React browser UI"] --> Capture["Explicit microphone permission"]
    Capture --> Worklet["AudioWorklet resample / 20 ms frames"]
    Worklet -->|16 kHz mono PCM| Socket["Versioned FastAPI WebSocket"]
    Socket --> Activity["Module 13 RMS speech-activity gate"]
    Browser -->|typed text fallback| Socket
    Browser --> Session["Loopback dev session / one-use ticket"]
    Session --> Socket
    Socket --> PushSTT["Azure Speech push-stream STT"]
    PushSTT --> Transcript["Partial and final STT captions"]
    Socket --> TextFallback["Typed text"]
    Transcript --> Browser
    Transcript --> BrowserLLM["Azure OpenAI Responses deltas"]
    TextFallback --> BrowserLLM
    BrowserLLM --> BrowserSegment["Module 11 text segmenter"]
    BrowserSegment --> BrowserTTS["TTSProvider / normalization"]
    BrowserTTS --> BrowserAzure["Azure Speech adapter"]
    BrowserTTS --> BrowserOpenAI["OpenAI-compatible adapter"]
    BrowserAzure --> Queue["Bounded PCM producer queue"]
    BrowserOpenAI --> Queue
    Queue --> Socket
    Socket --> BrowserPlayer["Sequential Web Audio playback"]
    BrowserPlayer --> Browser
    Activity -. "confirmed speech during active response" .-> Interrupt["Cancel matching response turn"]
    Interrupt -.-> Socket
    Interrupt -.-> BrowserTTS
    Interrupt -.-> BrowserPlayer
    Manual["Manual interrupt / reconnect"] -.-> Socket
  end

  subgraph Streaming["Module 11 opt-in streaming output"]
    Buffer -.->|incremental flag enabled| Deltas["Azure OpenAI Responses text deltas"]
    Deltas --> Segment["Bounded text segmentation"]
    Segment --> Streamer["Response streamer / normalization / pronunciation"]
    LLM -.->|streaming output, incremental flag disabled| Streamer
    Streamer --> Protocol["TTSProvider.stream"]
    Protocol --> AzureTTS["Azure Speech adapter - default provider"]
    Protocol --> OpenAITTS["OpenAI-compatible adapter - live unverified"]
    AzureTTS --> PCM["Bounded PCM queue"]
    OpenAITTS --> PCM
    PCM --> Player["Response player / bounded PCM buffer"]
    Player --> Speaker
    Cancel["External interruption / latest request wins"] -.-> Deltas
    Cancel -.-> Streamer
    Cancel -.-> Player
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
voice entry point. In streaming mode, one response-level playback session owns
all segments; cancellation propagates through text generation, synthesis and
playback. Module 13 adds a configurable RMS gate to the browser's concurrent
microphone stream; it is an energy heuristic, not a proof of speaker intent or
echo-free barge-in. Unvalidated guarded/RAG drafts are not streamed into this
direct-LLM path.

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

## Module 11 — Azure-primary TTS and minimum evaluation

- Defines `TTSProvider.stream(text)` and immutable, frame-validated PCM
  `AudioChunk` values. Azure and OpenAI-compatible adapters share the contract;
  Azure remains the operational primary, not an automatic failover pair.
- Supports complete-response audio streaming and opt-in real Responses text
  deltas through a bounded segmenter, sequential synthesis, bounded PCM queues
  and one speaker-playback lifecycle.
- Adds configurable normalization for amounts/dates/IDs, pronunciation fixtures,
  safely escaped Azure SSML, optional real word boundaries and segment alignment.
  Voice/locale limits remain explicit; code-switch quality is not universally
  established.
- Preserves external interruption, latest-request-wins, stale-audio suppression,
  backpressure, provider deadlines and owned stream/client/device cleanup.
- Provides a versioned synthetic benchmark and local listening/scoring workflow.
  Generated recordings, transcripts and run artifacts stay local and ignored.

**Validation:** the previous full regression was **733 passed, 7 skipped,
5 paid tests deselected**. After adding Module 12, the latest full offline
regression is **746 passed, 7 skipped, 5 paid tests deselected**. Earlier
evidence includes **731/7/5**, **80 focused passed** after the playback fix,
and **81 focused passed** after transcription verification.

Verified Azure live results (`en-IN-PrabhatNeural`, 24 kHz mono int16, incremental
fixed-script replay, one repetition per sample):

| Sample | TTFA (s) | RTF | Audio duration (s) |
| --- | ---: | ---: | ---: |
| Conversation | 0.760 | 0.392 | 8.863 |
| Currency/amounts | 0.612 | 0.485 | 14.025 |
| Names/acronyms | 0.654 | 0.436 | 9.825 |

TTFA is first delivered provider PCM, not first network byte; RTF is synthesis
wall time divided by audio duration. All three completed with matching WAV
hashes/byte counts, frame-aligned PCM, zero clipped samples and closed devices.
Zero application-counted underruns were recorded, but one device-status callback
per run prevents a blanket glitch-free claim. Device start is **not acoustic
onset**. One run per script is not a repeated latency distribution.

Earlier incremental live playback recorded first LLM text around 5.28 s, device
start around 6.60 s and client LLM completion around 7.82 s. This supports early
speech before client stream consumption completed, not proof that the remote
model was still generating.

**Listening limitations:** one listener rated three samples 5/5 across all six
subjective dimensions. This is descriptive feedback, not population MOS.
WER/CER are 1.0 because every entered transcript was `"10"`, not the heard words;
transcription-derived intelligibility is **NOT VERIFIED**. Genuine transcription
correction can reuse existing WAVs without paid synthesis. Second-provider live
comparison, paired selection and provider cost comparison are **DEFERRED /
NOT VERIFIED**. Neither production readiness nor full original-roadmap acceptance
is claimed.

See the [beginner-friendly detailed summary](docs/module11-detailed-summary.md)
and [closure report, evidence and correction workflow](docs/module11-closure.md).
The narrower Azure-primary milestone is recorded here; the closure report retains
the outstanding transcription acceptance gate.

## Module 12 — Local browser voice prototype

The standalone React/TypeScript browser client connects to a FastAPI WebSocket
service. It captures explicit-permission microphone audio as 16 kHz mono PCM,
uses Azure Speech push-stream recognition when configured, and supports typed
text when speech recognition is unavailable. Azure OpenAI text deltas reuse
the Module 11 segmenter and selected `TTSProvider`; the browser schedules
mono/stereo PCM sequentially, shows phrase-level captions, and supports manual
interruption and bounded reconnect attempts.

Development sessions use one-use signed connection tickets, rotating resume
tokens, origin checks, loopback-only peer checks, per-session limits and
single-process in-memory state. This is a local-development identity fixture,
not Entra ID or production authorization. Module 13 adds configurable RMS
barge-in and interrupted-response context recovery, but persistent multi-worker
sessions and production deployment remain unimplemented.

**Manual live validation (November 11, 2026):** in a local browser, Azure
Speech-to-Text transcription, Azure OpenAI response generation, and Azure TTS
speaker playback were verified. A complete response played without buffer
overflow; manual interruption and disconnect/reconnect followed by a
successful response were also verified. This is manual local acceptance, not
automated live integration coverage or comprehensive physical-device testing.

**Automated offline validation at the Module 12 acceptance baseline:** the Python suite reported **751 passed, 7
skipped, 5 live tests deselected**; the realtime subset reported **18 passed**;
frontend tests reported **7 passed**; the frontend production build passed;
and mocked Playwright reported **2 passed**. The live Azure tests were
deselected, and these deterministic checks make no paid Azure calls. They do
not establish cross-browser compatibility or production readiness. Module 12
local prototype acceptance is complete; see the [Module 12 guide](docs/module12-realtime-browser-voice.md)
for scope and remaining limitations.

See the [Module 12 architecture, setup, protocol and acceptance guide](docs/module12-realtime-browser-voice.md).

## Module 13 — Full-duplex voice and barge-in

The browser can keep capturing while response audio plays. Validated 16 kHz
mono PCM reaches a configurable backend RMS gate; sustained energy during an
active response cancels only that matching turn. Cancellation closes the TTS
stream and playback-credit wait. Normal completion waits for playback
acknowledgements; the final playback drain after synthesis has a 30-second
timeout reported as an interruption (not a general producer-stall watchdog).
The server records generated text separately from fully
acknowledged segment text and supplies that distinction as context to the next
response. This recovery is in-memory and session-local. Realtime chat does not
expose Module 10 ticket or other business actions.

The gate requires 300 ms of above-threshold 20 ms frames by default. Browser
echo cancellation, noise suppression and automatic gain control are requested,
but room acoustics can still cause echo-triggered interruption. The RMS gate
is a prototype heuristic, not Silero VAD and not measured recognition quality.

**Live local acceptance (user-reported, November 12, 2026):** normal voice
conversation, natural barge-in, repeated interruptions, the latest continuous
clapping retest, manual disconnect/reconnect with intentional microphone restart,
automatic WebSocket reconnection, automatic microphone restoration and a voice
conversation after recovery all **PASSED**. Clapping previously caused an
interruption; the latest passing retest does not prove general noise rejection.

Automatic recovery used the development-only **Simulate connection drop**
button while FastAPI remained running. The button follows normal authenticated
resume, does not force success, and is excluded from production builds.
Transient failures use five bounded exponential-backoff retries with jitter;
authorization failures stop retries. Intentional Disconnect stops capture and
does not opt into microphone auto-restart. **Backend restart recovery is not
supported:** sessions are in memory. After restart, create a new connection and
explicitly start the microphone.

**Offline component benchmark:** 100 synthetic runs measured 300 ms of
minimum media-time onset (assuming regular 20 ms frame arrival), 0.474 ms
median / 1.010 ms P95 local frame-processing wall time, and 0.014 ms median /
0.022 ms P95 task-cancel-and-cleanup time. The estimated 301.032 ms backend
component onset-to-cancel model adds the 300 ms frame window and measured
processing/cancellation P95 values; it is below the 400 ms component target.
This sum is not an observed end-to-end P95 distribution. It
excludes capture, WebSocket/network, STT, acoustic echo, LLM/TTS and speaker
latency; it is not an end-to-end conversation measurement. Reproduce with
`uv run python -m evaluations.realtime.benchmark_vad --runs 100`.

Final validation reported **28 realtime backend tests**, **46 frontend tests**
and **2 mocked Playwright tests passed**, with no failures or skips in those
focused suites. TypeScript/Vite build and production control-exclusion checks
passed. The full offline Python suite reported **761 passed, 7 skipped and 5
live tests deselected**. Explicit scope limitations are recorded in the
[Module 13 guide](docs/module13-full-duplex-voice.md). These checks make no
paid live calls.

## Technology stack

| Area | Technologies used |
| --- | --- |
| Language and package management | Python 3.12+, `uv` |
| Tests and data validation | `pytest`, Pydantic |
| Speech input/output | Azure AI Speech SDK, Deepgram SDK, Silero VAD; `sounddevice` PCM playback |
| Model and speech APIs | Azure OpenAI Responses and OpenAI-compatible Speech via `openai` |
| Browser real-time transport | FastAPI, Uvicorn, versioned WebSocket and Azure Speech push audio |
| Browser UI and media | React, TypeScript, Vite, Web Audio API and AudioWorklet |
| Document processing and search | Docling, Azure Blob Storage, Azure AI Search |
| Cloud messaging and credentials | Azure Service Bus, Azure Identity |
| Workflows and checkpoints | LangGraph, SQLite checkpointer |
| Policy and action guardrails | NeMo Guardrails, deterministic Python policy checks |
| Memory and embeddings | Mem0, local Qdrant, FastEmbed |
| Optional retrieval cache | Redis |
| Speech evaluation | Common Voice STT tooling, `jiwer`; synthetic TTS benchmark, local edit-distance WER/CER and MOS-style rubric |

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
  tts/                    Providers, segmentation, normalization, PCM playback
  realtime/               Module 12–13 WebSocket, sessions and RMS barge-in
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
  tts/                    Synthetic TTS benchmark and listening workflow
    runs/                 Local generated/private evidence (ignored)
  realtime/               Offline synthetic VAD/cancellation component benchmark
tests/                    Unit, integration and regression tests
  realtime/               Module 12–13 protocol, authorization, VAD and WebSocket tests
  tts/                    Offline TTS suites and explicitly gated live tests
frontend/                 Standalone React/TypeScript browser voice client
  src/                    Session UI, protocol, playback and unit tests
  e2e/                    Mocked Playwright browser workflow
docs/                     Module 7–8, 10–12 technical notes and evidence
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

Module 11 settings belong in repository-root `.env`:

| Setting | Default | Purpose |
| --- | --- | --- |
| `VOICEFORGE_TTS_OUTPUT_MODE` | `legacy` | `streaming` enables the PCM output pipeline |
| `VOICEFORGE_LLM_TEXT_STREAMING` | `0` | `1` enables direct incremental LLM text only with streaming output |
| `VOICEFORGE_TTS_PROVIDER` | `azure` | Streaming provider: `azure` or `openai` |
| `VOICEFORGE_TTS_NORMALIZATION` | `0` | Explicit opt-in speech preprocessing |
| `VOICEFORGE_RUN_TTS_BENCHMARK_LIVE` | `0` | Paid benchmark consent; also requires CLI `--live` |
| `VOICEFORGE_TTS_BENCHMARK_PLAYBACK` | `0` | Live benchmark speaker consent |
| `VOICEFORGE_TTS_BENCHMARK_LLM` | `0` | Optional extra paid LLM benchmark source |

With streaming output and incremental text disabled, the LLM still finishes
before TTS starts. Azure streaming defaults to raw 24 kHz mono int16. The
OpenAI-compatible TTS adapter needs separate authorized Speech endpoint/model
access; Azure LLM credentials do not provide it. See
[`.env.example`](.env.example) and the [Module 11 configuration guide](docs/module11-detailed-summary.md#13-configuration-and-safe-operation)
for voice, locale/date order, pronunciation, SSML, timeout and queue settings.
New components read root `.env` directly; existing output-mode/LLM environment
readers can still be affected by pre-existing shell variables.

Module 12 settings belong in the repository-root `.env` file:

| Setting | Default | Purpose |
| --- | --- | --- |
| `VOICEFORGE_REALTIME_DEV_AUTH` | `1` | Local-only development session issuance |
| `VOICEFORGE_REALTIME_ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Exact browser origin allowlist |
| `VOICEFORGE_REALTIME_TOKEN_LIFETIME_SECONDS` | `60` | One-use WebSocket ticket lifetime |
| `VOICEFORGE_REALTIME_SESSION_LIFETIME_SECONDS` | `1800` | In-memory session lifetime |
| `VOICEFORGE_REALTIME_HEARTBEAT_SECONDS` | `20` | WebSocket idle timeout interval |
| `VOICEFORGE_REALTIME_MESSAGE_MAX_BYTES` | `8192` | Control/audio transport message limit |
| `VOICEFORGE_REALTIME_AUDIO_QUEUE_CHUNKS` | `32` | Bounded server-side PCM producer queue |
| `VOICEFORGE_REALTIME_MAX_SESSIONS` | `16` | Per-process session limit |
| `VOICEFORGE_REALTIME_MAX_SESSION_AUDIO_BYTES` | `28800000` | Per-session browser audio limit |
| `VOICEFORGE_REALTIME_SIGNING_KEY` | empty | Optional ticket-signing key; not an identity provider |
| `VOICEFORGE_REALTIME_VAD_ENABLED` | `1` | Enable the local RMS speech-activity gate |
| `VOICEFORGE_REALTIME_VAD_RMS_THRESHOLD` | `0.035` | Normalized PCM RMS threshold |
| `VOICEFORGE_REALTIME_BARGE_IN_MIN_SPEECH_MS` | `300` | Consecutive speech duration required before interruption |

Development auth must remain `1` for the local prototype; setting it to `0`
does not enable production authentication. Azure Speech credentials enable
microphone transcription. Azure OpenAI credentials and a configured Module 11
TTS provider are needed for spoken responses. See the [Module 12 configuration
guide](docs/module12-realtime-browser-voice.md#configuration-and-local-startup)
and the [Module 13 guide](docs/module13-full-duplex-voice.md#configuration)
for the complete security boundary and limitations.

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

Start the backend in the first PowerShell terminal:

```powershell
uv run uvicorn voiceforge.realtime.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the frontend:

```powershell
Set-Location frontend
npm ci
npm run dev
```

The browser app proxies its API and WebSocket requests to the loopback backend.
It is not the default desktop voice application.

## Automated testing and evaluation

Run all tests or a focused suite (live tests remain opt-in):

```powershell
uv run pytest
uv run pytest tests\guardrails
uv run pytest tests\test_module5_sessions.py
```

For an explicitly offline regression, excluding paid TTS test markers, or a
focused Module 11 evaluation check:

```powershell
uv run pytest -q -m "not azure_live and not tts_live"
uv run pytest tests\tts\test_listening_evaluation.py tests\tts\test_tts_benchmark.py -q
uv run pytest tests\realtime -q
Set-Location frontend
npm run build
npm test
npx playwright install chromium
npm run e2e
```

The Playwright workflow mocks service responses; it does not validate Azure
credentials, hardware, production authentication, or deployed networking. See
the [Module 12 guide](docs/module12-realtime-browser-voice.md) for status and
the exact scope of each check.

Inspect the TTS benchmark/listening commands without contacting a provider:

```powershell
uv run python -m evaluations.tts.benchmark --help
uv run python -m evaluations.tts.listening --help
```

The benchmark defaults to fake providers/devices when `--live` is omitted.
The [Module 11 closure guide](docs/module11-closure.md) contains opt-in live
benchmark instructions and local scoring/transcription-correction commands.
Do not rerun paid synthesis just to correct a listening entry.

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
- The Module 12 browser app uses in-memory single-process development sessions
  and a fixed local principal. Production identity/session persistence,
  deployment and operational observability are not implemented or verified.
- Module 13's RMS barge-in has offline coverage and passed user-reported local
  browser acceptance, including natural/repeated interruption and automatic
  recovery. Quantified false-trigger rates, general acoustic/AEC performance,
  cross-browser compatibility and end-to-end cancellation latency remain
  unverified. In-memory sessions cannot recover across backend restart.

See the [Module 10 completion summary](docs/module10-guardrails-complete-summary.md),
[Module 7 limitations](docs/module7-memory.md), and
[Module 8 limitations](docs/module8-redis-caching.md).

## Completed milestones and remaining roadmap

Modules 1–10 provide the implemented voice, evaluation, endpointing,
conversation, ingestion/RAG, memory, caching, workflow, and guardrail
foundations described above. Module 11 adds Azure-primary streaming TTS and
minimum live/listening evaluation with the limitations recorded above;
transcription-derived intelligibility and full original-roadmap acceptance
remain unverified. Module 12 local browser prototype acceptance is complete
based on manual live validation and offline tests; production identity and
shared state remain outside the prototype scope. Module 13 local full-duplex,
RMS-gated barge-in and same-process recovery acceptance is complete based on
offline checks and user-reported live validation; general acoustic performance
and measured end-to-end latency remain unverified. **This is not a production
readiness or full-roadmap completion claim.** Telephony,
production identity and human-review operations, broader live-model evaluation,
observability, MCP integrations and deployment automation remain future
engineering work; no completion claim is made for those capabilities.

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
- [Module 11 — Detailed TTS summary](docs/module11-detailed-summary.md)
- [Module 11 — Closure evidence and outstanding acceptance](docs/module11-closure.md)
- [Module 12 — Browser real-time voice design and acceptance status](docs/module12-realtime-browser-voice.md)
- [Module 13 — Full-duplex voice, barge-in, recovery and acceptance](docs/module13-full-duplex-voice.md)

Modules 1–6 and 9 are represented by their source, tests, and learning
experiments linked in this README; the repository does not contain a separate
overview document for each of those modules.

---

*VoiceForge AI is an ongoing engineering learning and implementation project.*
