# VoiceForge AI

**Enterprise Voice AI Agent Platform**

VoiceForge AI is a hands-on engineering project for building a production-oriented, real-time AI voice agent using Python, Microsoft Azure, and modern AI engineering frameworks.

The project follows a **20-module, implementation-first roadmap**. Each module is developed, tested, and verified before moving to the next.

## Project Status

- **Completed:** Modules 1–10 (including guardrails, policy enforcement, red teaming, and offline security evaluation)
- **Next:** Module 11
- **Approach:** Sequential, self-paced, and verification-driven

## Implemented Capabilities

### Module 1 — Audio and Asynchronous Processing

- PCM audio fundamentals and chunk-based processing
- Audio buffering and producer-consumer queues
- Python asynchronous programming and concurrency
- Backpressure and streaming foundations

### Module 2 — Speech-to-Text Integration

- Azure AI Speech and Deepgram STT adapters
- Streaming transcription
- Provider lifecycle management and orchestration
- Error handling, fallback, and recovery scenarios
- Automated tests for streaming and failure cases

### Module 3 — Speech-to-Text Evaluation

- Evaluation dataset preparation and validation
- Common Voice dataset integration
- Azure and Deepgram evaluation runners
- Transcript normalization
- Word Error Rate (WER) and Character Error Rate (CER)
- Error analysis and evaluation reporting

**Evaluation snapshot:** 30 recordings evaluated per provider. Corpus WER: Azure **6.27%**, Deepgram **7.38%**. CER: **2.80%** for both providers. These figures describe the evaluated sample, not general provider performance.

### Module 10 — Guardrails, Policy Enforcement, and Security Evaluation

- Deterministic input checks for recognized authentication secrets, payment-card redaction, and prompt-injection patterns.
- LangGraph orchestration with NeMo intent routing treated as an untrusted proposal, followed by deterministic business-policy enforcement.
- ACL-filtered Azure AI Search retrieval interfaces, retrieved-evidence filtering, trusted citation metadata validation, and safe abstention.
- SQLite-backed support-ticket confirmation reservations, execution ledger, ownership leases, and idempotent recovery.
- Deterministic red-team scenarios and an offline evaluation runner with JSON/Markdown reports and acceptance gates.

The secure workflow is a development integration boundary. Production identity,
live-model resistance, factual entailment, deployment controls, and a real
human-review process are not established by the local tests. See
[the Module 10 completion summary](docs/module10-guardrails-complete-summary.md)
and [the implementation inventory](docs/module10-implementation-inventory.md).

## Remaining Roadmap Capabilities

The next modules will extend the implemented foundations with:

- Real-time voice transport, WebRTC, telephony, and barge-in
- Production-grade identity and an operational human-review process
- Broader live-model/security evaluation and production observability
- MCP integrations, CI/CD, and Azure deployment

These are roadmap items, not claims of completed implementation.

## Technology Stack

| Area | Technology |
| --- | --- |
| Language | Python |
| Package management | uv |
| Speech recognition | Azure AI Speech, Deepgram |
| Cloud platform | Microsoft Azure |
| Version control | Git and GitHub |

Additional frameworks and services will be introduced as their modules are implemented.

## Development Approach

1. Understand the concept before implementing it.
2. Build functionality incrementally and verify behavior.
3. Refactor after the implementation works.
4. Add and run relevant tests.
5. Commit verified milestones to version control.

## Security and Local Data

Credentials are provided through environment variables rather than committed to the repository. The `.gitignore` excludes local virtual environments, audio recordings, and downloaded Common Voice audio data.

## Project Structure

```text
src/voiceforge/
  main.py                 Application entry point
  voice_pipeline.py       Voice request lifecycle
  schemas.py              Shared data schemas
  stt/
    azure_adapter.py      Azure Speech adapter
    deepgram_adapter.py   Deepgram adapter
    controller.py         Provider/session state and recovery
    failure_coordinator.py
    interface.py
    models.py
    orchestrator.py       Startup, fallback, and shutdown coordination
    transcript_buffer.py
  guardrails/               Deterministic policy, input, RAG, and ticket controls
  rag/                      Retrieval, ACL, generation, and evidence models
tests/                    Existing executable regression and integration scenarios
learning/experiments/     Standalone audio, async, and queue demonstrations
learning/guardrails/      NeMo and guarded-RAG learning/smoke examples
evaluations/
  audio/                  Recording and audio validation tools
  datasets/               Dataset preparation, manifests, and validation
  metrics/                Evaluation metrics and normalization
  providers/              Evaluation-specific provider adapters and runners
  reports/                Evaluation reporting scripts
  runner/                 Evaluation orchestration
pyproject.toml
uv.lock
```

The `evaluations/providers/` adapters are intentionally kept separate from
`src/voiceforge/stt/`: they serve evaluation workflows and are not duplicates
of the application's streaming adapters.

## Installation and Environment

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).
From the repository root, install the locked dependencies and the project:

```powershell
uv sync
```

Mem0's local memory experiment uses `mem0ai[nlp]`, `fastembed`, and the
`en_core_web_sm` spaCy model. These dependencies are tracked in the manifest
and lockfile and installed by `uv sync`; no separate pip installation or
spaCy model download is needed. The first BM25 search downloads public
`Qdrant/bm25` model assets and requires internet access.

Copy the safe template to a local `.env` file (ignored by Git), then fill only
the settings needed for the feature you use:

```powershell
Copy-Item .env.example .env
```

Never put credentials in `.env.example` or commit a populated `.env`.
`VOICEFORGE_EVAL_PRINCIPALS` is a development fixture setting, not a
customer-authentication mechanism.

`STT_PROVIDER` accepts `azure` or `deepgram`; Azure is the default. Azure Speech
and Deepgram credentials are needed for their respective live STT providers.
The LLM and voice response path additionally requires the Azure OpenAI settings.
Live use of audio input/output requires an available microphone/speaker.

## Running the Application

Run the voice-agent entry point from the repository root:

```powershell
uv run python -m voiceforge
```

The installed `voiceforge` command is also available after `uv sync`:

```powershell
uv run voiceforge
```

## Module 7 Persistent Memory

The opt-in memory subsystem provides scoped semantic/episodic memory,
timestamp-resolved preferences, bounded conversation summaries, authorized
RAG integration and testable STT/TTS boundaries. Existing experiments and the
single-request voice pipeline remain unchanged. Production authentication must
be supplied by the host application.

See [Module 7 memory](docs/module7-memory.md) for configuration, tests,
independent validation commands and operational limitations.

## Module 10 Guardrail Verification

Run the local guardrail suite and offline security evaluation from the
repository root:

```powershell
uv run pytest tests\guardrails
uv run python -m voiceforge.guardrails.security_evaluation --output-dir evaluations\reports\guardrail-security
```

The evaluation uses deterministic local doubles; it does not call Azure or a
live model. Reports distinguish measured outcomes from inconclusive and
unmeasured properties. The complete architecture, step outcomes, inventory,
test results, and production limitations are documented in the
[Module 10 summary](docs/module10-guardrails-complete-summary.md) and
[implementation inventory](docs/module10-implementation-inventory.md).

Legacy scripts under `learning\langgraph\` are educational examples; some
perform ticket or retrieval operations without the secure Module 10 entry
point. Do not expose them as production entry points.

## Tests

Run the automated test suite, including the endpointing and Module 5 tests:

```powershell
uv run pytest
```

Run a focused test module with:

```powershell
uv run pytest tests\test_module5_sessions.py
```

Scripts such as `adapter_test.py`, `deepgram_file_test.py`,
`deepgram_streaming_test.py`, `stt_live_*_test.py`, `stt_latency_test.py`,
`stt_test.py`, and `tts_test.py` exercise live providers, network access, or
audio devices and require their corresponding local credentials/hardware.

## Module 5 Conversation Experiments

The Module 5 examples remain runnable under `learning\experiments\`. Shared
streaming adapters, conversation state/history, intent-slot management, and
session handling are implemented under `src\voiceforge\`.

```powershell
uv run python learning\experiments\llm_streaming_experiment.py
uv run python learning\experiments\llm_cancellation_experiment.py
uv run python learning\experiments\llm_adapter_experiment.py
uv run python learning\experiments\conversation_history_experiment.py
uv run python learning\experiments\conversation_state_experiment.py
uv run python learning\experiments\intent_slot_experiment.py
uv run python learning\experiments\intent_state_integration_experiment.py
uv run python learning\experiments\session_isolation_experiment.py
```

## Module 4 Endpointing Experiments

The Silero and simulated endpointing experiments share
`voiceforge.endpointing.EndpointingController`. Run the simulations with:

```powershell
uv run python learning\experiments\endpointing_experiment.py
uv run python learning\experiments\double_talk_experiment.py
uv run python learning\experiments\noise_experiment.py
```

Run Silero VAD with a local 16 kHz, mono, 16-bit PCM WAV file:

```powershell
uv run python learning\experiments\silero_experiment.py speech_test.wav
```

The double-talk simulation marks concurrent agent playback and microphone
VAD-positive frames as potential overlap; it does not determine whether those
frames are customer speech or speaker echo.

## Running Evaluations

Validate the checked-in STT manifest without calling an external provider:

```powershell
uv run python -m evaluations.datasets.validate_dataset
```

Run the provider evaluation pipeline with local audio files and valid Azure
Speech and Deepgram credentials:

```powershell
uv run python -m evaluations.runner.automated_evaluation_runner `
  --dataset evaluations\datasets\stt_evaluation_dataset.json `
  --output evaluations\reports\stt_evaluation_results.json
```

STT evaluation JSON files at the reports root are generated locally and
excluded from Git. Sanitized Module 10 security-evaluation reports are written
under `evaluations\reports\guardrail-security\` for review; inspect them before
including them in a change.

---

*VoiceForge AI is an ongoing engineering learning and implementation project.*
