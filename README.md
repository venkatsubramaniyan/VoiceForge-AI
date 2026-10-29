# VoiceForge AI

**Enterprise Voice AI Agent Platform**

VoiceForge AI is a hands-on engineering project for building a production-oriented, real-time AI voice agent using Python, Microsoft Azure, and modern AI engineering frameworks.

The project follows a **20-module, implementation-first roadmap**. Each module is developed, tested, and verified before moving to the next.

## Project Status

- **Completed:** Modules 1–3 (audio fundamentals, speech-to-text integration, and STT evaluation)
- **Next:** Module 4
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

## Planned Platform Capabilities

Future modules will introduce:

- Real-time voice interaction, VAD, WebRTC, and barge-in
- Streaming LLM responses and text-to-speech
- Advanced retrieval-augmented generation (RAG)
- LangGraph multi-agent orchestration
- Mem0 memory and Redis caching
- Model Context Protocol (MCP) integrations
- NeMo Guardrails and human-in-the-loop approvals
- Security, red teaming, and automated evaluations
- Observability, tracing, and performance monitoring
- Telephony integrations
- Event-driven ingestion and microservices
- CI/CD and Azure cloud deployment

These are **planned capabilities**, not claims of completed implementation.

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
tests/                    Existing executable regression and integration scenarios
learning/experiments/     Standalone audio, async, and queue demonstrations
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

Copy no credentials into source control. Create a local `.env` file (ignored by
Git) with the provider settings needed for the feature you use:

```text
STT_PROVIDER=azure
AZURE_SPEECH_KEY=
AZURE_SPEECH_REGION=
DEEPGRAM_API_KEY=
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_DEPLOYMENT=
```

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

Evaluation output JSON files are generated locally and excluded from Git.

---

*VoiceForge AI is an ongoing engineering learning and implementation project.*
