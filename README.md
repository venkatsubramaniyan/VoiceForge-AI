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

## Current Repository Structure

- `azure_stt_adapter.py`, `deepgram_stt_adapter.py` — STT provider adapters
- `stt_controller.py`, `stt_orchestrator.py` — STT coordination
- `evaluations/datasets/` — dataset preparation, manifests, and validation
- `evaluations/providers/` — provider-specific evaluation runners
- `evaluations/metrics/` — evaluation metrics and normalization
- `evaluations/reports/` — evaluation reporting scripts
- `*_test.py` — implementation and failure-scenario tests
- `pyproject.toml`, `uv.lock` — Python dependencies

---

*VoiceForge AI is an ongoing engineering learning and implementation project.*
