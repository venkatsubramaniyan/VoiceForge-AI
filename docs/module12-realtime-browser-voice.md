# Module 12: Real-time browser voice interface

## Status and scope

This document describes a local-development browser voice prototype that
connects to the existing VoiceForge Python project. It is not a production
voice service. Development sessions are deliberately restricted to loopback
clients, and the repository does not yet contain a trusted sign-in or identity
issuer.

Module 13 extends this browser path with sustained-energy barge-in and
interrupted-response context recovery. See the [Module 13 guide](module13-full-duplex-voice.md)
for its separate implementation and evaluation status.

The browser can capture microphone PCM, send it over a versioned WebSocket,
receive Azure Speech partial/final transcripts, submit text as a fallback, and
play incremental TTS audio. Manual local browser validation on November 11,
2026 verified Azure Speech-to-Text transcription, Azure OpenAI response
generation, Azure TTS speaker playback, complete playback without buffer
overflow, manual interruption, and disconnect/reconnect followed by a
successful response. These are manual live results, separate from the
automated offline test suite. No paid calls are made by tests.

**Status:** local prototype acceptance is **COMPLETE**. This does not claim
production readiness, automated live integration coverage, cross-browser
compatibility, or comprehensive physical-device testing.

## Architecture

```mermaid
flowchart LR
  Browser["React browser UI"]
  Capture["Microphone permission + AudioWorklet"]
  PCMIn["16 kHz mono PCM frames"]
  WS["FastAPI WebSocket<br/>versioned JSON + binary frames"]
  Session["Loopback-only development session<br/>one-use ticket + rotating resume token"]
  STT["Azure Speech PushAudioInputStream"]
  Transcript["Final speech transcript"]
  Typed["Typed text"]
  LLM["Azure OpenAI Responses text deltas"]
  Segment["Module 11 streaming segmenter"]
  Normalize["Normalization and pronunciation"]
  TTS["TTSProvider"]
  Azure["Azure Speech adapter"]
  Compatible["OpenAI-compatible adapter"]
  PCMOut["Bounded PCM producer queue"]
  Credits["Per-session, per-turn<br/>3-second playback credit window"]
  Output["Web Audio sequential playback<br/>8-second client buffer limit"]

  Browser --> Capture --> PCMIn --> WS
  WS --> Session
  WS --> STT --> Transcript
  Transcript --> Browser
  WS -->|text.submit| Typed
  Transcript --> LLM
  Typed --> LLM
  LLM --> Segment --> Normalize --> TTS
  TTS --> Azure --> PCMOut
  TTS --> Compatible --> PCMOut
  PCMOut --> Credits --> WS --> Output --> Browser
  Browser -. "audio.played: turn_id + frame sequence" .-> Credits
  Browser -. "manual interrupt / disconnect" .-> WS
```

The project’s existing desktop voice application remains the default
application entry point. The browser flow is a separate, opt-in application
started with Uvicorn. It reuses Module 11 text streaming and TTS components;
it does not route model output through the guarded Module 10 workflow, and it
does not replace that workflow.

## Browser-to-server protocol

The browser first sends a JSON authentication control. The server requires
version `1`, rejects unknown control fields, and consumes each short-lived
connection ticket once. Other controls include `heartbeat`, `text.submit`,
`turn.interrupt`, `audio.played`, and `session.end`. An `audio.played`
acknowledgement includes the response `turn_id` and the binary frame sequence.
The server accepts it only for the active turn on that session's WebSocket and
only once for a frame it has sent.

Microphone and response audio use a 13-byte header followed by little-endian
signed 16-bit PCM:

| Field | Size | Encoding |
| --- | ---: | --- |
| Magic `VF12` | 4 bytes | ASCII |
| Protocol version | 1 byte | unsigned |
| Sequence number | 4 bytes | big-endian unsigned integer |
| Audio frames per channel | 4 bytes | big-endian unsigned integer |
| PCM payload | variable | signed 16-bit little-endian samples |

Browser input is 16 kHz, mono, and 20 ms per frame: 320 samples or 640 PCM
bytes per message. The server validates exact input frame size, sequence order,
PCM alignment, message size and per-session byte limits. Output carries the
sample rate and channel count in an `audio.start` control; mono and stereo
16-bit chunks are supported. The binary frame sequence restarts for each
response turn.

## Session boundary and security

`SessionAuthority` creates in-memory sessions, HMAC-signed one-use connection
tickets, and rotating one-use resume tokens. The session endpoint checks both
the allowlisted browser origin and the actual socket peer address; development
authentication accepts loopback only. An active session cannot have its resume
credential rotated by a second connection. Expired sessions are removed when
new sessions are created.

The default identity is a fixed local-development principal. It is not a
customer identity, Entra ID, OAuth, or a production authorization mechanism.
Session transcripts, tickets and ownership state exist only in process memory;
there is no multi-worker consistency or restart recovery. Production session
issuance intentionally returns `503` until a trusted host identity integration
is implemented. A configured signing key protects ticket signatures but does
not itself authenticate users.

Only identifiers, event types and exception class names are written to
application logs. Speech credentials and transcript/audio contents are not
logged by this feature. Real speech still sends audio to the configured Azure
Speech service, and model text to the configured Azure OpenAI endpoint; use
synthetic or non-sensitive inputs.

## Code map

| File | Responsibility |
| --- | --- |
| `src/voiceforge/realtime/config.py` | Root `.env` parsing and bounds for origins, sessions, messages, audio and heartbeat |
| `src/voiceforge/realtime/auth.py` | In-memory session ownership, signed tickets, resume rotation, expiry and active-connection checks |
| `src/voiceforge/realtime/protocol.py` | Strict versioned JSON controls and binary PCM frame validation |
| `src/voiceforge/realtime/azure_push_stt.py` | Azure Speech continuous recognition fed from validated browser PCM |
| `src/voiceforge/realtime/app.py` | FastAPI session endpoints, WebSocket lifecycle, text/voice turns, streaming audio and cleanup |
| `frontend/src/App.tsx` | Accessible connection, microphone, captions, text fallback, interruption and reconnect controls |
| `frontend/src/audio.ts` | Web Audio playback queue, mute gain, microphone capture and resource cleanup |
| `frontend/public/pcm-capture.worklet.js` | Windowed-sinc downsampling, clipping protection, 16-bit encoding and fixed 20 ms frames |
| `frontend/src/protocol.ts` | Browser-side control and PCM framing |
| `tests/realtime/` | Offline session, protocol, input-frame, isolation and WebSocket tests |
| `frontend/src/*.test.ts*` | Offline UI, protocol, stereo decode and playback tests |
| `frontend/e2e/app.spec.ts` | Playwright browser workflow with mocked service responses |

The server passes the Azure Speech recognizer’s partial and final callbacks to
the browser. A final phrase begins a response turn. Typed text follows the same
response path. `OpenAIResponseTextSource` supplies output-text deltas to
`LLMResponseAudioStreamer`, which segments and synthesizes them with the
configured Module 11 `TTSProvider`. Each response’s PCM frames are awaited over the WebSocket, and a per-turn
playback-credit window limits unplayed audio to three seconds. The browser
returns a credit only after Web Audio reports that the corresponding frame
finished playback. This bounds the server-to-browser send-ahead independently
of the provider-side queue, which uses
`VOICEFORGE_REALTIME_AUDIO_QUEUE_CHUNKS`.

## Cancellation, reconnect and playback

- The user can stop microphone capture or explicitly interrupt a response.
  Module 13 adds a backend RMS energy gate for automatic barge-in; it is a
  prototype heuristic, not production VAD or proof that echo is absent.
- Interrupting or replacing a turn cancels its server task, TTS stream and
  pending playback-credit wait. Acknowledgements for old, duplicate or
  interrupted turns cannot release credits for the current turn. Each turn has
  its own output frame sequence.
- The browser schedules PCM buffers sequentially and limits scheduled audio to
  eight seconds as a final safety check. The three-second server playback
  window normally keeps the browser below that limit. Muting sets a gain node
  to zero while continuing to validate incoming sequence numbers and return
  playback acknowledgements.
- If a connection drops unexpectedly, the browser retries with bounded
  exponential delay and jitter. Resume tokens rotate after a disconnected
  session is authorized; a `409` active-connection response is retried rather
  than consuming the token.
- Captions show finalized user text and AI text associated with the segment
  beginning playback. They are phrase/segment captions, not word-level timing
  or evidence of acoustic onset.
- Microphone tracks, worklets, recognizers, TTS streams, clients and sockets
  have explicit stop/close paths. Provider-specific hardware or cloud cleanup
  still requires live verification.

## Configuration and local startup

Use the repository-root `.env` file and keep its values private. Relevant
variable **names** are:

- Development boundary: `VOICEFORGE_REALTIME_DEV_AUTH`,
  `VOICEFORGE_REALTIME_ALLOWED_ORIGINS`,
  `VOICEFORGE_REALTIME_TOKEN_LIFETIME_SECONDS`,
  `VOICEFORGE_REALTIME_SESSION_LIFETIME_SECONDS`,
  `VOICEFORGE_REALTIME_HEARTBEAT_SECONDS`,
  `VOICEFORGE_REALTIME_MESSAGE_MAX_BYTES`,
  `VOICEFORGE_REALTIME_AUDIO_QUEUE_CHUNKS`,
  `VOICEFORGE_REALTIME_MAX_SESSIONS`,
  `VOICEFORGE_REALTIME_MAX_SESSION_AUDIO_BYTES`, and
  `VOICEFORGE_REALTIME_SIGNING_KEY`.
- Module 13 barge-in: `VOICEFORGE_REALTIME_VAD_ENABLED`,
  `VOICEFORGE_REALTIME_VAD_RMS_THRESHOLD`, and
  `VOICEFORGE_REALTIME_BARGE_IN_MIN_SPEECH_MS`.
- Browser speech recognition: `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION`.
- Text generation: `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, and
  `AZURE_OPENAI_DEPLOYMENT`.
- Speech synthesis: the Module 11 `VOICEFORGE_TTS_*` settings and the
  corresponding provider credentials.

`VOICEFORGE_REALTIME_DEV_AUTH=1` is the documented local mode. Do not set it
to `0` to deploy: no trusted production identity issuer or persistent shared
session store is included. `VOICEFORGE_REALTIME_ALLOWED_ORIGINS` must match
the browser origin exactly.

From PowerShell at the repository root, start the backend in one terminal:

```powershell
uv sync
uv run uvicorn voiceforge.realtime.app:app --host 127.0.0.1 --port 8000
```

Start the browser UI in another terminal:

```powershell
Set-Location frontend
npm ci
npm run dev
```

Vite proxies `/api` HTTP and WebSocket traffic to the loopback backend. The UI
requires explicit microphone permission; typed text remains available when
Azure Speech is unconfigured or unavailable. A production static frontend
would require an HTTPS reverse proxy that correctly routes WebSockets; no such
deployment configuration is provided.

## Validation and evidence

Offline checks:

```powershell
uv run pytest tests\realtime -q
uv run pytest -q -m "not azure_live and not tts_live"
Set-Location frontend
npm ci
npm run build
npm test
npx playwright install chromium
npm run e2e
```

The offline pytest, build and Vitest checks do not make paid service calls.
Playwright E2E uses a mocked backend conversation and requires the configured
browser binary. It does not validate Azure credentials, Azure Speech audio
recognition, cloud TTS, speaker hardware, or production authentication. Record
exact outcomes after running; do not infer live readiness from the offline suite.

Offline validation at the Module 12 acceptance baseline: **751 passed, 7 skipped and 5 live tests
deselected** with `uv run pytest -m "not azure_live and not tts_live"`; **18
passed** in `tests/realtime`; the frontend production build passed; Vitest
reported **7 passed**; and mocked Playwright reported **2 passed**. These
automated tests use deterministic local fakes and do not make paid Azure calls.
Separately, the manual live browser checks listed above were completed on
November 11, 2026.

## Acceptance status and limitations

| Area | Status | Evidence or outstanding work |
| --- | --- | --- |
| Versioned JSON and PCM framing | Implemented | Offline malformed-version, sequence, size and PCM tests |
| Loopback development session isolation | Implemented for one process | Offline token, expiry, replay, peer-address and session isolation tests |
| Browser UI and text fallback | Implemented | React/Vitest and mocked Playwright tests |
| Browser PCM capture and playback | Implemented, manually live-verified | Azure transcription used browser microphone input and complete TTS response played through the local speaker; broad device/browser coverage remains unverified |
| Incremental Azure Speech input | Implemented, manually live-verified | Azure Speech transcription was observed in the local browser on November 11, 2026 |
| Azure OpenAI response and Module 11 TTS | Integrated, manually live-verified | Azure OpenAI generated the response and Azure TTS audio played through the local speaker |
| Playback backpressure and interruption cleanup | Implemented for one process | Three-second per-turn credit window, playback acknowledgements, stale-ack rejection, interrupted waiter and send-failure cleanup are offline-tested; full live response completed without overflow and manual interruption was verified |
| Reconnect and provider resource cleanup | Partially verified | Disconnect/reconnect followed by a successful response was manually verified; this is not comprehensive cleanup or device testing |
| Production authentication and multi-worker state | **BLOCKED** | Trusted identity integration and shared persistent session authority are absent |
| Automatic barge-in | Module 13 local acceptance complete | Offline tests and user-reported natural/repeated barge-in passed; general acoustic/AEC performance and false-trigger rates remain unverified; see Module 13 guide |
| Cross-browser compatibility and comprehensive physical-device testing | **NOT VERIFIED** | Manual validation covered one local browser/device setup only |
| Production deployment, observability and operational SLOs | **NOT VERIFIED** | Not part of local prototype acceptance; no production deployment was performed |

This is a completed local prototype acceptance milestone, not a
production-readiness claim and not full acceptance of a broader real-time voice
roadmap.
