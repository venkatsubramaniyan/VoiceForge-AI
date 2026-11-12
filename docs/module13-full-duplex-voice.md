# Module 13: Full-duplex voice and barge-in

## Status and scope

Module 13 adds a full-duplex interruption path to the Module
12 local browser prototype. The browser may continue sending microphone frames
while response audio is playing. A backend RMS energy gate confirms sustained
input before cancelling the matching response turn. The server keeps an
in-memory record of generated response text and the subset of complete text
segments whose PCM frames were all acknowledged by the browser.

**Status: local prototype acceptance COMPLETE.** Implementation, offline
regression checks and user-reported live browser validation are complete.
Quantified false-trigger rates, general acoustic/AEC performance and measured
end-to-end microphone-to-cancellation latency remain **NOT VERIFIED**. This
does not establish production readiness or full acceptance of a broader
voice-agent roadmap. No paid Azure calls were executed during the final
engineering review; the live results below were supplied by the user.

## Live browser acceptance — November 12, 2026

The user reported the following actual manual browser results:

| Scenario | Result | Scope |
| --- | --- | --- |
| Normal voice conversation | **PASSED** | Local browser speech capture, response and playback |
| Natural barge-in | **PASSED** | Speaking during the assistant response interrupted it |
| Repeated interruptions | **PASSED** | Multiple interruptions in the tested session |
| Continuous clapping | **PASSED on latest retest** | An earlier test caused an interruption; the latest retest did not |
| Manual disconnect/reconnect | **PASSED** | Microphone was intentionally restarted by the user |
| Automatic WebSocket reconnection | **PASSED** | Development-only Simulate connection drop control; FastAPI stayed running |
| Automatic microphone restoration | **PASSED** | Active capture returned after automatic recovery |
| Voice conversation after automatic recovery | **PASSED** | A fresh conversation continued following recovery |

The automatic recovery test closed the current socket using **Simulate
connection drop**, without ending the backend session, while FastAPI remained
running. It exercised the existing authenticated resume and microphone
restoration path, not backend restart recovery or a measured real-network
outage. The clapping result is one local retest, not proof of noise rejection
under all conditions. No device matrix, quantitative noise/echo rejection
study, or acoustic interruption-latency measurement was provided.

**Backend restart recovery is not supported:** sessions and transcript state
are stored in process memory. After restart the user must click Connect for
a new session and explicitly start the microphone; old context is not restored.

## Architecture

```mermaid
flowchart LR
  Mic["Microphone capture stays active"] --> AEC["Browser AEC / noise suppression / AGC request"]
  AEC --> Worklet["AudioWorklet: 16 kHz mono, 20 ms frames"]
  Worklet --> WS["Versioned FastAPI WebSocket"]
  WS --> STT["Azure Push STT when configured"]
  WS --> VAD["RMS gate on validated PCM"]
  VAD -->|sustained energy and active turn| Cancel["Cancel only matching turn"]
  Cancel --> LLM["Stop LLM text stream"]
  Cancel --> TTS["Close Module 11 TTS stream"]
  Cancel --> Credits["Wake and release playback-credit wait"]
  LLM --> Segments["Text segmentation and captions"]
  Segments --> TTS
  TTS --> Credits
  Credits --> PCM["Per-turn, bounded PCM frames"]
  PCM --> WS
  WS --> Player["Sequential browser playback"]
  Player --> Ack["audio.played: turn_id + frame sequence"]
  Ack --> Credits
  Cancel --> Recovery["Store generated text separately from fully acknowledged text"]
  Recovery --> Next["Include interruption context in next turn prompt"]
  Next --> LLM
```

Module 13 reuses the Module 12 WebSocket framing, playback-credit window,
Module 11 streaming TTS provider contract, browser player and session. The
normal Module 12 flow still handles text submission and completed turns. No
Realtime chat route invokes the Module 10 ticket workflow or other business
actions.

## Activity detection and interruption

`RmsVoiceActivityGate` receives the same validated 16 kHz mono signed-int16
PCM frames already delivered to Azure Push STT. For each frame it calculates
normalized RMS energy:

```text
RMS = sqrt(mean(sample * sample)) / 32768
```

When RMS is at least the configured threshold for the minimum number of
consecutive frames, the gate emits one speech-start event. A below-threshold
frame resets the candidate run and rearms the gate. If there is no active
assistant turn, a confirmed event does not cancel anything. The default 300 ms
minimum over 20 ms frames requires 15 consecutive frames; this is a lightweight
energy heuristic, not the installed Silero VAD model.

The server snapshots the active turn before awaiting cancellation. Its
`interrupt_turn` path checks that turn ID again under the turn lock, marks that
turn inactive, cancels and joins its task, and emits `turn.interrupted`.
Cancellation unwinds the Module 11 TTS stream and closes `_PlaybackCredits`,
which wakes a producer blocked on the three-second playback window. Old-turn
output and acknowledgements cannot affect a newer turn. On browser playback
errors the existing client interrupts the active turn; on disconnect the
backend cancels pending tasks and closes recognizer, TTS, LLM and socket
resources. A normal turn is not marked complete until every sent PCM frame is
acknowledged. After synthesis reaches end-of-stream, the final acknowledgement
drain has a 30-second timeout; expiry marks the turn interrupted, preserves the
generated-versus-acknowledged distinction and notifies the browser rather than
reporting a false completion. This final-drain timeout is not a general
watchdog for a producer waiting on playback credits during synthesis.

The browser requests echo cancellation, noise suppression and automatic gain
control, but those features depend on browser, driver and room behavior. They
cannot guarantee that speaker output will not reach the microphone. RMS
thresholds can mistake echo, noise or music for user speech; increasing the
minimum duration or threshold trades faster interruption for fewer triggers
and may miss quiet speech. The manual results above do not establish systematic
real-device tuning or quantified noise/echo performance.

## Interrupted-response context and safe operations

The session stores two separate values for an interrupted turn:

- `generated_text`: text produced by the model before cancellation. It may
  include content that was never played.
- `delivered_text`: only the completed text segments for which every associated
  audio frame received a playback acknowledgement.

The latter is still an approximation: a browser acknowledgement means Web
Audio finished scheduling/playing that buffer, not that a person acoustically
heard it. Partial segments, segments with unacknowledged frames, and interrupted
output are not represented as delivered. The next prompt includes both values
and instructs the model not to assume generated-but-undelivered text was heard.
User messages are recorded when accepted; assistant transcript entries are
added only on normal completion.

Transcript and recovery state live in `SessionAuthority` memory. They survive
a browser reconnect only while the same backend process and session remain
alive. They are lost on process restart and are not shared across workers.
This feature does not retry, resume, or cancel an approved ticket operation.
The existing Module 10 authorization and confirmation workflow remains a
separate boundary; the realtime assistant has no tool/action interface.

## Automatic reconnect and microphone recovery

The browser retries a dropped connection at most five times, with exponential
delays starting at 400 ms and 25% jitter. The attempt counter resets only after
`session.ready`, not after an HTTP resume response or WebSocket open. Network
errors, request timeouts, HTTP 409, and HTTP 500/502/503/504 are retryable.
Both HTTP requests and WebSocket readiness have a 10-second timeout. Empty or
non-JSON error bodies retain their HTTP status and show a sanitized message;
invalid successful responses never become session credentials.

HTTP 401/403 and WebSocket authorization rejections stop recovery. In
particular, restarting FastAPI loses its in-memory sessions: the existing
resume endpoint returns 403 for a missing session as well as an unauthorized
one. The frontend cannot safely distinguish those cases, so it displays a
new-session instruction instead of retrying authorization or silently creating
a replacement session. A lost resume response may also lose a rotated token;
that requires a new session rather than bypassing token validation.

Unexpected disconnects stop old capture and playback, clear obsolete turn and
caption state, and remember microphone intent. Capture is restored once, only
after `session.ready`. Restoration errors offer a manual Start microphone
retry. Intentional Disconnect, manual Stop microphone, or terminal recovery
failure clears microphone intent. Clicking Connect after those events does
not automatically restart capture. Pending requests, timers and late capture
results are invalidated on disconnect or unmount; old socket events are ignored.
No prior question or response audio is automatically resubmitted.

### Manual browser verification (not automated live evidence)

Use the running frontend origin already allowed by the backend (for example
`http://localhost:5174`). No frontend secret configuration is required. Do not
change origin security checks to work around an allowlist mismatch.

1. Connect, choose Start microphone, and confirm transcription and playback.
2. With the microphone active, stop FastAPI in its terminal using Ctrl+C.
   Expect capture and old response audio to stop, then numbered reconnect
   attempts. An empty proxy error must not show `Unexpected end of JSON input`.
3. Before retry exhaustion, restart from the repository root:

   ```powershell
   uv run uvicorn voiceforge.realtime.app:app --host 127.0.0.1 --port 8000
   ```

4. Because this is a process restart, expect resume to return 403 and a clear
   instruction to click Connect for a new session. No refresh is needed;
   microphone capture must remain off until Start microphone is chosen.
5. To test automatic same-session recovery separately, keep FastAPI alive and
   click **Simulate connection drop** while connected. This control is available
   only in Vite development mode (`npm run dev`), not the production build.
   It closes the current WebSocket with application code 4000 without sending
   `session.end` or clearing microphone intent. It simulates an unexpected
   application connection loss, not an actual network failure.
6. With the original backend session still alive, expect session-ready
   recovery and one restored capture stream; speak a fresh phrase. Do not
   expect the interrupted question or audio to replay.
7. Click Disconnect, then Connect again: capture must stay off. Separately
   leave the server unavailable through all five attempts and confirm a
   terminal message with a usable Connect button.

Live cloud speech during these checks may incur costs. Mocked regression
tests cover the state transitions, not real browser permission/device recovery.

## Configuration

All settings are read from the repository-root `.env` by the existing realtime
configuration loader:

| Variable | Default | Bounds / behavior |
| --- | ---: | --- |
| `VOICEFORGE_REALTIME_VAD_ENABLED` | `1` | `0` disables automatic barge-in; `1` enables it |
| `VOICEFORGE_REALTIME_VAD_RMS_THRESHOLD` | `0.035` | Normalized RMS threshold, `0.001`–`0.5` |
| `VOICEFORGE_REALTIME_BARGE_IN_MIN_SPEECH_MS` | `300` | Required consecutive speech duration, `100`–`2000` ms |

These are not authentication settings. Development identity remains loopback-
only and single-process as documented in the [Module 12 guide](module12-realtime-browser-voice.md).

## Reproducible offline component evaluation

Run the same `RmsVoiceActivityGate` and the same task-cancel-and-wait helper
used by the WebSocket server; the evaluation does not load credentials or call
cloud services:

```powershell
uv run python -m evaluations.realtime.benchmark_vad --runs 100
```

The default command writes machine-readable results to
`evaluations/realtime/results.json` (local generated output, ignored and not
committed). The recorded 100-run result from the earlier component evaluation
was:

| Metric | Result | Meaning |
| --- | ---: | --- |
| Synthetic runs | 100 | Repeated local component trials |
| Media onset to VAD decision | 300 ms | Required 15 × 20 ms frames, assuming regular frame arrival |
| Gate processing wall time | 0.474 ms median; 1.010 ms P95 | CPU time to process 15 synthetic frames, not media-time onset |
| Task cancellation and cleanup | 0.014 ms median; 0.022 ms P95 | Local task cancellation and join component |
| Estimated backend onset-to-cancel P95 | 301.032 ms | Media-frame window plus measured gate-processing and cancel/join P95 times |
| Component-model target | 400 ms; met | Not an end-to-end latency claim |

This evaluation does not exercise browser capture, AudioWorklet scheduling,
actual acoustic echo cancellation, WebSocket/network delay, Azure STT, LLM/TTS,
speaker hardware, or human hearing. Constant-amplitude synthetic PCM only
checks the configured energy gate; it does not establish speech recognition
accuracy, false-positive rates or quiet-speech recall. The separate manual
browser results above establish local functional acceptance, not those
quantitative metrics. Adding the two component P95 values to the frame window
is a model, not an observed end-to-end P95 distribution.

## Code and tests

| File | Responsibility |
| --- | --- |
| `src/voiceforge/realtime/voice_activity.py` | RMS gate and speech-start/rearm events |
| `src/voiceforge/realtime/config.py` | Bounded VAD configuration |
| `src/voiceforge/realtime/app.py` | Concurrent PCM inspection, guarded active-turn cancellation, recovery context, resource cleanup and cancellation timing |
| `src/voiceforge/realtime/auth.py` | In-memory session transcript and interrupted-response state |
| `frontend/src/audio.ts` | Existing microphone AEC/noise-suppression/AGC requests and playback lifecycle |
| `frontend/src/App.tsx` | Existing full-duplex controls, stale-socket filtering and microphone restore after reconnect |
| `evaluations/realtime/benchmark_vad.py` | Repeatable no-cloud component benchmark |
| `tests/realtime/test_voice_activity.py` | Threshold, duration, rearm and invalid PCM/configuration tests |
| `tests/realtime/test_websocket_app.py` | Speech-triggered cancellation, unplayed text handling, next-turn context and in-process resume coverage |
| `tests/realtime/test_configuration.py` | VAD setting parsing and bounds |
| `frontend/src/App.reconnect.test.tsx` | Microphone intent restoration and stale-socket event rejection |

Focused checks:

```powershell
uv run pytest -q tests/realtime/test_voice_activity.py tests/realtime/test_configuration.py tests/realtime/test_playback_credits.py tests/realtime/test_websocket_app.py
Set-Location frontend
npm run test
npm run build
npm run e2e
```

Focused realtime backend tests reported **20 passed**, the frontend suite
reported **8 passed**, the TypeScript/Vite build passed, and mocked Playwright
reported **2 passed**. The full offline Python suite reported **760 passed, 7
skipped and 5 live tests deselected**. These tests are local and do not make
paid Azure calls.

After the reconnect/microphone-recovery fix, `npm test` reported **40 passed,
0 failed** across four files. `npm run build` (TypeScript checks and Vite
production build) passed, and `npm run e2e` reported **2 passed, 0 failed**
with mocked service responses. No backend code changed in that follow-up;
the Python counts above remain the earlier Module 13 evidence, not a new
backend run. Live microphone recovery has not been verified by those tests.

After adding the development-only connection-drop control, the frontend suite
reported **44 passed, 0 failed**, including four control-specific tests for
authenticated recovery with microphone restoration, inactive-microphone
preservation, authorization failure and production-mode hiding. TypeScript
checks and the production build passed; the control label was absent from
the generated production JavaScript. Recovery success and microphone capture
are mocked in these tests, not live device evidence.
The existing mocked Playwright checks reported **2 passed** after making their
Connect button selectors exact to avoid matching Simulate connection drop.

### Final delivery verification — November 12, 2026

- `uv run pytest -q tests\realtime`: **28 passed, 0 skipped, 0 failed**.
- `npm test` from `frontend`: **46 passed, 0 skipped, 0 failed**, four files.
- `npm run e2e` from `frontend`: **2 passed, 0 skipped, 0 failed**, mocked
  service responses.
- `npm run build`: TypeScript checks and Vite production build passed.
  Neither the simulation label nor its development close reason appeared in
  the generated production JavaScript.
- Final review fixed stale active-turn state after normal completion, held
  session ownership until old connection cleanup finishes (resume returns 409
  during cleanup), and added playback-drain/interruption and cleanup-race
  regression coverage. Security review found no vulnerabilities in the scoped
  Module 13 changes.
- Full offline regression, `uv run pytest -q -m "not azure_live and not tts_live"`:
  **761 passed, 7 skipped, 5 paid live tests deselected, 0 failed**.
  The seven skips are two opt-in Azure cache/memory checks and five opt-in
  real-Redis integration checks; no required offline test failed.

## Acceptance and limitations

| Requirement | Status | Evidence / limitation |
| --- | --- | --- |
| Keep microphone capture active during response playback | **PASS, LOCAL PROTOTYPE** | User-reported normal conversation, natural barge-in and repeated interruptions passed |
| Detect sustained input using the production gate | **PASS** | Synthetic threshold, duration, noise rejection and rearm tests; 100-run benchmark |
| Cancel only the currently active response | **PASS** | Backend WebSocket test triggers speech during playback and validates matching turn cancellation |
| Stop TTS, unblock playback-credit waits and clean resources | **PASS, LOCAL PROTOTYPE** | Offline cancellation/cleanup coverage plus user-reported interruption and recovery; exhaustive SDK/resource-leak testing remains unverified |
| Preserve generated-vs-acknowledged response context | **PASS, IN-MEMORY** | Test verifies unacknowledged generated content is not called delivered and is supplied to the next prompt |
| Recover after same-process browser reconnect | **PASS, IN-MEMORY** | Offline tests and user-reported automatic recovery with microphone restoration and a subsequent conversation |
| Intentional disconnect privacy | **PASS** | Manual reconnect passed with intentional microphone restart; offline tests reject auto-resume after Disconnect |
| Development-only connection-drop control | **PASS** | Resume still uses normal authentication; tests verify failure handling and production build exclusion |
| Keep business actions outside realtime chat | **PASS** | No ticket/action adapter is exposed; Module 10 guarded workflow remains separate |
| Meet the offline backend component target | **PASS, LIMITED** | 301.032 ms modeled P95 vs 400 ms target; excludes capture, network, STT and acoustic conditions |
| Local natural barge-in and clapping retest | **PASS, LIMITED** | User-reported natural/repeated interruption and latest clapping retest passed; earlier clapping interrupted playback |
| General acoustic/AEC performance, false-trigger rate and end-to-end cancellation latency | **NOT VERIFIED** | Local functional tests are not quantitative measurements or broad noise/device validation |
| Backend restart recovery | **NOT SUPPORTED** | In-memory session state is lost; explicit new session and microphone start required |
| Production identity, persistence, distributed sessions and SLOs | **OUT OF SCOPE** | Local prototype retains Module 12's loopback and single-process boundary |

Module 13 local implementation, offline evaluation and manual browser
acceptance are complete. Quantitative acoustic/performance and production
items above remain open; not every original roadmap criterion is claimed to
have passed.
