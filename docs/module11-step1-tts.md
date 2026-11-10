# Module 11, Assignment 1: TTS contracts and Azure Speech

This document records the assignment-by-assignment progression. Statements
about missing features describe that stage, not the final implementation.
For current architecture and acceptance, see the
[detailed summary](module11-detailed-summary.md) and
[closure report](module11-closure.md).

## Provider contract

`voiceforge.tts.AudioChunk` contains raw PCM bytes, the sample rate, channel
count, and bytes per sample. It rejects empty audio, invalid metadata, and
payload sizes that do not contain complete interleaved PCM frames.
`TTSProvider.stream(text)` is an asynchronous iterator of these chunks.
The contract does not include speaker playback or orchestration.

## Azure Speech adapter

`AzureSpeechTTSProvider` reads `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION`
from the repository-root `.env`. Optional `VOICEFORGE_TTS_VOICE` and
`VOICEFORGE_TTS_OUTPUT_FORMAT` settings select the neural voice and output
format. The defaults are `en-IN-PrabhatNeural` and
`Raw24Khz16BitMonoPcm`.

The adapter accepts Azure raw, 16-bit, mono PCM output formats at 8, 16,
22.05, 24, 44.1, or 48 kHz. Compressed and RIFF/WAV formats are rejected
because they cannot be represented as raw PCM `AudioChunk` payloads without
changing the contract or stripping container headers.

Each `stream()` call creates its own synthesizer, event handlers, audio queue,
and lifecycle state. Concurrent calls therefore do not share audio or
completion events. Audio callbacks are forwarded incrementally as independent
`AudioChunk` values.

The Azure SDK's `SpeechSynthesizer.synthesizing` signal supplies audio data
while synthesis is ongoing. The adapter sends each event's audio bytes to the
async iterator as its own chunk. It does not wait for the full result and split
that buffer after synthesis. `start_speaking_text_async` waits on a worker
thread so it does not block the caller's event loop; its future reports that
synthesis started (`SynthesizingAudioStarted`), not that synthesis completed.
The adapter treats the `synthesis_completed` event as the success signal and
the `synthesis_canceled` event as cancellation/failure. It requires a started
result and a successful completion event before ending the stream normally.
`audio_config=None` explicitly drops default-speaker output.

The implementation was checked against Azure Speech SDK 1.52.0 and the
[SpeechSynthesizer API reference](https://learn.microsoft.com/en-us/python/api/azure-cognitiveservices-speech/azure.cognitiveservices.speech.speechsynthesizer?view=azure-python),
which documents the ongoing `synthesizing` event, async start method, and that
`audio_config=None` drops output audio rather than using the default speaker.

## Local tests and opt-in live test

Credential-free tests use mocked SDK objects:

```powershell
uv run pytest tests\tts -q
```

The live integration test reads credentials and voice settings from `.env`,
generates a short synthetic utterance, and checks that real audio chunks are
returned. It is skipped unless explicitly enabled:

```powershell
$env:VOICEFORGE_RUN_AZURE_TTS_LIVE = "1"
uv run pytest tests\tts\test_azure_live.py -q
```

Live tests require an Azure Speech resource and may incur service usage. Do not
enable this test in routine offline runs.

SDK chunk timing and chunk sizes are controlled by Azure; this adapter
preserves event boundaries but does not promise fixed-duration frames or a
latency target. Closing an iterator before successful completion requests SDK
cancellation, waits for shutdown with bounded timeouts, and disconnects its
event handlers. Cleanup is idempotent across early close, task cancellation,
and provider errors, so cleanup failures do not replace the original
synthesis failure. The Azure SDK uses blocking worker-thread operations; if
the SDK does not return after a stop request, its worker may outlive the
bounded wait. This adapter does not forcibly terminate SDK-managed threads.
Audio playback, application-level interruption handling, and audio-stream
orchestration are outside this assignment.

## Module 11, Assignment 2: stream orchestration and cancellation

`TTSStreamOrchestrator` accepts any existing `TTSProvider` and exposes
`stream(text)` as an async iterator of `AudioChunk`, plus `await cancel()` for
explicitly stopping the active request. A newer consumed stream invalidates
the previous request. Queued chunks from the old request are never yielded;
the active-request check also prevents stale chunks from being emitted if a
provider continues after cancellation.

`VOICEFORGE_TTS_CANCELLATION_TIMEOUT_SECONDS` configures the maximum time an
explicit cancellation waits for provider shutdown; the default is 5 seconds.
It is read from the project-root `.env` using the same `dotenv_values` pattern
as the Azure adapter. A timeout does not establish that the provider or its
underlying SDK has stopped. The orchestrator retains ownership of a timed-out
producer task, observes its eventual result, and continues to suppress its
audio. Starting a replacement request does not wait for old-provider cleanup.

This orchestration layer has no playback, transport, or queue backpressure.

The adapter/orchestrator integration is covered by deterministic fake-SDK
tests for completed PCM streams, metadata, cancellation, latest-request-wins,
stale-audio suppression, provider errors, and event-handler cleanup. Separate
live integration tests exercise a completed Azure stream and cancellation of
an active stream through the orchestrator. They require
`VOICEFORGE_RUN_AZURE_TTS_LIVE=1`, use the existing Azure Speech settings from
the project-root `.env`, and apply an overall 45-second test timeout with
bounded cleanup attempts. They are skipped in normal offline test runs.

Run only the live orchestrator checks in PowerShell with:

```powershell
$env:VOICEFORGE_RUN_AZURE_TTS_LIVE = "1"; uv run pytest tests\tts\test_azure_orchestrator_live.py -q
```

## Module 11, Assignment 4: complete-response audio integration

`LLMResponseAudioStreamer` is a reusable integration boundary for a complete
assistant response string. Construct it with an existing
`TTSStreamOrchestrator`, then consume `stream_response(response_text)` as an
async iterator of `AudioChunk` values. It forwards each chunk as received;
speech synthesis remains incremental even though the input text is complete.
An empty or whitespace-only response produces no chunks and does not invoke
the provider.

`cancel()`, `interrupt()`, and `shutdown()` stop the active synthesis through
the injected orchestrator. New non-empty responses inherit the orchestrator's
latest-request-wins and stale-audio protection. Provider failures propagate
to the consumer, while early iterator closure is forwarded to the underlying
stream for cleanup. The response-streaming component itself does not own
pipeline wiring or play audio. Assignment 5 integrates it into
`voice_pipeline.py` as an opt-in mode and adds local PCM playback; it does not
add a transport.

The current boundary deliberately accepts complete LLM/agent text only. If a
future response API exposes incremental text tokens, a separate text-stream
adapter should define buffering, sentence/chunk boundaries, and cancellation
semantics before forwarding segments to TTS; this component does not treat
tokens as complete utterances.

Deterministic tests cover successful multi-chunk streaming, empty responses,
interruption/cancellation, supersession, error propagation, early closure,
shutdown, and task-exception handling. They do not prove live model behavior.

## Module 11, Assignment 5: pipeline playback integration

The synchronous `process_customer_request()` continues to request the full
LLM response before speech starts. `VOICEFORGE_TTS_OUTPUT_MODE` selects
`legacy` (default, existing Azure speaker playback) or `streaming`. Streaming
passes the complete response through `AzureSpeechTTSProvider`,
`TTSStreamOrchestrator`, `LLMResponseAudioStreamer`, and `StreamingResponsePlayer`.
Azure audio events are sent to playback as they arrive, without waiting for the
complete synthesized file.

`PCMPlayback` uses the project's installed `sounddevice.RawOutputStream` with
its managed audio callback. It configures the output sample rate and channel
count from each chunk and supports signed 16-bit PCM only (the Azure adapter's
supported format); other sample widths and metadata changes within one stream
are rejected. Device and callback errors are surfaced to the caller. Cancel,
interrupt, supersession, and shutdown discard buffered PCM and abort the
active output stream while cancelling synthesis. The callback-driven output
stream is owned and closed by the playback component; no application-created
worker thread is used.

Playback drain uses the remaining queued PCM duration, the output stream's
reported latency (or the final callback-buffer duration), and
`VOICEFORGE_TTS_PLAYBACK_DRAIN_MARGIN_SECONDS` from `.env` (default `2`).
`VOICEFORGE_TTS_PLAYBACK_STALL_TIMEOUT_SECONDS` (default `10`) separately
bounds time without PCM consumption. The drain deadline is fixed at end of
input, while the no-progress deadline can move forward only when PCM is
consumed; neither can wait indefinitely. The legacy constructor argument
`finish_timeout_seconds`, when supplied by callers, remains an alias for the
no-progress timeout.

The synchronous console pipeline calls `asyncio.run()` only after verifying
that no event loop is already running. Async callers should await
`speak_streaming_response()` directly. Ctrl+C cancels the managed async task
and triggers synthesis and playback cleanup. SDK and audio-device calls are
external operations; their own internal teardown may outlast the application's
bounded waits.

Streaming playback is an opt-in learning integration, not a claim of
production-grade device compatibility. Audio device channel support,
underruns, and hardware latency depend on the local sound device. It does not
add WebSocket transport, playback backpressure, or LLM token streaming.

For manual microphone-to-speaker verification, configure valid Azure Speech
and Azure OpenAI credentials in `.env`, then run:

```powershell
$env:VOICEFORGE_TTS_OUTPUT_MODE = "streaming"; uv run python -m voiceforge.voice_pipeline
```

## Module 11, Assignment 6, Step 1: integrated interruption

Deterministic tests exercise the real response player, response streamer,
orchestrator, and PCM playback together with an event-controlled provider and
manually driven fake output devices. They start response B on the same player
while response A is synthesizing and has buffered PCM. They verify cancellation
of A, device abort, rejection of buffered and cancellation-resistant late audio,
and natural completion and cleanup of B. Additional cases cover repeated and
overlapping interrupt/cancel/shutdown calls, synthesis and device cleanup
failures, and unhandled task exceptions.

The integrated test exposed an ownership bug: the cancelled A invocation called
global player cancellation after B had become active, stopping B as well.
Automatic cleanup now explicitly closes only the invocation's own response
iterator; PCM playback already cleans up its own device session. Explicit
`cancel()`, `interrupt()`, and `shutdown()` still stop the active synthesis and
playback together. No public API or configuration changes are required.

These are in-process integration guarantees using fake hardware and synthesis,
not new live Azure/device interruption verification. No microphone barge-in or
pipeline-level speech-detection mechanism is added.

## Module 11, Assignment 6, Step 2: external pipeline interruption

`StreamingInterruptionHandle` is caller-owned; there is no global active player.
Pass the same handle to `process_customer_request()`, `run_streaming_response()`,
or async `speak_streaming_response()` using the optional keyword
`interruption_handle`. The default path and legacy speaker output are unchanged.

```python
from voiceforge.tts import StreamingInterruptionHandle
from voiceforge.voice_pipeline import process_customer_request

handle = StreamingInterruptionHandle()
# Give handle.interrupt to an existing UI/control callback, including on another thread.
process_customer_request("Where can I find support?", interruption_handle=handle)
```

`handle.interrupt()` is synchronous, thread-safe, and nonblocking. It returns
`True` when a new cancellation request is queued, not when hardware has stopped.
Repeated requests for that response, or calls with no active response, return
`False`. Calls before streaming begins do not latch or cancel STT/LLM work.
The host must supply its own external control callback; this does not add a
console reader, microphone monitor, worker thread, or persistent event loop.

The pipeline owns and awaits one response task on its existing event loop.
The handle schedules cancellation with `loop.call_soon_threadsafe()`; all task
inspection and cancellation run on that loop. Task cancellation closes the
response iterator and aborts its PCM session, clearing queued audio. The task
also performs player shutdown before unregistering the handle. Repeated handle
requests do not inject cancellation again during cleanup.

Starting another response with the same handle requests cancellation of its
predecessor, even when the response loops differ. Identity-checked unregistering
and callbacks targeting the original task prevent old cleanup or delayed
cancellation from affecting the new response. These pipeline calls each own
their own player and playback instance.

Low-level sync/async streaming entry points propagate `asyncio.CancelledError`;
`process_customer_request()` reports interruption and returns `False`, as for
Ctrl+C. Normal synthesis/playback errors remain visible, and shutdown errors
are logged without replacing an earlier error or cancellation.

Deterministic tests cover external-thread interruption across the synchronous
bridge, cancellation before the first chunk, active synthesis/playback and drain,
repeated interruption, no active response, supersession, delayed old callbacks,
normal completion, error propagation, and cleanup failures. Real Azure stop
latency and physical device-buffer flushing still require manual verification
using a host control callback. SDK/device teardown retains the previously
documented external-operation limitations. No configuration settings, concurrent
STT listening, or microphone barge-in are introduced.

## Module 11, Assignment 6: manual live interruption check

The standalone Windows harness is
`tests/tts/manual_azure_interruption.py`. It is not a collected pytest test and
does not run during regression checks. It uses the real Azure adapter,
orchestrator, response streamer, player, and `sounddevice.RawOutputStream`;
no STT or LLM call is made. Existing Azure credentials, voice, format, and
cancellation/playback settings are read from the project-root `.env`.

Add this explicit opt-in to `.env` only when ready to use Azure and speakers:

```dotenv
VOICEFORGE_RUN_AZURE_TTS_INTERRUPTION_MANUAL=1
```

Missing values and `0` disable the harness. Set it back to `0` after use.
An environment-variable override alone does not enable this harness.
From the repository root in an interactive Windows PowerShell console:

```powershell
uv run python .\tests\tts\manual_azure_interruption.py
```

Use comfortable speaker volume. A long original paragraph starts playing.
As soon as speech is clearly audible, press Enter. A joinable polling console
thread calls `handle.interrupt()`; it never blocks indefinitely in `input()`.
Early Enter before device startup is ignored; repeated Enter is safe.

The harness prints the monotonic interrupt-request time, observed response-task
completion time, and their difference. This is software cancellation latency,
not measured physical speaker latency. It checks SDK stop/worker-shutdown stage
logs, successful device abort/close calls, and an inactive response handle.
Warnings, cleanup failures, timeouts, or failure to interrupt are not a pass.
If synthesis already completed before Enter, it reports playback interruption
but asks for a rerun with earlier Enter to exercise active synthesis cancellation.

After cleanup, listen for three seconds: no buffered speech should resume.
Then press **Y** only if audio stopped promptly and stayed silent, or **N** to
fail. No confirmation within 20 seconds is a failure. Physical audibility is
operator-confirmed, not inferred from task completion or a device API return.

The session is limited to 60 seconds with bounded cleanup attempts. A parent
process imposes a 100-second watchdog even if SDK/device teardown or Python's
executor shutdown blocks; forced child termination is a failure, not proof of
graceful cleanup. Ctrl+C attempts cleanup and exits without claiming a pass.
Only the harness-owned child may be terminated. No production code, legacy
playback, microphone monitoring, or barge-in behavior is changed.

## Module 11, Assignment 7, Step 2: independent text segmentation

`voiceforge.tts.text_segmenter.StreamingTextSegmenter` exposes
`segment(deltas: AsyncIterator[str]) -> AsyncIterator[str]`. It is independent
of Azure, playback, and the LLM client. It pulls input only when the consumer
requests another segment, creates no background tasks or queues, and maintains
separate state for each iterator. Starting a new iterator does not cancel
another; response-level supersession remains a later integration concern.

The segmenter emits sentences at `.`, `?`, or `!` followed by whitespace,
retaining consecutive punctuation and closing quotes/brackets. It waits for
lookahead when punctuation ends a delta, so token boundaries do not become
sentence boundaries. Short complete sentences such as `Yes. ` emit without
waiting for another sentence. A sentence without trailing whitespace may wait
for more input or normal completion. Common English abbreviations, single
initials, dotted initialisms, decimals, and ellipses are handled conservatively.
These are heuristics, not language-aware sentence analysis: an abbreviation
at a true sentence end may delay emission.

Settings are loaded from the project-root `.env`:

```dotenv
VOICEFORGE_TTS_TEXT_SEGMENT_TARGET_CHARS=160
VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS=512
```

Both must be positive integers, with target no larger than maximum. Constructor
overrides support deterministic tests. When no sentence boundary is available
at the target length, split at whitespace; an unbroken word can grow to the
hard buffer limit, then is split deterministically. Incoming deltas are
processed character by character, so splitting does not depend on delta size
and accumulated working text never exceeds the maximum.
The caller-supplied delta itself is already allocated and may be
larger. Leading/trailing whitespace is stripped from output segments; internal
text, punctuation, and word order are retained.

Normal input exhaustion flushes a nonblank tail once. Cancellation, source
errors, and early iterator closure discard unfinished text instead. The
segmenter owns the input iterator and awaits its `aclose()` when available;
callers closing early must also close the segment iterator. Cleanup failures
are logged and do not replace an existing error, cancellation, or early-close
signal. A cleanup error after otherwise normal exhaustion is propagated.
The segmenter does not impose a new timeout on arbitrary upstream `aclose()`;
later integration must supply cancellation-aware, bounded source cleanup.

Deterministic tests cover arbitrary delta boundaries, early emission before
input completion, punctuation/abbreviation rules, normal tails, oversized
inputs, minimum limits, invalid configuration, independent iterators, pull-only
reads, cancellation, early close, and source/cleanup errors. This step does
not yet deliver incremental LLM-to-TTS audio: the existing complete-response
path, audio contracts, orchestrator, player, and pipeline are unchanged.

## Module 11, Assignment 7, Step 3: incremental text to audio and playback

The existing complete-string APIs remain available. New entry points are:

```python
streamer.stream_text(
    deltas: AsyncIterator[str], *, segmenter: StreamingTextSegmenter | None = None
) -> AsyncIterator[AudioChunk]

await player.speak_text(
    deltas: AsyncIterator[str], *, segmenter: StreamingTextSegmenter | None = None
)
```

The streamer owns the input iterator, segments it with the existing segmenter,
and consumes one orchestrator synthesis stream fully before starting the next.
Audio chunks are concatenated into one response iterator. The player supplies
that iterator to one PCM playback session; segment boundaries do not reopen
the device or signal playback EOS. Metadata must remain consistent across all
segments. Empty text creates no device.

No text producer task or queue is added. Text reads pause while a segment is
being synthesized. The existing orchestrator producer and audio queues remain
unchanged; text segmentation does not provide bounded PCM backpressure. Device
silence between synthesis requests and separate-utterance prosody are possible.

Incremental responses carry an invalidation flag and their consuming task.
Starting another consumed incremental or non-empty complete response invalidates
the previous incremental response and requests cancellation of its consumer.
Checks after text reads, before synthesis, and before yielding audio reject
late output, even when a source swallows cancellation. Cancellation is
re-raised rather than allowing an aborted device to enter normal drain.
Identity-checked cleanup cannot unregister a newer incremental response.

Player cancel/interrupt/shutdown stops pending text reads, active synthesis,
and playback. For an external thread, track the task running `speak_text()`
with the existing caller-owned `StreamingInterruptionHandle`; it schedules task
cancellation on the owning loop. The task must remain owned and awaited by its
caller. Owned source, segment, and audio iterators close on completion, errors,
cancellation, and early closure; cleanup errors are logged without replacing
an original failure. Arbitrary cancellation-resistant upstream code that never
returns can still delay cleanup; existing SDK limitations also remain.

Deterministic integration tests hold text generation behind an event and prove
that the first sentence reaches actual fake-device output before release.
They then check exact sample order, sequential synthesis, a single output
device, natural drain, cancellation during text/synthesis/drain, external-thread
and repeated interruption, shutdown, supersession by incremental and complete
responses, late text/audio suppression, metadata validation, empty input, early
close, configuration/source/synthesis/cleanup errors, and task ownership.

This step does not use real OpenAI text streaming, modify `voice_pipeline.py`,
change legacy mode, introduce microphone barge-in, or run live Azure.

## Module 11, Assignment 7, Step 4: direct OpenAI text streaming

The direct voice pipeline now has a default-disabled incremental LLM path:

```dotenv
VOICEFORGE_TTS_OUTPUT_MODE=streaming
VOICEFORGE_LLM_TEXT_STREAMING=1
```

`VOICEFORGE_LLM_TEXT_STREAMING` is read explicitly from the project-root `.env`;
missing means `0`, and only `0` or `1` are accepted. With `0`, the existing
complete-response streaming flow remains in use. Legacy output remains the
legacy path regardless of this flag. No guarded/RAG/memory draft-streaming
interfaces are changed. This path is only for the existing direct LLM voice
request, which has no conversation-history input beyond its customer text.

`OpenAIResponseTextSource(client: AsyncOpenAI, model: str, instructions: str)`
exposes `stream(text: str) -> AsyncIterator[str]`. It uses the SDK's supported
`await client.responses.create(..., stream=True)` async event stream, not custom
HTTP/SSE parsing. It keeps the existing deployment, `VOICE_INSTRUCTIONS`,
customer input, API key, endpoint, and default Responses settings. It yields only
`response.output_text.delta` strings; reasoning, tool events, and output-text
snapshots are not spoken or duplicated. It requires `response.completed` with
completed status and nonblank output. Failed/incomplete/error events, missing
completion, and empty output raise `LLMStreamError`; transport failures propagate.
It does not retry/fall back after partial speech.

The new pipeline entry points are:

```python
await speak_incremental_response(
    customer_text: str,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
    client: AsyncOpenAI | None = None,
)

run_incremental_response(
    customer_text: str,
    *,
    interruption_handle: StreamingInterruptionHandle | None = None,
)
```

The async function owns a newly created client, but not an injected client.
The adapter always owns/closes its SDK stream. The synchronous wrapper refuses
to run inside an active asyncio loop. The existing `process_customer_request()`
selects this path before issuing any complete-response request when both settings
are enabled. It reuses the same player setup/shutdown helper and sequential
segment playback rather than implementing a second audio/cancellation stack.

One caller-owned interruption handle tracks the whole operation before the LLM
stream opens. Interruption/supersession cancels pending HTTP reads or synthesis,
discards unfinished text, closes the HTTP stream, aborts PCM playback, and closes
an owned client. Late events after swallowed cancellation are rejected. Original
errors/cancellation survive cleanup failures; cleanup-only failures remain visible.
Closing a client stream does not prove that remote model computation immediately
ceased. Existing SDK shutdown and PCM buffering limitations remain.

Stage logs report elapsed time for `llm_first_text`, `text_first_segment`,
`provider_first_chunk`, `playback_first_chunk`, LLM completion/end, response
completion/cancellation, and pipeline shutdown without logging deltas, prompts,
credentials, or audio payloads. Stage elapsed times use their own stage starts;
log timestamps establish ordering, not a physical-speaker latency measurement.

Deterministic tests inject fake SDK events and fake PCM devices into the real
pipeline components. They block remaining LLM generation after its first sentence,
assert actual fake-device output while the response is incomplete, then release
it and verify exact audio order and final-tail playback. Additional cases cover
SDK event models, event filtering, terminal failures, truncation, open/read
cancellation, external-thread/repeated interruption, cancellation-resistant late
events, A-to-B supersession, stream/client cleanup failures, caller-owned clients,
and legacy/complete-response mode regressions.

For manual live microphone-to-speaker verification, set the two settings above
in the project-root `.env`, keeping existing valid `AZURE_OPENAI_API_KEY`,
`AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_SPEECH_KEY`, and
`AZURE_SPEECH_REGION`. From the repository root:

```powershell
uv run python -m voiceforge.voice_pipeline
```

Speak a request and press Enter to finish the STT turn. The first speakable
segment should reach TTS/playback without waiting for LLM completion. Check
stage timestamp ordering; short answers may finish generation before playback
starts in a particular live run. Ctrl+C interrupts the operation; hosts may
also use the interruption handle. No microphone barge-in is added. Revert
`VOICEFORGE_LLM_TEXT_STREAMING=0` to return to complete-response behavior.
This live path still requires opt-in verification of the deployed model's
Responses streaming support; no live OpenAI/Azure calls were run during development.
# Assignment 8 engineering extension

See [the Assignment 8 audit, configuration and verification guide](module11-assignment8-tts-engineering.md)
for the second provider, normalization/pronunciation, safe SSML, alignment and
bounded buffering. Earlier assignment sections below describe their original
implementation milestones; Assignment 8 supersedes their unbounded-buffer
limitations without changing legacy output or guarded/RAG behavior.
