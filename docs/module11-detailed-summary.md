# Module 11: TTS engineering, streaming and evaluation

## 1. Scope and current acceptance

Module 11 turns assistant text into interruptible speech and measures how that
speech behaves. Its objectives are to:

- Define a reusable provider contract rather than couple playback to one SDK.
- Start speaking useful text before a complete response is available.
- Preserve PCM integrity, segment order and ownership during cancellation.
- Improve spoken numbers, identifiers and names without rewriting stored text.
- Compare performance and listening quality using reproducible synthetic inputs.
- Report evidence honestly, including limitations and deferred comparisons.

The [closure report](module11-closure.md) is the detailed acceptance record.
Azure is the verified operational primary. An OpenAI-compatible adapter exists
and has deterministic tests, but its live performance/quality is not verified.
There is no automatic failover policy.

**This is not full original-roadmap acceptance.** Azure-only live benchmarking
and submitted subjective ratings exist. Transcription-based intelligibility
remains **NOT VERIFIED** because the entered transcripts are incorrect.
Second-provider live comparison, paired provider selection and provider cost
comparison are **DEFERRED / NOT VERIFIED**.

## 2. Architecture: from text to speaker

```text
Direct OpenAI Responses SDK stream
          |
          | response.output_text.delta only
          v
OpenAIResponseTextSource
          |
          v
StreamingTextSegmenter -> TextSegment(text, original start/end)
          |
          v
LLMResponseAudioStreamer
          | sequential segments, one response identity
          v
TTSStreamOrchestrator
          | normalize/pronounce once; optional safe Azure SSML
          v
TTSProvider.stream(text)
          | Azure Speech OR OpenAI-compatible Speech
          v
bounded AudioChunk queue
          |
          v
StreamingResponsePlayer -> PCMPlayback -> bounded PCM buffer
                                             |
                                             v
                                  sounddevice RawOutputStream
                                             |
                                             v
                                           speaker
```

`StreamingInterruptionHandle` owns the outer response task. Interrupting it
propagates through text generation, segmentation, provider synthesis and device
playback. It is an external cancellation mechanism, not microphone barge-in.

There are three distinct application paths:

1. **Legacy:** complete LLM answer followed by the existing Azure playback.
2. **Complete-response streaming:** a complete answer is obtained first, then its
   PCM synthesis/playback streams. Streaming audio alone does not stream the LLM.
3. **Incremental direct LLM:** text deltas become speakable segments while the
   client is still consuming the response stream.

The third path requires both `VOICEFORGE_TTS_OUTPUT_MODE=streaming` and
`VOICEFORGE_LLM_TEXT_STREAMING=1`. The incremental flag is default-disabled.
Guarded/RAG workflow drafts do not enter this unvalidated direct streaming path.

## 3. Provider protocol and immutable audio

[contracts.py](../src/voiceforge/tts/contracts.py) defines:

```python
class TTSProvider(Protocol):
    def stream(self, text: str) -> AsyncIterator[AudioChunk]:
        ...
```

A protocol describes behavior, not inheritance. Any adapter implementing this
method can participate. An extra `synthesize()` or `stream_audio()` method is not
needed: asynchronously iterating `stream()` already yields synthesis results.

`AudioChunk` is a frozen Pydantic model containing:

- Nonempty immutable `pcm_data: bytes`.
- Positive integer `sample_rate_hz` and `channel_count`.
- `sample_width_bytes`, default two, constrained from one to four.
- Optional frozen `SegmentAudioMetadata`.

Unknown fields and invalid metadata are rejected. The contract checks that each
payload contains complete frames. The concrete player currently accepts signed
16-bit PCM, a narrower format than the general chunk contract permits.

**PCM** means pulse-code modulation: raw sample values, not MP3 compression or a
WAV header. At 24,000 Hz, mono, two bytes per sample:

```text
frame width = channels x sample width = 1 x 2 = 2 bytes
one second = 24,000 frames = 48,000 bytes
4,800 bytes = 2,400 frames = 0.1 seconds
```

A three-byte payload is incomplete for that format and must fail rather than
shift every subsequent sample. A chunk is only a transport unit: it need not
correspond to a sentence or word.

## 4. The two adapters

### Azure Speech

[AzureSpeechTTSProvider](../src/voiceforge/tts/azure_speech_adapter.py) bridges
Azure SDK callbacks and asynchronous consumers. `AzureSpeechTTSConfig` reads
project-root configuration, validates credentials/settings and hides the key in
its dataclass representation.

The default voice is `en-IN-PrabhatNeural`; default output is raw 24 kHz mono
int16. Supported raw mono int16 rates are 8, 16, 22.05, 24, 44.1 and 48 kHz,
subject to SDK enum availability.

The adapter owns synthesis callbacks, a bounded push bridge, deadlines and
stop/cleanup behavior. Optional Azure word-boundary events are real SDK metadata,
not inferred word timing. `stream_prepared()` allows supported SSML preparation
without normalizing the same segment twice.

### OpenAI-compatible Speech

[OpenAISpeechTTSProvider](../src/voiceforge/tts/openai_speech_adapter.py) uses the
installed SDK's `audio.speech.with_streaming_response.create()` and raw PCM
response. It is a real adapter, not an offline fake.

- Raw output is 24 kHz mono signed int16.
- Network reads/output pieces are bounded to 4,096 bytes.
- A one-byte carry repairs arbitrary network boundaries; a final odd byte fails.
- Input is limited to 4,096 characters after preprocessing.
- Missing credentials, empty output, timeouts and failed requests fail explicitly.
- Owned clients/responses close on success, error and cancellation; an injected
  client remains caller-owned.

OpenAI was selected because its SDK was already installed and the user approved
an offline implementation. No ElevenLabs account was added. Existing Azure LLM
credentials do not establish access to a separate Speech endpoint.

The configured default model name is not a guarantee of current service access.
The closure report records a model-availability/deprecation concern; confirm an
authorized supported model before any future live comparison. Do not equate an
arbitrary Azure deployment URL with an OpenAI-compatible Speech endpoint.

`create_tts_provider()` selects `azure` or `openai` for streaming playback.
Azure stays the default; legacy output stays Azure.

## 5. Incremental generation and segmentation

[OpenAIResponseTextSource](../src/voiceforge/tts/llm_text_source.py) opens a
Responses stream with the existing model, instructions and input. It yields only
user-visible output-text deltas. Completion requires an actual successful
completion event and nonblank output. Failed/incomplete/error events or a stream
ending without completion fail explicitly. The source closes its SDK stream;
the outer caller owns the client lifecycle.

[StreamingTextSegmenter](../src/voiceforge/tts/text_segmenter.py) consumes deltas
pull-by-pull rather than prefetching an unbounded answer. It recognizes sentence
boundaries, abbreviations and safe whitespace cuts, with a default target of
160 characters and maximum buffer of 512.

Example:

```text
deltas: "Your policy " + "is active. " + "Please keep " + "the number ready."
segments: "Your policy is active." then "Please keep the number ready."
```

The final tail flushes only after normal exhaustion, not after failure or
interruption. Protected currency/ID/name spans reduce unsafe splitting. Hard
splits preserve bounded memory; fragments of an oversized token bypass
normalization rather than reinterpret incomplete identifiers.

`LLMResponseAudioStreamer.stream_text()` synthesizes segments sequentially and
attaches original source spans and sample offsets. `stream_response()` retains
the complete-string interface. `StreamingResponsePlayer.speak_text()` maintains
one response-level playback lifecycle across all segments.

## 6. Normalization, pronunciation, SSML and languages

[TextPreprocessor](../src/voiceforge/tts/text_preprocessor.py) transforms only
the speech input. It does not change conversation history or authoritative IDs.
Normalization is opt-in and explicit about locale and date order.

Examples:

| Input | Speech intent |
|---|---|
| INR 1,250.50 | one thousand two hundred fifty rupees and fifty paise |
| policy number AB-00123 | spell letters/digits, preserving both leading zeros |
| year 2026 | a year/count expression |
| code 2026 | two zero two six |
| 03/04/2026 | preserve unless DMY or MDY is explicitly configured |

Supported rules include currency, decimals, percentages, times, validated dates,
labelled IDs, mixed alphanumeric codes and common titles. Conservative handling
is safer than guessing what an ambiguous number means.

`Pronunciation(spoken, ipa)` entries provide trusted overrides. A portable
spoken-text fallback works across providers; Azure can optionally use safely
generated SSML and IPA phonemes. XML text/attributes are escaped. User text is
never executed as raw SSML. The OpenAI adapter does not pretend to support Azure
SSML/phoneme semantics.

Synthetic fixtures cover Indian names, acronyms, insurance terms, IDs and
mixed-script/code-switch strings. Rules currently support explicit English
locales `en-IN`, `en-US` and `en-GB`; they are not automatic language detection,
translation or universal pronunciation support. An Indian English voice is not
proof of correct pronunciation for every Indian language or unusual name.

## 7. Cancellation, backpressure and cleanup

Cancellation means invalidating an operation and releasing what it owns, not
merely hiding a progress message.

- `StreamingInterruptionHandle.track()` binds an owned task to its event loop.
  `interrupt()` can schedule cancellation safely from another thread.
- Latest-request-wins state ensures response A cannot enqueue/play stale content
  after response B supersedes it.
- The orchestrator owns producer tasks, a state lock, cancellation deadlines and
  a bounded chunk queue.
- `CallbackBuffer` handles the push SDK with a bounded deque and thread-safe wake
  notification. Overflow becomes an explicit terminal failure, not silent loss.
- `PCMPlayback` uses a bounded byte buffer, callback consumption, a device-watch
  task and stall/drain deadlines. Format changes within a response fail.
- Provider/source iterators, owned clients, tasks and devices are closed; cleanup
  failures are surfaced without replacing the original failure unnecessarily.

Default capacities are eight orchestrator chunks, 64 Azure bridge items and
192,000 playback bytes. More buffering can smooth delivery but increases
memory/queued work; lower buffering exposes slow consumers sooner.

Normal completion drains output. Interruption aborts active playback promptly.
The system does not automatically retry every partial failure: audio may already
have been heard, so indiscriminate retries can repeat speech.

## 8. Text/audio alignment and timing

`SegmentAudioMetadata` contains response ID, segment ID, original Unicode
character start/end, synthesis start, first PCM time and chunk sample offset.
It describes which source span produced which PCM frames.

Segment logs add synthesis end, sample counts and duration. Playback records
enqueue and callback-start information. Azure word events use provider-input
coordinates, potentially after preprocessing; they are not fabricated exact
word alignments to the original LLM text.

**Request-level** timings measure from one response start. **Segment-level**
timings measure each synthesis operation. Confusing the two makes later segments
look artificially slow or incorrectly fast.

Production alignment uses `time.monotonic`; the observed Windows resolution was
15.625 ms. Benchmark request timing uses higher-resolution `time.perf_counter`.
Do not interpret differences smaller than the applicable clock resolution.

## 9. Objective evaluation methodology

[benchmark.py](../evaluations/tts/benchmark.py) uses a versioned 12-sample
synthetic corpus and pronunciation fixture hashes. It saves machine-readable
JSON, a Markdown report and PCM WAVs. Default runs use fake providers/devices,
not cloud services or a physical speaker.

Live operation requires explicit consent flags and `--live`. Provider/mode
selection supports the Azure-only minimum without constructing OpenAI TTS.
The optional live LLM source has its own extra-paid setting; default benchmark
text is fixed-script replay, not real LLM generation.

| Metric | Meaning and caution |
|---|---|
| TTFA | Request to first provider PCM delivered to caller; not first network byte |
| First playable PCM | Validated PCM ready for the playback pipeline |
| Device start | Output device `start()` return, not acoustic speech onset |
| Approximate audible contribution | Callback + device latency + signal threshold offset; not microphone measured |
| Synthesis time | Provider stream envelopes, including backpressure |
| RTF | Synthesis time divided by PCM duration; below one means faster than audio duration |
| PCM integrity | Frames, bytes, format, SHA256, RMS/peak and clipped sample count |
| Underruns | Application-counted missing-buffer frames/callbacks before EOS |
| Alignment | Original nonblank text and PCM frame coverage, contiguous offsets |
| Cleanup | Source/device closure, error types and cleanup duration |

For example, four seconds of synthesis producing ten seconds of audio gives
RTF 0.4. This says nothing by itself about voice quality or first-audio delay.

Pricing estimates require dated, applicable rates and units. Measured audio
duration is not an invoice or necessarily billable token usage. Applicable
paired-provider costs remain unverified. SDK-internal retries are not counted.

Repeated-run statistics are grouped by the same provider/sample/mode; P95 is
withheld below 20 completed repetitions. The three live samples have one run
each and support descriptive evidence, not stable latency distributions.

## 10. Verified Azure live results

The user executed a live run identified locally as
`20261110T184343901887Z-live`, using `en-IN-PrabhatNeural`, incremental mode,
24 kHz mono int16 and fixed-script replay.

| Sample | TTFA (s) | RTF | Audio (s) | Synthesis (s) | Device start (s) | Playback complete (s) |
|---|---:|---:|---:|---:|---:|---:|
| conversation | 0.760 | 0.392 | 8.863 | 3.478 | 0.780 | 10.079 |
| amounts | 0.612 | 0.485 | 14.025 | 6.800 | 0.627 | 15.105 |
| names-acronyms | 0.654 | 0.436 | 9.825 | 4.279 | 0.669 | 10.929 |

All three completed; saved WAV hashes and byte counts matched their JSON.
PCM was frame-aligned with zero clipped samples. Queued and consumed bytes
matched, and source/device cleanup completed without recorded cleanup errors.
There were zero application-counted underruns, but one device-status callback
per run. This must not be summarized as proof of flawless hardware playback.

Five segments had contiguous sample offsets and 1.0 frame/nonblank-source
coverage. Between-segment delivery waits were approximately 0.550 s for the
conversation and 2.448 s for amounts; these are not measured acoustic gaps.
Real Azure word-boundary events were captured.

Earlier user-verified incremental LLM playback recorded first text around
5.28 s, speaker-device start around 6.60 s and client LLM completion around
7.82 s, with three segments and clean completion. Speech started before client
stream consumption completed. This does **not** prove the remote model was
still generating, and device start is not microphone-measured acoustic onset.

## 11. Listening quality and the transcription lesson

[listening.py](../evaluations/tts/listening.py) provides local WAV preparation,
scoring and aggregation. Paired mode randomizes anonymized A/B presentations and
stores identities privately. Azure-only mode supports one provider; it is
explicitly not a blinded provider comparison.

Prepared clips are RMS matched toward -23 dBFS with a -1 dBFS peak ceiling.
Gain and peak limitations are recorded privately. Objective recordings remain
unaltered. WAV playback is synchronous on Windows: `winsound.PlaySound` uses
`SND_FILENAME` without `SND_ASYNC`; the nonexistent `SND_SYNC` flag was removed.

The six 1-5 MOS-style dimensions are:

1. Naturalness: does it sound human rather than mechanical?
2. Intelligibility: can the words be understood?
3. Pronunciation: are names, terms and numbers spoken correctly?
4. Prosody: are rhythm, emphasis and intonation appropriate?
5. Consistency: does the voice remain stable?
6. Glitches: higher means fewer perceived interruptions/artifacts.

One listener submitted 5/5 on every dimension for all three samples. Means and
medians are five with three ratings per dimension. This is a tiny descriptive
result, not a population MOS estimate or proof of perfect pronunciation.

WER and CER compare human-entered words/characters with reference speech text
using normalized edit distance. For a reference "your policy is active", typing
"your policy active" produces one deletion out of four words: WER 0.25.

In the saved evaluation, every transcription field contains **`"10"`**, not
spoken words. Across the three samples, 81/81 word edits and 384/384 character
edits correctly produce **WER=1.0 and CER=1.0**. Transcriptions are neither absent
nor blank; they are incorrect entries. This does not independently show that
Azure speech was unintelligible. Numeric error annotations also cannot be
interpreted as meaningful descriptions of pronunciation or clipping.

The [closure report](module11-closure.md) contains a local-only archive/re-entry
command. It preserves ratings, WAVs and old aggregates while allowing the same
listener to enter genuine heard words without paid synthesis. No correction
was fabricated or executed during verification. Prior target exposure limits
blinding, and phonetic name-reference spellings can legitimately differ from
ordinary orthography even after corrected transcription.

## 12. Key files and responsibilities

```text
src/voiceforge/
  voice_pipeline.py                 branch selection and client/task ownership
  tts/
    contracts.py                    protocol, immutable PCM and segment metadata
    azure_speech_adapter.py         Azure callback/stream lifecycle
    openai_speech_adapter.py        compatible SDK streaming and PCM reframing
    provider_factory.py             explicit provider selection
    settings.py                     shared root-.env validation
    callback_buffer.py              bounded thread-to-async push bridge
    llm_text_source.py              validated Responses text-delta extraction
    text_segmenter.py               bounded pull-based segmentation/spans
    text_preprocessor.py            speech normalization and safe SSML
    stream_orchestrator.py          provider task/queue ownership
    response_streamer.py            sequential response segments/alignment
    playback.py                     PCM device session and response player
    interruption.py                 external thread-safe response cancellation
evaluations/tts/
  corpus.v1.json / corpus.py         synthetic scripts, expectations and hashes
  benchmark.py / metrics.py          timed recording, integrity and reports
  llm_source.py                      opt-in extra-paid LLM benchmark source
  pricing.v1.json                    sourced pricing assumptions/blockers
  listening.py                       prepare, score, aggregate
tests/tts/
  fixtures/                         synthetic normalization/pronunciation corpus
  test_*.py                         deterministic and explicitly gated live tests
  manual_azure_interruption.py       opt-in actual-device interruption harness
docs/
  module11-step1-tts.md
  module11-assignment8-tts-engineering.md
  module11-closure.md
  module11-detailed-summary.md
```

The public corpus contains synthetic examples, not customer data. Generated
`evaluations/tts/runs/`, private mappings, score/transcription files, recordings,
root `.env` and credentials are excluded from Git. Public documentation contains
verified aggregate evidence, not private listener records.

## 13. Configuration and safe operation

Safe placeholders and defaults are in [`.env.example`](../.env.example).
Never publish the real root `.env`. Main setting families are:

- Modes/provider: `VOICEFORGE_TTS_OUTPUT_MODE`, `VOICEFORGE_LLM_TEXT_STREAMING`,
  `VOICEFORGE_TTS_PROVIDER`.
- Azure: `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION`, `VOICEFORGE_TTS_VOICE`,
  `VOICEFORGE_TTS_OUTPUT_FORMAT`.
- Speech-compatible endpoint: `VOICEFORGE_OPENAI_TTS_API_KEY`,
  `VOICEFORGE_OPENAI_TTS_BASE_URL`, `VOICEFORGE_OPENAI_TTS_MODEL`,
  `VOICEFORGE_OPENAI_TTS_VOICE`.
- Text: `VOICEFORGE_TTS_NORMALIZATION`, `VOICEFORGE_TTS_NORMALIZATION_LOCALE`,
  `VOICEFORGE_TTS_DATE_ORDER`, `VOICEFORGE_TTS_PRONUNCIATION_FILE`,
  `VOICEFORGE_TTS_AZURE_SSML`, segment target/buffer limits.
- Reliability: provider/cancellation/stall/drain timeouts and bounded queue/byte
  capacities listed in the closure report.
- Evaluation: benchmark live/playback/LLM consent, sample selection, seed,
  repetitions and pricing file; independent live-test/manual-interruption gates.

Most new components read project-root `.env` directly. The existing top-level
pipeline still uses `load_dotenv`/`os.getenv` for output mode and Azure LLM
settings, so an already-set shell environment can affect those legacy readers.
The incremental-text flag itself is read directly from the root file. Check
effective nonsecret modes when diagnosing path selection; do not dump settings
dictionaries because they may contain credentials.

## 14. Tests and validation history

| Check | Verified result |
|---|---|
| Earlier full offline run | 731 passed, 7 skipped, 5 paid tests deselected |
| Windows playback fix focused run | 80 passed |
| Transcription/evidence verification focused run | 81 passed |
| Final handoff full offline run | 733 passed, 7 skipped, 5 paid tests deselected |

Run the full offline regression from the repository root:

```powershell
uv run pytest -q -m "not azure_live and not tts_live"
```

Focused evaluation checks:

```powershell
uv run pytest tests\tts\test_listening_evaluation.py tests\tts\test_tts_benchmark.py -q
```

Coverage includes contracts, empty/invalid/partial PCM, provider errors/timeouts,
SDK cleanup, segmentation order/tails, normalization/SSML escaping, first audio
before fake LLM completion, interruption, supersession/late events, bounded
buffers, slow consumers, device failures, live gates and immutable scoring.
Fakes do not establish real provider quality. Paid tests require deliberate
approval and credentials; the commands above do not run them.

## 15. Lessons and trade-offs

- **Streaming is end-to-end:** streaming PCM after waiting for complete LLM text
  is not incremental LLM speech. Distinguish the three branches.
- **Earlier speech versus prosody:** shorter segments reduce first-audio delay
  but can introduce unnatural pauses or lose sentence-level context.
- **Ownership beats global cleanup:** cancellation must stop the old response,
  not accidentally terminate its replacement.
- **Bounded buffers fail visibly:** overload must not silently discard samples
  or accumulate unlimited data.
- **Identifiers are not ordinary numbers:** leading zeros and ambiguous dates
  carry meaning. Conservative preservation is preferable to a fluent mistake.
- **Portable versus rich speech control:** spoken-text fallback is reusable;
  Azure SSML/phonemes provide controls not established on the second provider.
- **Measurement needs definitions:** device start, PCM arrival, actual acoustic
  onset, model generation and client completion are different events.
- **A high rating is not a transcript:** separate numeric ratings, heard words
  and error descriptions. Correct calculations cannot repair incorrect inputs.
- **Private evidence need not be public artifacts:** keep reusable harnesses and
  aggregate facts in Git; keep recordings and raw listener records local.

## 16. Deferred work and Module 12/13 integration readiness

Ready-to-reuse boundaries are `AsyncIterator[str]` input,
`TTSProvider.stream()` output, immutable `AudioChunk`, original text spans,
response-level interruption and deterministic offline tests. Future Module
12/13 integration can consume these without inventing another playback stack.
This is interface readiness, not proof that those future modules are complete.

Before extending the system:

1. Enter genuine transcriptions for the existing WAVs; retain correction
   provenance, do not overwrite history or tune metrics to force acceptance.
2. Clarify error annotations and assess phonetic-reference limitations.
3. Run an authorized second-provider comparison with a currently supported
   model, equivalent scripts/format and genuine listeners.
4. Obtain applicable dated pricing, quotas and privacy/data-processing review
   before selecting a verified fallback or automatic failover behavior.
5. Repeat latency measurements and assess long-response continuity/device status
   signals; one run per script is not reliability qualification.
6. Expand language-competent listening for code-switch and unusual-name cases.
7. Preserve policy validation before any future guarded/RAG response is spoken.
   Do not route unvalidated drafts into the direct-LLM streaming path.
8. Treat microphone barge-in, transport integration and acoustic onset
   measurement as separate future work requiring their own validation.

Azure remains the practical primary based on working integration and local
evidence. No claim is made that every original Module 11 criterion has passed.
