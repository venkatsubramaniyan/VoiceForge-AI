# Module 11, Assignment 8: TTS engineering

The [Assignment 9 benchmark, blinded listening and closure report](module11-closure.md)
tracks final acceptance and outstanding human/live evidence gates.

Assignment 9 still owns comparative evaluation and final closure. No paid calls
were made during this implementation. The second provider is **not live verified**.

## Audit before changes

Baseline rechecked offline: **571 passed, 10 skipped**.

| Requirement | Existing implementation | Existing test evidence | Audit status | Assignment 8 action |
|---|---|---|---|---|
| Two real providers | `azure_speech_adapter.py`; legacy/memory also use Azure | Azure adapter/live-gated tests | Missing second | Add OpenAI-compatible Speech adapter using installed SDK |
| Synthesis/streaming API | `TTSProvider.stream(str) -> AsyncIterator[AudioChunk]` | Contracts/orchestrator tests | Complete equivalent | Reuse; no redundant `synthesize`/`stream_audio` API |
| Audio normalization | Frozen, frame-validated PCM; Azure raw int16 mono, selectable rates | Contracts/format/playback tests | Partial | OpenAI raw 24 kHz int16 mono, byte reframing, shared format checks |
| Text normalization | No deterministic preprocessing layer | No corpus | Missing | Opt-in English locale rules and protected identifiers |
| Pronunciation/SSML | Configurable Azure voice, plain-text synthesis only | Voice/lifecycle tests | Missing | Trusted dictionary, portable spoken fallback, safely generated Azure SSML |
| Multilingual/code-switch | Voice selection, arbitrary Unicode text | No pronunciation corpus | Partial | Indian-name/transliteration/mixed-script fixtures, explicit capability limits |
| Early ordered audio | Pull-based segmenter, sequential synthesis, one player session | Incremental playback/LLM event-gated tests | Complete | Preserve; add source spans and protected phrase splitting |
| Alignment | First-stage timing logs only | Early-audio timing/order tests | Partial | Segment IDs, original character spans, PCM counts/times, callback start records; optional Azure boundaries |
| Cancellation | Owned streams, latest-wins, external-thread handle, SDK stop/device abort | Cancellation, late-producer and cleanup tests | Substantial | Preserve; cancel blocked text reads on device failure |
| Memory/backpressure | Bounded text; unbounded SDK queue, orchestrator queue, device bytearray | No bounded-audio proof | Missing | Bounded push bridge, awaited orchestrator queue, bounded playback byte buffer |
| Timeouts/failures | Bounded SDK stop and playback drain; no Azure synthesis deadline | Failure/drain/SDK tests | Partial | Provider deadlines, overflow/stall failure, shared reliability tests |
| Comparable evaluation | Azure-only live gates/harness | Existing Azure optional tests | Partial | Two-provider explicit live gate; evaluation remains Assignment 9 |

Audit source files:
[contracts](../src/voiceforge/tts/contracts.py),
[Azure](../src/voiceforge/tts/azure_speech_adapter.py),
[segmenter](../src/voiceforge/tts/text_segmenter.py),
[response streamer](../src/voiceforge/tts/response_streamer.py),
[orchestrator](../src/voiceforge/tts/stream_orchestrator.py),
[playback](../src/voiceforge/tts/playback.py),
[interruption](../src/voiceforge/tts/interruption.py),
[LLM source](../src/voiceforge/tts/llm_text_source.py),
[pipeline](../src/voiceforge/voice_pipeline.py).

## Provider decision and interfaces

The user approved OpenAI-compatible TTS, offline implementation only. The OpenAI
SDK was already installed; ElevenLabs would add a separate service integration.
An Azure **LLM** deployment does not establish speech deployment access.

- `OpenAISpeechTTSConfig.from_env()` reads speech-specific settings.
- `OpenAISpeechTTSProvider(config=None, client=None).stream(text)` uses the SDK
  streaming Speech response, not manual HTTP/SSE parsing.
- `create_tts_provider(*, azure_factory=AzureSpeechTTSProvider)` selects the
  streaming provider. Legacy output remains unchanged, Azure-only.
- Existing complete-string and incremental player APIs remain available.
- OpenAI input is limited to 4096 characters **after** normalization. Over-limit
  complete responses fail explicitly; they are not silently truncated.
- OpenAI returns raw 24 kHz, mono, signed int16 PCM. Arbitrary network byte splits
  are reframed, including a one-byte carry. An odd terminal byte or empty audio
  fails. SDK byte reads/output chunks are 4096 bytes.
- Azure retains its supported configurable raw int16 mono rates; its default is
  also 24 kHz. There is no unnecessary resampler or encoded-audio decoder.
  Playback rejects format changes within a response rather than pretending that
  incompatible formats have been normalized.
- Custom OpenAI base URLs must implement the compatible Speech endpoint,
  authentication and raw-PCM contract. A native Azure speech deployment is **not**
  made compatible merely by supplying its URL.

## Configuration

All new settings are read from project-root `.env`, without shell overrides.
No existing Azure STT/LLM credentials or settings need changing. Copy safe
placeholders from [the example](../.env.example); never commit credentials.

| Setting | Default | Meaning |
|---|---|---|
| `VOICEFORGE_TTS_PROVIDER` | `azure` | `azure` or `openai`, streaming output only |
| `VOICEFORGE_OPENAI_TTS_API_KEY` | empty | Separate authorized speech API credential |
| `VOICEFORGE_OPENAI_TTS_BASE_URL` | `https://api.openai.com/v1` | Compatible Speech API base URL |
| `VOICEFORGE_OPENAI_TTS_MODEL` | `gpt-4o-mini-tts` | Speech model or compatible deployment |
| `VOICEFORGE_OPENAI_TTS_VOICE` | `alloy` | Provider-supported voice |
| `VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS` | `60` | Provider synthesis deadline and OpenAI SDK request timeout |
| `VOICEFORGE_TTS_AUDIO_QUEUE_CHUNKS` | `8` | Orchestrator chunk capacity |
| `VOICEFORGE_TTS_AZURE_QUEUE_CHUNKS` | `64` | Azure callback bridge item capacity, including control/boundary events |
| `VOICEFORGE_TTS_PLAYBACK_BUFFER_BYTES` | `192000` | PCM byte buffer capacity, rounded down to complete frames |
| `VOICEFORGE_TTS_NORMALIZATION` | `0` | Opt into deterministic preprocessing |
| `VOICEFORGE_TTS_NORMALIZATION_LOCALE` | `en-IN` | `en-IN`, `en-US`, `en-GB`; not automatic language detection |
| `VOICEFORGE_TTS_DATE_ORDER` | `preserve` | `preserve`, `DMY` or `MDY` for slash dates |
| `VOICEFORGE_TTS_PRONUNCIATION_FILE` | empty | Trusted JSON dictionary, path relative to repository root or absolute |
| `VOICEFORGE_TTS_AZURE_SSML` | `0` | Safely generated Azure-only SSML |
| `VOICEFORGE_RUN_TTS_COMPARISON_LIVE` | `0` | Explicit opt-in paid smoke tests for both providers |

Streaming playback still requires `VOICEFORGE_TTS_OUTPUT_MODE=streaming`.
Direct incremental LLM text additionally requires `VOICEFORGE_LLM_TEXT_STREAMING=1`.
Guarded/RAG drafts and the legacy branch are not routed into this path.

## Normalization and pronunciation

`TextPreprocessor.normalize(text)` produces a **speech-only** string, without
rewriting conversation history or logging the transcript. A single substitution
pass does not reinterpret generated replacements. It runs once per synthesized
segment, at the orchestrator boundary; adapters do not normalize it a second time.
Azure SSML preparation uses the original segment and the same processor instead
of normalizing twice.

Rules include:

- INR/rupees, USD/dollars, GBP/pounds, EUR/euros and fractional units.
  `en-IN` also understands Indian grouping/lakh/crore.
- ISO dates; slash dates only with explicit date order. Invalid dates and
  unsupported/malformed currency grouping remain unchanged.
- Times, decimals, percentages, unambiguous short counts, common titles.
- Labelled account/policy/ticket/claim/code identifiers and mixed alphanumeric
  codes are spelled character by character, preserving every leading zero.
  `policy number AB-00123` becomes `policy number A B dash zero zero one two three`.
- `year 2026` is a year; `code 2026` is four individual digits. Unlabelled
  four-digit numbers and leading-zero numbers are conservatively preserved.
- Acronyms and names use explicit dictionary entries, not guesses about every
  uppercase word. Unknown words and non-Latin scripts pass through unchanged.

Fixture corpora:
[normalization cases](../tests/tts/fixtures/normalization.json),
[pronunciations](../tests/tts/fixtures/pronunciations.json).
The latter can be tried with:

```dotenv
VOICEFORGE_TTS_NORMALIZATION=1
VOICEFORGE_TTS_NORMALIZATION_LOCALE=en-IN
VOICEFORGE_TTS_DATE_ORDER=DMY
VOICEFORGE_TTS_PRONUNCIATION_FILE=tests\tts\fixtures\pronunciations.json
```

Entries contain `spoken` and optional trusted `ipa`. Azure SSML uses IPA when
enabled; OpenAI/plain Azure use the spoken fallback. The XML builder escapes all
user text and attributes, rejects invalid XML characters, and never accepts user
text as markup. Literal `<audio>` input is spoken text, not an external resource.

The sample name/transliteration spellings are engineering fixtures, **not**
speaker-validated pronunciations. Indian English does not guarantee Tamil,
Hindi or every Indian-name pronunciation. Configure a service-supported voice
for the intended language. There is no automatic voice switching, translation,
per-span language detector, or claim of OpenAI phoneme/SSML parity. Mixed-script
tests prove safe preservation, not acoustic pronunciation quality.

## Segmentation and alignment

`StreamingTextSegmenter.segment_spans(deltas)` yields
`TextSegment(text, start, end, hard_split)` while retaining `segment()` for string
callers. Offsets are half-open **original Unicode character** offsets, including
gaps for stripped whitespace; they are not UTF-8 byte offsets.

Input delta boundaries do not change output segmentation. Currency/identifier
phrases and configured multiword names are protected near the soft target.
The finite hard limit wins for oversized unbroken/protected text. Fragments of
such text bypass normalization rather than being misinterpreted as independent
numbers/codes. Pronunciation/prosody of identifiers longer than that hard limit
can still suffer; no finite buffer can indefinitely retain an arbitrary token.

Each incremental response has an opaque response ID and ordered segment IDs.
`AudioChunk.segment` contains frozen `SegmentAudioMetadata`:
`response_id`, `segment_id`, `text_start`, `text_end`, `tts_started_at`,
`first_pcm_at`, `sample_offset`.

Logs record:

- `stage=segment_end`: source span, synthesis-envelope start/end monotonic times,
  first delivered PCM time, total **frames per channel** (`sample_count`),
  duration and outcome.
- `stage=segment_enqueue`: first PCM for that segment enters the device buffer.
- `stage=segment_playback_start`: first PCM for that segment is copied into an
  output callback. The timestamp is captured in the callback; logging is deferred
  onto the event loop, not performed inside the real-time callback.
- Existing response-level stages and first-text/segment/PCM instrumentation remain.

These are local monotonic clocks, not network/remote generation completion or
physical speaker audibility measurements. Segment synthesis-envelope timing can
include downstream backpressure; Azure SDK/provider logs separately describe
service events. The OpenAI LLM `llm_complete` stage is client stream-consumption
completion, not proof of when remote computation finished.

Where Azure actually emits word boundaries, `stage=provider_word_boundary`
contains a structured `WordBoundary` log attribute with text offset/length and
audio offset converted from SDK 100-ns ticks. It includes a synthesis ID and,
for incremental playback, the response/segment correlation key. Word offsets
refer to **provider input after preprocessing/SSML**, not original transcript
coordinates. No reverse mapping or fabricated word-level alignment is claimed.
OpenAI provides segment-level alignment only.

## Reliability and ownership

- Orchestrator chunks are at most 16384 frame-aligned bytes (or one frame if
  a frame itself is larger), with awaited bounded queue insertion.
- Playback buffers at most the configured byte capacity. Large chunks are fed
  in pieces, and a stalled full buffer fails with the existing stall timeout.
- Azure's push callbacks cannot safely await an asyncio consumer. A bounded,
  lock-protected bridge coalesces event-loop wakeups; overflow **fails and stops**
  synthesis instead of blocking SDK callbacks or silently dropping audio.
  Each queued Azure PCM piece is at most 16384 bytes. SDK-internal buffering is
  outside the application's control.
- Provider deadlines include elapsed downstream pauses when the next item is
  requested; they are not implemented by leaving a cancellation timer active
  across a generator yield. Increase the root setting for intentionally long
  synthesis/slow playback.
- One small owned device-watch task is necessary to cancel a blocked upstream
  text/LLM read if the output callback fails. It is cancelled and awaited on
  every exit; there is no new background text producer or unbounded segment queue.
- Interruption retains whole-response ownership and invalidation. Old cleanup
  cannot stop a newer response; queued PCM is discarded on abort.
- Original stream errors/cancellation are preserved if iterator cleanup also
  fails. A cleanup-only failure is surfaced rather than returned as success.
- Normal completion signals EOS once and drains; it does not abort.
- Azure SDK stop/worker waits remain bounded best-effort operations. Python
  cannot forcibly terminate an SDK thread that ignores stop; late callbacks are
  fenced. OS audio teardown and remote cancellation are not hard real-time
  guarantees.

No transcript, credentials or raw audio are included in new default alignment
logs. Application buffers are bounded, but a caller-supplied enormous input
string/delta, an SDK response object, or an external log sink can already occupy
memory outside those buffer limits.

## Offline verification

Use the fake-provider/device suites, excluding paid markers even if a developer
has enabled live gates locally:

```powershell
uv run pytest tests\tts tests\memory -q -m "not azure_live and not tts_live"
uv run pytest -q -m "not azure_live and not tts_live"
```

Tests cover normalization fixtures/date ambiguity/IDs/SSML injection, arbitrary
delta splits/source spans/hard bounds, sequential many-segment output, exact
bounded-device output, callback overflow, stuck SDK start/completion races,
provider failures/timeouts/cleanup, cancellation and pending-text device failure.
Existing event-gated LLM/playback tests continue to prove audio reaches the fake
device before LLM completion, with no overlapping segment synthesis.

Final offline results:

- Focused TTS + memory: **374 passed, 5 paid live tests deselected**.
- Full regression: **652 passed, 7 skipped, 5 paid live tests deselected**.
- Baseline comparison: 81 additional passing offline cases; two new live cases.
- Pylance: no errors/warnings in changed production modules; unused callback
  parameter hints remain. Provider stream signature compatibility: 25 callers
  compatible.
- Python compile checks, changed-file whitespace checks (including untracked
  files), and `uv lock --check --offline` passed. No formatter/linter dependency
  was introduced; the project does not configure one.

The full run initially exposed a scheduling-dependent overflow test: its producer
could finish without overflowing when the consumer drained quickly. The fixture
now gates consumption until the finite callback burst finishes, proving overflow
deterministically rather than relying on thread scheduling.

## Changed files

| Files | Change |
|---|---|
| [openai_speech_adapter.py](../src/voiceforge/tts/openai_speech_adapter.py) | New real second provider |
| [provider_factory.py](../src/voiceforge/tts/provider_factory.py), [settings.py](../src/voiceforge/tts/settings.py) | Root configuration and provider selection |
| [text_preprocessor.py](../src/voiceforge/tts/text_preprocessor.py) | Locale rules, pronunciation fallback and XML-safe SSML |
| [callback_buffer.py](../src/voiceforge/tts/callback_buffer.py) | Bounded SDK push bridge |
| [contracts.py](../src/voiceforge/tts/contracts.py), [text_segmenter.py](../src/voiceforge/tts/text_segmenter.py) | Frozen alignment metadata and original text spans/protected cuts |
| [response_streamer.py](../src/voiceforge/tts/response_streamer.py), [stream_orchestrator.py](../src/voiceforge/tts/stream_orchestrator.py) | Segment timing, one-time preprocessing, bounded audio queue |
| [azure_speech_adapter.py](../src/voiceforge/tts/azure_speech_adapter.py) | Safe SSML, optional boundary events, bounded bridge and synthesis deadline |
| [playback.py](../src/voiceforge/tts/playback.py), [voice_pipeline.py](../src/voiceforge/voice_pipeline.py) | Bounded device buffering/alignment/device-error ownership; provider factory wiring |
| [test_openai_speech_adapter.py](../tests/tts/test_openai_speech_adapter.py), [test_provider_factory.py](../tests/tts/test_provider_factory.py) | Provider/config/lifecycle fakes |
| [test_text_preprocessor.py](../tests/tts/test_text_preprocessor.py), [normalization.json](../tests/tts/fixtures/normalization.json), [pronunciations.json](../tests/tts/fixtures/pronunciations.json) | Deterministic corpus, XML, locale, spans and hard bounds |
| [test_engineering_reliability.py](../tests/tts/test_engineering_reliability.py), [test_playback.py](../tests/tts/test_playback.py) | New reliability/alignment tests; update long-audio test for bounded buffering |
| [test_provider_comparison_live.py](../tests/tts/test_provider_comparison_live.py) | Explicitly gated optional two-provider smoke tests |
| [.env.example](../.env.example), [pyproject.toml](../pyproject.toml) | Safe configuration defaults; paid-test marker only, no dependency change |
| [module11-step1-tts.md](module11-step1-tts.md), this document | Cross-reference, audit and operating guide |

## Optional live verification (not executed)

An authorized speech endpoint/model/voice/key is needed for OpenAI. Until one is
available, this adapter cannot be live verified. Unit tests need no account.

After explicit approval, configure both providers and set in root `.env`:

```dotenv
VOICEFORGE_RUN_TTS_COMPARISON_LIVE=1
```

From repository root, this command makes **paid calls**, but opens no audio device
and saves no audio:

```powershell
uv run pytest tests\tts\test_provider_comparison_live.py -q
```

Individual provider selection:

```powershell
uv run pytest tests\tts\test_provider_comparison_live.py -q -k AzureSpeechTTSProvider
uv run pytest tests\tts\test_provider_comparison_live.py -q -k OpenAISpeechTTSProvider
```

Set `VOICEFORGE_RUN_TTS_COMPARISON_LIVE=0` afterward. Existing Azure live tests and
manual speaker-interruption harness keep their existing separate gates.

## Concepts and Assignment 9

- **Provider abstraction:** one validated PCM iterator permits different service
  transports without duplicating playback/cancellation.
- **Normalization:** explicit, deterministic speech forms, not identity/data
  changes; ambiguous identifiers must remain protected.
- **SSML:** generated escaped markup gives a capable provider pronunciation
  hints; a text fallback is not equivalent phoneme support.
- **Alignment:** source spans and sample/time evidence connect segments to
  playback; only real service events justify word-level metadata.
- **Cancellation:** the whole response owns reads, synthesis and playback;
  invalidation prevents cancellation-resistant old producers affecting successors.

Assignment 9 should validate actual OpenAI access, assess pronunciation with
native speakers, compare latency/prosody/cost/voice capabilities, tune buffering
and deadlines under real devices/networks, and evaluate word-event coordinate
mapping if needed. Independent Azure requests can still introduce inter-segment
gaps. This assignment does not implement microphone barge-in, native Azure
OpenAI TTS protocol support, new authentication, or guarded-draft streaming.
