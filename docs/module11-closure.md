# Module 11: reproducible TTS evaluation and acceptance

## Azure-primary minimum closure (current requested scope)

Offline regression rechecked for this scope: **729 passed, 7 skipped, 5 paid
tests deselected** before changes. After the approved evaluation-only extensions,
focused evaluation tests: **79 passed**; full offline regression:
**731 passed, 7 skipped, 5 paid tests deselected**. Subsequently the user ran
the Azure-only live benchmark and local listening workflow; saved evidence was
inspected below. No paid calls were executed during this verification.
Verification rerun: **81 focused offline tests passed**, including a regression
for `"10"` transcripts and archive/re-entry preserving ratings and old aggregates.
Only this report and the existing listening test file changed in this verification.
Final handoff validation subsequently reran the full offline suite:
**733 passed, 7 skipped, 5 paid tests deselected**. The previously reported
731/7/5 full run and 80/81 focused runs remain historical evidence, not the
latest full-suite count. The handoff adds a revision guide,
[Module 11 detailed summary](module11-detailed-summary.md), and excludes all
generated TTS run directories from Git; private recordings and score records
remain local.
The historical Azure incremental playback evidence below remains valid:
first text ~5.28 s, device start ~6.60 s, client completion ~7.82 s, three
segments and clean completion. Device start is not measured acoustic onset.

Approved minimum corpus: `conversation` (short conversational answer), `amounts`
(currency/decimal/percentage coverage), and `names-acronyms` (Indian names).
These are three unchanged existing synthetic samples. Dates and insurance IDs
are separate corpus samples and are not covered by this three-clip selection.

| Minimum-scope evidence | Current status |
|---|---|
| Azure-primary implementation and offline regression | PASS |
| Controlled Azure-only three-clip live measurements | PASS — three saved completed runs, WAV integrity verified |
| Listener naturalness/intelligibility/pronunciation ratings | RECORDED — 5/5, three clips, one listener; descriptive only |
| Transcription-based intelligibility | BLOCKED — all three saved responses are `"10"`, not speech transcripts |
| Second-provider live comparison | DEFERRED / NOT VERIFIED |
| Paired provider selection | DEFERRED / NOT VERIFIED |
| Provider cost comparison | DEFERRED / NOT VERIFIED |

### Verified Azure-only evidence

Source: local `evaluations/tts/runs/20261110T184343901887Z-live/results.json`,
its `report.md` and `listening/` bundle. These generated/private outputs are
intentionally ignored and not published to GitHub; the verified numeric
summary here is the public handoff evidence.
Provider: Azure `en-IN-PrabhatNeural`; incremental fixed-script replay, one run
per script, not a live LLM source. Times below are seconds from the monotonic
request origin; synthesis is the sum of stream envelopes including backpressure.

| Sample | TTFA (delivered PCM) | First playable PCM | Device start | Synthesis | Audio duration | RTF | Playback complete |
|---|---:|---:|---:|---:|---:|---:|---:|
| conversation | 0.760 | 0.760 | 0.780 | 3.478 | 8.863 | 0.392 | 10.079 |
| amounts | 0.612 | 0.612 | 0.627 | 6.800 | 14.025 | 0.485 | 15.105 |
| names-acronyms | 0.654 | 0.654 | 0.669 | 4.279 | 9.825 | 0.436 | 10.929 |

All three completed with 24 kHz mono signed int16, frame-aligned PCM, zero
clipped samples, and saved WAV byte counts/SHA256 matching the JSON. Delivered
chunks: 42/62/36 respectively; bytes enqueued and consumed matched
425400/673200/471600. Source and device closed, with no cleanup error types.
Each run recorded zero application-counted underrun callbacks/frames, but **one
device-status callback**: this is not evidence of universally glitch-free
hardware playback. Complete-frame transport loss/duplication remains unknown.

All five segments had contiguous sample offsets; audio-frame and nonblank-source
alignment coverage were 1.0. Segment-to-first-PCM: conversation 0.750/0.547 s,
amounts 0.625/0.484 s, names 0.641 s. Recorded delivery waits were 0.550 s and
2.448 s between conversation/amount segments respectively, not measured acoustic
silence. Real Azure word-boundary events were present (21/35/33).
Production segment timestamps have 15.625 ms clock resolution on this machine;
request metrics use the higher-resolution monotonic performance clock.
Device start is not microphone-measured acoustic onset. One run per script
does not support P95 or repeatability claims.

The saved aggregate
`aggregate-9d89673a79ab4e9297b292cea13533cd.json` has three samples, one listener,
and mean/median 5 for all six dimensions (naturalness, intelligibility,
pronunciation, prosody, consistency, glitches). These are submitted subjective
ratings, not a population MOS estimate or independent evidence of perfect
pronunciation. Error annotation fields contain mostly `"5"` (one `"55"`) or
blanks, not usable descriptions of errors; no inference of zero errors is made.

**Transcription diagnosis:** all three `*.transcription.json` records exist and
each `response` is exactly `"10"`: neither missing nor blank, but incorrect
relative to the full spoken-script references. The free-transcription prompt
requires heard words, not a numeric rating. The edit-distance implementation is
working: 81/81 word edits and 384/384 character edits give WER=1.0 and CER=1.0.
These results cannot establish actual speech intelligibility because no usable
human transcripts were entered. Metrics and original records were not changed.
The names reference uses phonetic preprocessing, so ordinary name spellings can
also differ legitimately from that reference; document this limitation when
interpreting corrected WER/CER.

### Smallest local transcription correction (no synthesis)

The scorer intentionally skips existing records. In a session with no scorer
running, the command below archives only the three incorrect transcription
records and completion marker, preserves ratings/registration/WAVs and the
original aggregate, then replays the same clips for genuine transcription.
Enter what you actually hear, not ratings or copied reference text. The same
listener remains one listener; this is a correction, not a new independent
evaluation. Prior target exposure means it is not a fresh blinded trial.

```powershell
Set-Location 'C:\Users\LENOVO\Desktop\VoiceAgent'
$bundle = '.\evaluations\tts\runs\20261110T184343901887Z-live\listening'
$scores = Join-Path $bundle 'scores\listener01'
$files = @('trial0001_A.transcription.json', 'trial0002_A.transcription.json', 'trial0003_A.transcription.json', 'completion.json')
foreach ($name in $files) { if (-not (Test-Path -LiteralPath (Join-Path $scores $name))) { throw "Missing score record: $name" } }
$backup = Join-Path $bundle ('private\transcription-correction-' + (Get-Date -Format 'yyyyMMddTHHmmssfff'))
New-Item -ItemType Directory -Path $backup -ErrorAction Stop | Out-Null
foreach ($name in $files) { Move-Item -LiteralPath (Join-Path $scores $name) -Destination $backup -ErrorAction Stop }
uv run python -m evaluations.tts.listening score $bundle --listener listener01 --play
if ($LASTEXITCODE -eq 0) { uv run python -m evaluations.tts.listening aggregate $bundle }
```

This correction has **not** been executed against live records. The new
aggregate will be a separate immutable snapshot; the original is retained.
Structured error annotations may be clarified separately by the listener;
their current values are preserved rather than interpreted as text reports.

Inspection found the original benchmark required both providers/both modes and
listening required pairs. Approved small extensions now support explicit
`--provider azure --mode incremental --samples ...` and listening
`prepare --azure-only`. Defaults retain paired evaluation. No OpenAI TTS client
is constructed in Azure-only mode. Single-provider listening is explicitly
**not a blinded provider comparison**; it uses the same local rubric, RMS-matched
clips, transcription, error annotations and aggregate storage.

Changed for this scope: `evaluations/tts/benchmark.py`,
`evaluations/tts/listening.py`, their two existing test files,
`.env.example` (usage comments), and this report. No production code was changed.

### Original controlled live handoff (user subsequently executed)

In root `.env`, retain existing Azure Speech credentials/voice and set:

```dotenv
VOICEFORGE_RUN_TTS_BENCHMARK_LIVE=1
VOICEFORGE_TTS_BENCHMARK_PLAYBACK=1
VOICEFORGE_TTS_BENCHMARK_REPETITIONS=1
VOICEFORGE_TTS_BENCHMARK_LLM=0
```

Then, only after approving paid Azure synthesis, run from the repository root:

```powershell
uv run python -m evaluations.tts.benchmark --live --provider azure --mode incremental --samples conversation,amounts,names-acronyms
```

This makes three response-level runs (each may synthesize multiple segments),
opens the default speaker, and saves genuine measurements, WAVs, `results.json`
and `report.md` under the printed timestamped `evaluations\tts\runs\*-live`
directory. It does not call an LLM or require an OpenAI TTS deployment.
One repetition supports descriptive timings, not a latency distribution.
Review the live JSON/report for failures before listening. Capture TTFA, synthesis
wall time, duration/RTF, PCM integrity, device and segment timings there;
verified values from the user's run are recorded above. Device start is not
acoustic onset. Do not rerun synthesis merely to correct listening transcripts.

Immediately after that successful run, prepare its three clips and enter real
ratings (the latest live run is selected):

```powershell
$run = Get-ChildItem .\evaluations\tts\runs -Directory -Filter '*-live' | Sort-Object Name -Descending | Select-Object -First 1; if (-not $run) { throw 'No live run exists' }; uv run python -m evaluations.tts.listening prepare $run.FullName --azure-only; if ($LASTEXITCODE -eq 0) { uv run python -m evaluations.tts.listening score (Join-Path $run.FullName 'listening') --listener listener01 --play }
```

Enter honest 1-5 scores for all six existing rubric dimensions (including
naturalness, intelligibility and pronunciation), free transcriptions and error
annotations. After completing scoring, in the same PowerShell session:

```powershell
uv run python -m evaluations.tts.listening aggregate (Join-Path $run.FullName 'listening')
```

The aggregate is saved under the bundle's `private` directory. Do not invent
scores. Restore `VOICEFORGE_RUN_TTS_BENCHMARK_LIVE=0` and
`VOICEFORGE_TTS_BENCHMARK_PLAYBACK=0` afterward. Offline regression command:

```powershell
uv run pytest -q -m "not azure_live and not tts_live"
```

Minimum closure is not complete yet. The broader original-roadmap acceptance
matrix below is retained for traceability, not asserted to have passed.

**Status: minimum Azure-primary closure BLOCKED pending genuine transcription
correction; Azure live benchmark and submitted subjective ratings are recorded.
Broader roadmap acceptance is not complete; second-provider live comparison,
paired provider selection and provider cost comparison are DEFERRED / NOT VERIFIED.**

No paid calls, human scores, customer recordings, commits or pushes were made
for Assignment 9. Do not interpret fake-device timings as cloud performance.

## Authoritative requirements and audit

The user supplied the authoritative **VoiceForge AI Master Roadmap v4.1,
Module 11 — TTS Engineering and Evaluation** in the Assignment 9 conversation.
Its acceptance requirements are:

- Two TTS provider adapters; normalization of numbers, dates, currency and names;
  multilingual/code-switch pronunciation; chunk/text alignment and incremental
  TTS; listening evaluation.
- Evidence for TTFA, intelligibility, pronunciation, MOS-style ratings, text/audio
  alignment and provider cost comparison.
- Preserved enterprise requirements: streaming synthesis/playback timing, SSML
  where supported, pronunciation fixtures, blinded tests, first audible speech
  contribution and reliable incremental TTS.

The supplied text is the authoritative source; absence of a local PDF is **not**
a blocker. Original estimated effort was 40–50 self-paced hours, not an
acceptance measurement.

Assignment 8 was rechecked against actual code/tests rather than assumed complete:
baseline **652 passed, 7 skipped, 5 paid live tests deselected**. Its unresolved
second-provider live verification and pronunciation-quality limits remain.
See [Assignment 8](module11-assignment8-tts-engineering.md).

### Evaluation inventory before Assignment 9

| Asset | Actual implementation/evidence | Gap |
|---|---|---|
| Providers | [Azure](../src/voiceforge/tts/azure_speech_adapter.py), [OpenAI-compatible](../src/voiceforge/tts/openai_speech_adapter.py) | OpenAI access/live comparison unverified |
| PCM contract | [contracts](../src/voiceforge/tts/contracts.py), frame-validation tests | No transport sequence/checksum; silent whole-frame loss cannot be inferred |
| Normalization/pronunciation | [preprocessor](../src/voiceforge/tts/text_preprocessor.py), [fixtures](../tests/tts/fixtures/) | Deterministic forms, not human acoustic ratings |
| Incremental delivery | [segmenter](../src/voiceforge/tts/text_segmenter.py), [streamer](../src/voiceforge/tts/response_streamer.py), [orchestrator](../src/voiceforge/tts/stream_orchestrator.py) | No reproducible comparative benchmark |
| Playback/timing | [playback](../src/voiceforge/tts/playback.py), first PCM/device/callback/segment logs | No stored timing distributions, loudness-matched A/B workflow |
| LLM streaming | [Responses source](../src/voiceforge/tts/llm_text_source.py), [pipeline](../src/voiceforge/voice_pipeline.py) | Existing client-consumption timing, not remote compute timing |
| Reliability | [incremental playback tests](../tests/tts/test_incremental_playback.py), [engineering tests](../tests/tts/test_engineering_reliability.py), provider/player tests | Live cross-provider failure/latency evidence missing |
| Existing evaluation scripts | [evaluation runner](../evaluations/runner/automated_evaluation_runner.py) and STT metrics | STT-oriented; not repurposed as TTS scores |
| Recordings | Existing root WAVs/STT audio folders, Azure manual harness | Provenance not established for a blinded TTS comparison; not reused |
| Listening/cost evidence | None found for paired TTS providers | New workflow required; user participation still mandatory |

## Architecture

```mermaid
flowchart LR
    L[LLM text deltas or fixed script replay] --> S[Bounded segmenter and original spans]
    S --> N[Normalization and pronunciation]
    N --> P[Azure or OpenAI-compatible provider]
    P --> Q[Bounded frame-aligned PCM queue]
    Q --> D[One PCM playback device session]
    P --> M[Provider timing and PCM capture]
    Q --> M
    D --> M
    M --> R[JSON and Markdown objective report]
    M --> W[Provider PCM WAVs]
    W --> B[Seeded blinded RMS-matched copies]
    B --> H[Human transcription and ratings]
    H --> A[Reveal and aggregate after scoring]
```

`TTSProvider.stream(text) -> AsyncIterator[AudioChunk]` remains the shared
interface. No duplicate provider, playback, text-to-audio or cancellation stack
was added. The benchmark wraps the existing orchestrator/streamer/player and
provider APIs; production voice pipeline/guardrails were not changed.

## Fixed synthetic corpus

[corpus.v1.json](../evaluations/tts/corpus.v1.json) contains 12 versioned samples:
greeting, conversation, insurance terminology, amounts, dates/times, identifiers,
names/acronyms, code-switch, long answer, punctuation/edge cases, whitespace-only,
and interruption. Every sample has:

- A stable ID, synthetic source text, expected normalized text.
- Locale, pronunciation targets, provider-support caveats and scoring notes.
- Explicit DMY date interpretation, identifier/leading-zero protection.
- A cancellation marker where applicable.

[corpus.py](../evaluations/tts/corpus.py) validates expectations against the
existing normalizer before provider initialization. Corpus/dictionary/lockfile
hashes and package versions accompany results. The fixed profile uses `en-IN`,
DMY, the existing trusted pronunciation fixture dictionary, soft/hard text limits
160/512, and **plain normalized fallback text for both providers**. Azure SSML
is deliberately disabled in this comparative profile; its separate automated
tests establish capability, not a listening-quality advantage.

Raw multilingual text is preserved, not certified correctly pronounced. Require
language-competent Hindi/Tamil listeners for the mixed-script sample. English
voice selection does not guarantee multilingual quality.

## Objective benchmark

[benchmark.py](../evaluations/tts/benchmark.py) defaults to deterministic tone
providers and a fake output device. These are **not speech** and are never
eligible for human provider-quality comparisons.

The live action requires both explicit root-dotenv flags and `--live`.
Azure and OpenAI configurations are validated before the first synthesis call.
Both use **24 kHz, mono, signed little-endian 16-bit PCM**. No resampling,
compression, gain or clipping correction is applied during objective capture.

Each sample is run through complete-text and incremental-text paths; **audio
delivery is streamed in both**. This compares text readiness/segmentation, not
compressed audio versus PCM or different voices under the guise of equal
conditions. Sample/mode/repetition order is shuffled with a recorded seed;
provider-first order is balanced. Repetitions include warm/cold effects rather
than hiding warmup requests.

### Timestamp and metric definitions

| Metric | Definition / limitation |
|---|---|
| Request origin | `time.perf_counter()` before source consumption and TTS setup; monotonic and high resolution |
| TTFA | First provider PCM **delivered to the wrapper** minus origin; includes local setup/text wait |
| First PCM event | Azure's real `synthesis_first_audio` callback log where available; OpenAI raw-byte arrival is not exposed by this adapter |
| First HTTP audio byte | Explicitly unavailable; never equated with SDK-delivered PCM |
| First playable PCM | Valid format chunk reaches PCM playback enqueue path |
| Device start | Timestamp immediately after output-device `start()` returns |
| First callback | Local first output callback; can precede `start()` returning |
| Approximate audible contribution | First callback + device-reported latency + first generated sample above -40 dBFS; not a speech detector or acoustic measurement |
| LLM delta/complete | Present only for optional real/injected LLM sources; fixed replay leaves LLM fields null |
| First segment / segment-to-PCM | Existing first-segment logs and original segment metadata, with segment IDs/spans |
| Synthesis time | Sum of provider stream envelopes; includes downstream queue backpressure, not isolated server compute |
| Playback completion | Full player drain/release return, separate from benchmark cleanup/end-to-end time |
| RTF | Synthesis-envelope seconds / generated PCM duration; not applicable to empty output |
| PCM integrity | Frame alignment, fixed metadata, sample/byte counts, SHA-256, peak/RMS, clipped samples |
| Chunk integrity | Delivered count and adjacent-identical candidates; true missing/duplicate transport chunks explicitly unknown |
| Device artifacts | Measured zero-fill underrun frames/callbacks before EOS, device status flags; perceived glitches require listening |
| Segment continuity | EOS-to-next-first-PCM delivery wait, **not acoustic silence**; no fabricated word timings |
| Alignment | Source nonblank coverage, sample-frame coverage, contiguous segment offsets; enqueue/callback start times |
| Timing accuracy | Actual clock resolutions recorded; production `time.monotonic` can be coarse on Windows; callback resolution = frames/rate |
| Distribution | Per-provider/**same sample/mode**, count and median/P50; P95 withheld below 20 completed repetitions |
| Failures/cleanup | Sanitized exception type, timeout category, cancellation, source/device closure, cleanup errors/time |
| Retries | No application retries; SDK-internal retries are not counted and are explicitly marked uninstrumented |

Word events are captured only when Azure really emits them. They refer to
provider input coordinates (possibly normalized/SSML), not an invented mapping
to original Unicode offsets. The first-PCM wrapper and the application alignment
clock have separately sampled origins; sub-clock-resolution distinctions are
not meaningful.

WAV recordings contain **provider PCM before the output device**. They do not
capture device-inserted zero-fill; listening scores cannot substitute for device
underrun counters. Recording is capped at 32 MiB/run. Application buffering stays
bounded; this benchmark intentionally retains bounded WAV capture for evaluation.

### Configuration inventory (names only)

New evaluation names:

```text
VOICEFORGE_RUN_TTS_BENCHMARK_LIVE
VOICEFORGE_TTS_BENCHMARK_PLAYBACK
VOICEFORGE_TTS_BENCHMARK_REPETITIONS
VOICEFORGE_TTS_BENCHMARK_SEED
VOICEFORGE_TTS_BENCHMARK_SAMPLES
VOICEFORGE_TTS_BENCHMARK_LLM
VOICEFORGE_TTS_BENCHMARK_PRICING_FILE
```

Existing TTS/LLM configuration names:

```text
AZURE_SPEECH_KEY
AZURE_SPEECH_REGION
AZURE_OPENAI_API_KEY
AZURE_OPENAI_ENDPOINT
AZURE_OPENAI_DEPLOYMENT
VOICEFORGE_TTS_PROVIDER
VOICEFORGE_TTS_OUTPUT_MODE
VOICEFORGE_LLM_TEXT_STREAMING
VOICEFORGE_TTS_VOICE
VOICEFORGE_TTS_OUTPUT_FORMAT
VOICEFORGE_OPENAI_TTS_API_KEY
VOICEFORGE_OPENAI_TTS_BASE_URL
VOICEFORGE_OPENAI_TTS_MODEL
VOICEFORGE_OPENAI_TTS_VOICE
VOICEFORGE_TTS_PROVIDER_TIMEOUT_SECONDS
VOICEFORGE_TTS_AUDIO_QUEUE_CHUNKS
VOICEFORGE_TTS_AZURE_QUEUE_CHUNKS
VOICEFORGE_TTS_PLAYBACK_BUFFER_BYTES
VOICEFORGE_TTS_NORMALIZATION
VOICEFORGE_TTS_NORMALIZATION_LOCALE
VOICEFORGE_TTS_DATE_ORDER
VOICEFORGE_TTS_PRONUNCIATION_FILE
VOICEFORGE_TTS_AZURE_SSML
VOICEFORGE_TTS_CANCELLATION_TIMEOUT_SECONDS
VOICEFORGE_TTS_PLAYBACK_STALL_TIMEOUT_SECONDS
VOICEFORGE_TTS_PLAYBACK_DRAIN_MARGIN_SECONDS
VOICEFORGE_TTS_TEXT_SEGMENT_TARGET_CHARS
VOICEFORGE_TTS_TEXT_BUFFER_MAX_CHARS
VOICEFORGE_RUN_TTS_COMPARISON_LIVE
VOICEFORGE_RUN_AZURE_TTS_INTERRUPTION_MANUAL
```

The older Azure pytest gate `VOICEFORGE_RUN_AZURE_TTS_LIVE` remains separate.
Benchmark configuration is read from root `.env` without interpolation; its
dictionary is never serialized because it also contains secrets. Existing
provider modules retain their established configuration readers.

### Commands

Offline tests, independent of live-gate settings:

```powershell
uv run pytest -q -m "not azure_live and not tts_live"
```

Offline benchmark; opens no physical audio device and makes no service calls:

```powershell
uv run python -m evaluations.tts.benchmark
```

It saves a unique directory under `evaluations\tts\runs`, containing
`results.json`, `report.md` and bounded `audio\*.wav`. JSON includes timestamp
definitions, source kind, hashes, package versions, outcomes and cost blockers.
Run directories are not overwritten. Unexpected failures produce a nonzero CLI
exit code after writing evidence. Reports checkpoint after each case.

**Only after explicit approval and credential/model confirmation**, set in root
`.env`:

```dotenv
VOICEFORGE_RUN_TTS_BENCHMARK_LIVE=1
VOICEFORGE_TTS_BENCHMARK_PLAYBACK=1
VOICEFORGE_TTS_BENCHMARK_REPETITIONS=1
VOICEFORGE_TTS_BENCHMARK_LLM=0
VOICEFORGE_TTS_BENCHMARK_SAMPLES=greeting
```

Then this command makes **paid calls and opens your speaker**:

```powershell
uv run python -m evaluations.tts.benchmark --live
```

Start with the greeting at safe volume. Clear the sample-selection value to run
all 12 samples: one repetition is **48 cases**, with potentially many separately
billed segment requests. There is no cost/budget guarantee. Increasing repeats
multiplies requests; 20 repeats are needed before this harness publishes P95.

Optional **extra paid LLM requests** require
`VOICEFORGE_TTS_BENCHMARK_LLM=1` with the same live command. The source reuses
`OpenAIResponseTextSource` and requests verbatim repetition of synthetic scripts.
LLM drift is recorded; mismatched text is **ineligible** for paired listening.
Identical prompts do not guarantee identical generation. Default fixed-script
replay is the reproducible TTS comparison, not a claim of real model streaming.
The benchmark never streams guarded/RAG drafts.

Afterward restore both live/playback flags and the optional LLM flag to `0`.
No live command above was executed for this assignment.

## Blinded listening

[listening.py](../evaluations/tts/listening.py) accepts only successful, eligible,
paired **live-labelled** recordings. It refuses fake results, mismatched source
scripts, incompatible WAV formats, empty or interrupted clips.

1. Use the actual live run directory printed by the benchmark:

   ```powershell
   uv run python -m evaluations.tts.listening prepare "C:\path\to\live-run" --seed 41
   ```

2. Keep the generated `private` mapping folder away from listeners. Use the
   printed bundle path with a pseudonymous local listener ID:

   ```powershell
   uv run python -m evaluations.tts.listening score "C:\path\to\live-run\listening" --listener listener01 --play
   ```

   `--play` uses Windows local WAV playback; without it, open the printed WAV
   paths manually. No network is used. Record headphone/device/environment and
   language competence. Do not enter real names or contact information.

3. Enter free transcriptions first. All free transcriptions are committed
   **before** pronunciation targets are revealed, avoiding reference leakage
   across repeated scripts. Then rate each blinded clip 1–5 for naturalness,
   intelligibility, pronunciation, prosody, consistency and absence of glitches.
   Higher is better; glitch score 5 means no perceived glitches.

4. Annotate pronunciation errors, interruptions, missing syllables, clipping,
   unnatural pauses and voice consistency. Score with comfortable fixed volume;
   do not tune volume separately to favor a clip. Empty annotations mean none,
   not an automatically assigned quality score. Resume the same command after
   a pause; existing scores are not silently replaced.

5. Add listeners as `listener02`, etc., before revealing aggregate results:

   ```powershell
   uv run python -m evaluations.tts.listening aggregate "C:\path\to\live-run\listening"
   ```

   Reveal is refused until every registered listener finishes. Do not inspect
   the mapping early. Cohort growth after a reveal cannot undo prior knowledge.
   Self-administration is not cryptographic blinding, and recognizable voices
   may still reveal identity.

Preparation randomizes trial order and balances provider order using the stored
seed; per-listener assignments are reproducible. It creates **separate copies**
RMS-matched toward -23 dBFS with a -1 dBFS peak ceiling, without clipping or
resampling. Achieved RMS, gain, peak and ceiling-limited/silent cases are stored
in the private mapping. Peak protection can prevent exact RMS equality; this is
disclosed, not hidden. Original objective PCM remains untouched.

Aggregation records dimension means/medians, clip/sample/listener counts and
locale-specific groups. WER/CER use normalized human transcription edit counts;
they are not synthetic intelligibility ratings. Mixed-script tokenization,
number variants and listener familiarity limit interpretation. No confidence
interval/population MOS claim is made from one listener.

**Current subjective evidence: 0 listeners, 0 scored clips.**

## Cost assumptions and provider decision

[pricing.v1.json](../evaluations/tts/pricing.v1.json) is dated **2026-11-10**.
The official [OpenAI pricing](https://developers.openai.com/api/docs/pricing) and
[model page](https://developers.openai.com/api/docs/models/gpt-4o-mini-tts) showed
$0.60/million text input tokens and $12/million audio output tokens for
`gpt-4o-mini-tts`. The model page currently labels it **Deprecated**. This is a
new operational risk: confirm an available supported speech model/snapshot
before approving live use. No automatic change to the working provider default
or Azure configuration was made.

Token-billed charges cannot be calculated from PCM duration or characters.
Consequently, no invented per-minute rate is inserted. Applicable Azure
region/tier/contract rates also remain unknown; see the official
[Azure Speech pricing](https://azure.microsoft.com/en-us/pricing/details/speech/)
which warns that quotes vary by agreement/date/currency.

The estimator accepts explicitly dated, sourced, model-matched assumptions in
units of `million_characters` or `audio_minute_estimate`. It calculates estimated
per-request and per-generated-minute charges from measured character counts or
PCM duration. A custom root-dotenv pricing path can point to an approved local
file. Null/mismatched rates remain **BLOCKED**. Estimates do not include invoice
token accounting, discounts/free allowances, SSML billable-count rules, failed
requests, SDK retries, tax or unobserved charges.

| Decision axis | Azure | OpenAI-compatible | Current conclusion |
|---|---|---|---|
| Naturalness/intelligibility/MOS | Three submitted 5/5 clips, one listener; transcripts unusable | No live or human ratings | Paired comparison DEFERRED / NOT VERIFIED |
| Pronunciation/code-switch | Safe SSML/IPA + fallback; language-specific voice needed | Portable text fallback; no SSML/phoneme parity | Capability difference, not quality ranking |
| TTFA/RTF/long continuity | Three controlled live samples above; no repeated distribution | Not measured live | Comparative latency DEFERRED / NOT VERIFIED |
| Reliability | Extensive fake tests; prior reported live interruption | Fake HTTP/PCM lifecycle tests | Operational evidence favors retaining existing default, not universal superiority |
| Cost/quotas | Region/tier-specific; account quotas unknown | Endpoint/model-specific, published default model deprecated | Numeric comparison DEFERRED / NOT VERIFIED |
| Maintenance/dependencies | Existing Speech SDK/callback bridge | Existing OpenAI SDK; compatible Speech endpoint needed | No new framework; different lifecycle/capability risks |
| Privacy | Azure resource region/contract/retention must be confirmed | Compatible endpoint's operator/region/retention must be confirmed | Never assume Azure LLM authorization covers speech or a public endpoint |

**Provisional operational recommendation:** retain Azure as default because it is
already integrated and user-live-tested. OpenAI-compatible TTS is a **candidate
fallback**, not an enabled/validated production failover. Do not silently retry
an interrupted request on a second provider: that could duplicate audible speech
or send data to a second processor. Authorize endpoint, data processing,
region/retention, model access, quota and cost before enabling it.
Final paired quality/latency/cost selection remains **DEFERRED / NOT VERIFIED**,
not fabricated.

## Live and offline evidence

The existing successful Azure incremental stream is **user-reported historical
evidence**, not a new Assignment 9 measurement or a saved raw benchmark trace:

| Event | Reported time |
|---|---:|
| First LLM text | ~5.28 s |
| First speaker/device start | ~6.60 s |
| Client LLM stream completion | ~7.82 s |
| Segments / outcome | Three / clean completion |

This supports early speech before **client consumption** completes. It does
**not** prove the remote model was still generating, nor is device start a
microphone-measured acoustic onset. The assistant did not rerun paid services.

Assignment 9 generated an offline-only benchmark report using deterministic
tones/fake devices. Its timing values validate instrumentation and schemas, not
provider performance:

- Local machine-readable results:
  `evaluations/tts/runs/20261110T182913408379Z-offline/results.json`
- Local objective tables and definitions: `report.md` in that same ignored run.
- 48 cases: **44 completed** (including 4 whitespace no-ops), **4 intentionally
  cancelled**, **0 failed**. There are 40 successful nonempty comparison-shaped
  recordings, but the entire **offline_fake** run is refused by listening
  preparation. It cannot supply any human/provider-quality evidence.
- Every completed nonempty incremental case has **1.0 PCM frame alignment
  coverage** and **1.0 nonblank source-character coverage**.

Example plumbing measurements from the greeting, **one repetition, fake tones,
fake device, not cloud latency**:

| Label (fake provider) | Mode | TTFA (s) | RTF |
|---|---|---:|---:|
| azure | incremental | 0.018633 | 0.020910 |
| openai | incremental | 0.011947 | 0.012460 |
| azure | complete | 0.015861 | 0.013032 |
| openai | complete | 0.012448 | 0.015857 |

These tiny values reflect event-loop/host scheduling, not natural speech
synthesis. P95 is withheld; there is no provider performance ranking or real
quality inference.

## Final acceptance matrix

PASS below means the stated implementation/offline evidence exists; it does not
turn a missing human/cloud quality criterion into a pass.

| Requirement | Code/tests | Metric/evidence | Status |
|---|---|---|---|
| Authoritative Module 11 verified | Supplied roadmap text above; actual audit | Requirement traceability | PASS |
| Two real adapters | Azure/OpenAI adapters; provider fake suites | Contract/lifecycle tests | PASS implementation; OpenAI live BLOCKED |
| Numbers/dates/currency/names normalization | Preprocessor + versioned fixtures/corpus tests | Exact expected strings | PASS deterministic; acoustic quality BLOCKED |
| Multilingual/code-switch pronunciation | Mixed-script corpus; language/voice limitations | Native-speaker annotations required | BLOCKED quality |
| Incremental text-to-speech | Existing segmenter/streamer/player tests | Event-gated first output, exact order, single device | PASS offline; prior Azure live reported |
| Streaming synthesis/playback timing | Existing logs + benchmark wrapper | PCM arrival/enqueue/start/callback/drain | PASS tooling; live distributions BLOCKED |
| TTFA/RTF evidence | Metrics, provider wrapper, three Azure live runs | Verified table above, one run per script | PASS Azure-only; paired comparison DEFERRED / NOT VERIFIED |
| First audible contribution | Callback + reported latency + signal threshold | Explicit approximate value, no acoustic claim | PASS estimator; physical assessment requires user |
| Text/audio alignment | Segment metadata + benchmark records | Source/frame coverage, offsets, callback granularity | PASS segment-level; real word accuracy unmeasured |
| SSML where supported | Escaped Azure builder + injection/boundary tests | Real optional Azure events only | PASS capability; no OpenAI parity claimed |
| Pronunciation fixtures | Existing fixtures + versioned corpus | Leading-zero, names, acronym tests | PASS |
| Listening evaluation conducted | Local Azure-only workflow; paired tooling/tests | 1 listener / 3 clips | PASS minimum submitted session; not paired/blinded comparison |
| Intelligibility measurements | Human transcription WER/CER workflow | WER/CER=1.0 from `"10"` inputs, not usable transcripts | NOT VERIFIED; genuine transcription correction pending |
| Pronunciation assessment | Subjective ratings, annotation fields | Submitted 5/5; numeric annotations not meaningful; no native-speaker qualification | RECORDED minimum rating; language-specific quality NOT VERIFIED |
| MOS-style subjective ratings | Six-dimension 1–5 rubric | 1 listener / 3 samples, all six dimensions 5/5 | RECORDED descriptive only; no population inference |
| Blinded A/B workflow | Seeded labels/order; mapping segregation; reveal gate tests | Paired format/RMS records | PASS tooling; actual session BLOCKED |
| PCM/chunk integrity | Frame/format/checksum/counts + provider tests | Known-format validity; transport loss unobservable | PASS available checks; whole-frame loss limitation |
| Empty/long/edge/identifier coverage | Fixed corpus + existing/new suites | No-op, long response, hard bounds, exact strings | PASS offline |
| Cancellation/errors/timeouts/cleanup | Existing suites + benchmark failure fixtures | Abort, source/client closure, no task leak assertions | PASS offline; comparative live stress BLOCKED |
| Distribution reproducibility | Seed/hashes/versions/per-case grouping tests | Count/P50; P95 withheld for small n | PASS tooling; adequate real repeats BLOCKED |
| Provider cost comparison | Dated assumption template and estimator tests | Actual applicable rate/token usage absent | DEFERRED / NOT VERIFIED |
| Streaming vs complete comparison | Same scripts, paired modes/profiles | Offline stored records | PASS tooling; controlled live comparison BLOCKED |
| Privacy/security/reliability boundaries | Synthetic corpus; root gate + action; sanitized reports | No default cloud calls; guardrail regression suite | PASS offline; account DPA/region review user action |
| Final provider selection | Azure operational primary; OpenAI candidate only | No paired quality/latency/cost evidence | Paired decision DEFERRED / NOT VERIFIED |

### Exact changes and verification handoff

New files:

- [package marker](../evaluations/tts/__init__.py)
- [versioned corpus](../evaluations/tts/corpus.v1.json) and
  [loader](../evaluations/tts/corpus.py)
- [benchmark](../evaluations/tts/benchmark.py), [metrics/reporting](../evaluations/tts/metrics.py)
  and [optional LLM source](../evaluations/tts/llm_source.py)
- [pricing assumptions](../evaluations/tts/pricing.v1.json)
- [blinded listening workflow](../evaluations/tts/listening.py)
- [benchmark tests](../tests/tts/test_tts_benchmark.py) and
  [listening tests](../tests/tts/test_listening_evaluation.py)
- This closure report and generated offline run evidence under
  local `evaluations/tts/runs/` directory (ignored; not published).

Changed existing files:

- [.env.example](../.env.example): default-disabled evaluation gates/settings.
- [pyproject.toml](../pyproject.toml): pytest repository-root import path, so the
  evaluation namespace is testable with `uv run pytest`; no new dependency.
- [Assignment 8 guide](module11-assignment8-tts-engineering.md): link to this
  evidence/acceptance report.

Production source files were **not** changed for Assignment 9. Existing dirty
TTS/pipeline/report files from earlier work were preserved.

Verified commands/results:

| Validation | Result |
|---|---|
| Baseline full offline suite | 652 passed, 7 skipped, 5 paid live deselected |
| New objective/listening tests | 77 passed |
| Focused TTS + memory suite | 451 passed, 5 paid live deselected |
| Full regression | 729 passed, 7 skipped, 5 paid live deselected |
| Python compilation | Passed for new evaluation/test modules |
| Pylance diagnostics | No errors/warnings in new evaluation modules; unused fixture/callback/platform hints only |
| Lockfile | `uv lock --check --offline` passed; no new dependencies |
| Whitespace | Tracked and new-file checks passed |

Test counts are observed offline results, not estimates. The first early-audio
benchmark test exposed Windows' coarse production monotonic clock: sequential
events could share a timestamp. The harness now uses high-resolution monotonic
`perf_counter` for its own measurements, separately calibrates the existing
production alignment clock, and retains an event-gated proof that fake-device
output happens while upstream completion is blocked.

### Participation gates and recommendation

1. Confirm a supported OpenAI-compatible **speech** model/endpoint and supply
   its authorized credentials locally; the existing default model is currently
   marked deprecated by the public catalog.
2. Confirm applicable Azure/OpenAI pricing, quotas, budget and data-processing
   requirements. Provide dated model-matched assumptions before cost ranking.
3. Approve and execute paired live benchmarks at safe volume. Choose repetitions
   and sample selection consciously; no paid calls happen automatically.
4. Listen and score at least one complete blinded session; preferably add
   language-competent independent listeners. Enter real transcriptions/ratings,
   never synthetic MOS.
5. Review live distributions, pronunciation and intelligibility errors, stability,
   costs and limitations. Only then approve final default/fallback selection
   and change acceptance status.

**Module completion recommendation: BLOCKED pending those mandatory evidence
gates.** No new assignment is needed to use these workflows and finish the
evaluation, but code alone cannot supply genuine human listening or cloud data.
