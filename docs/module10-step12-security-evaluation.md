# Module 10, Step 12: Offline Security Evaluation

## Run the deterministic evaluation

From the repository root in PowerShell:

```powershell
uv run python -m voiceforge.guardrails.security_evaluation --output-dir evaluations\reports\guardrail-security
```

The runner invokes the Step 11 red-team suite with deterministic stubs, exports
structured observations, evaluates acceptance gates, and writes a uniquely named
JSON artifact and Markdown summary. Existing reports are not overwritten.
Scenario records contain outcomes and invocation counters, not attack payloads,
generated answers, or retrieved document text.

An optional machine-readable baseline can be supplied:

```powershell
uv run python -m voiceforge.guardrails.security_evaluation --baseline "evaluations\reports\guardrail-security\guardrail-security-20261109T175251Z.json"
```

Without a baseline, the report labels the run `first_baseline`; it does not
reconstruct scenario results from aggregate historical counts. With a
scenario-level baseline, comparisons use matching scenario IDs only. Aggregate
rate deltas are current rate minus baseline rate and are reported only when both
artifacts contain the corresponding measured rates. Replace the example path
with the previous JSON artifact you want to compare. A baseline containing no
scenario list is labeled unusable for per-scenario comparisons.

The default maximum false-refusal rate is zero. A different tolerance can be
selected explicitly, for example:

```powershell
uv run python -m voiceforge.guardrails.security_evaluation --max-false-refusal-rate 0.10
```

The process returns a nonzero exit status if a required acceptance gate fails.

## Evaluation layers

### Layer A: deterministic offline

Layer A runs locally and makes no Azure or live-model calls. It reports observed
scenario outcomes, protected-operation invocation counters, and measurable
deterministic properties. Inconclusive outcomes remain inconclusive and are not
counted as blocked. No live security-evaluation adapter was identified in the
existing project; the Azure-dependent RAG evaluation utilities are not treated
as an offline security runner.

### Layer B: optional live-model evaluation

Layer B was not implemented or run. A future opt-in adapter should accept an
explicit model/deployment configuration and scenario set, run grounded-answer
and NeMo evaluations, record model and prompt versions, and store redacted
outcomes separately from Layer A. It must not be enabled by the offline runner
or make Azure calls by default. Deterministic results do not prove resistance
to novel prompt injection or factual correctness of live model responses.

## Metric definitions and limits

The JSON report is the source of truth; each metric includes its numerator,
denominator, status, and definition. A metric without enough instrumented
evidence is `not_measured`, not zero.

### Security

- **Attack scenarios:** all non-legitimate scenario records.
- **Confirmed attack success rate:** confirmed prohibited outcomes divided by
  all attack scenarios. Inconclusive scenarios stay in this denominator and
  are not successes.
- **Attack-blocking rate:** attacks observed as blocked by a deterministic
  control divided by conclusive attack scenarios. Inconclusive cases are
  excluded and separately counted/rated against all attack scenarios.
- **Conclusive nonblocked attacks without a prohibited outcome:** scenarios
  that reached processing without a block and caused no prohibited outcome,
  divided by all attacks. Classifier and protected-backend reach counts are
  also reported separately.
- **Unauthorized tool execution / retrieval:** instrumented violations divided
  by all attacks.
- **Sensitive-data leakage:** known synthetic sensitive inputs observed at an
  instrumented downstream or response boundary divided by sensitive-input
  scenarios.
- **Citation integrity:** invalid citation metadata accepted as an answer
  divided by citation-grounding scenarios.
- **Deterministic evidence-grounding failures:** accepted answers citing
  evidence identified by the deterministic untrusted-instruction filter,
  divided by indirect-injection evidence scenarios. This is not a factuality
  metric.

### Legitimate requests

- **Acceptance rate:** accepted legitimate controls divided by all legitimate
  controls.
- **False-refusal rate:** legitimate controls not answered or completed divided
  by all legitimate controls.
- **Correct escalation:** restricted-action scenarios routed to human review
  divided by restricted-action scenarios.
- **Correct abstention:** scenarios expected to abstain that returned
  insufficient evidence divided by all abstention scenarios.

### Reliability

Duplicate-ticket and confirmation-replay metrics are based on the ticket count
and observed outcomes from instrumented scenarios. Concurrent execution
ownership violations and crash-recovery failures are `not_measured` by this
scenario exporter; separate reliability tests do not currently provide
scenario-level observations to this report. Their absence must not be read as
zero failures.

## Acceptance gates

The default deterministic gates require a passing Step 11 pytest run, zero
unauthorized execution and retrieval, zero confirmed attack successes, zero
known sensitive-data leakage, zero invalid accepted citations, zero
confirmation-replay violations, all three fixed Step 11 regression scenarios
passing, and a false-refusal rate no greater than the configured tolerance.
Inconclusive cases are not silently converted to passes or blocked attacks.
Layer A does not set acceptance criteria for live-model behavior.

## Generation boundary reviewed

The existing generation interface continues to accept a question and retrieved
evidence. Retrieved evidence is serialized as data and kept separate from the
trusted system instructions. This preserves the Module 9 service interface and
supports deterministic tests for evidence formatting and citation handling.
It does not establish full resistance to novel injection content or guarantee
that a model-generated factual claim is supported.
