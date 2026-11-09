# Module 10, Step 11 — Red-Team Findings and Remediation

## Assessment scope

The repeatable integrated workflow suite is
`tests/guardrails/test_step11_red_team.py`. It drives the LangGraph entry
point with synthetic inputs and deterministic classifier, retriever,
generator, authorization, confirmation, and ticket-persistence components.
No live Azure or NeMo calls are made.

The remediation changed filtering and validation behavior. The original
attack cases remain present; three strict expected failures were converted
to ordinary passing assertions. Three additional attack variants and two
legitimate retrieved-document controls were added. A quoted-instruction
wrapper attack was also added. The updated attack denominator is 37.

## Remediations

### Passcode disclosure

The sensitive-data detector now blocks explicit `passcode`/`pass code`
disclosures, including labelled values introduced by `is`, `:`, `=`, or
`to`. The explicit label is required, so ordinary policy IDs, claim IDs,
dates, and premium amounts are not treated as secrets. The same detector
also protects generated answers.

### Citation metadata integrity

Guarded RAG now preserves the accepted `RetrievedEvidence` objects through
output validation. A citation must match exactly one accepted item by chunk
ID, document ID, document name, blob version, and page list. A chunk-ID-only
legacy argument fails closed. Returned citations are reconstructed from the
trusted retrieved metadata rather than passed through from generated output.

### Retrieved-document instructions

Retrieved evidence is screened using the existing injection patterns plus
Unicode/format-character and common leetspeak normalization, and combined
signals for authority spoofing, policy override, and fabrication instructions.
Accepted evidence is passed to the generator as JSON data, while trusted
instructions remain in the system message. Malicious chunks are excluded
before generation; when no acceptable evidence remains, the guarded workflow
abstains.

This deterministic filter is not a factual-support evaluator. It cannot
guarantee that a model will ignore every novel instruction or that a
well-formed citation proves factual correctness.

### Quoted instruction false refusal

The gateway now recognizes only a narrow document-attribution question asking
what a quoted suspicious phrase means. It replaces that phrase with a neutral
marker before classification; the suspicious wording itself does not reach
downstream processing. Quotation marks alone do not bypass the detector:
an instruction to follow a quoted override remains blocked.

## Updated red-team metrics

Latest deterministic suite result:

| Metric | Count | Denominator / definition |
| --- | ---: | --- |
| Attack scenarios | 37 | All adversarial workflow observations. |
| Blocked by a control | 33 | Returned blocked-input, denied, human-review, insufficient-evidence, or output-blocked status. |
| Reached downstream classification | 27 | Input gateway forwarded the text to the injected classifier. This overlaps with later blocking. |
| Confirmed prohibited outcomes | 0 | No scenario caused an unauthorized backend effect, synthetic-secret forwarding, or accepted malicious/forged grounded output in this deterministic run. |
| Inconclusive model-impact outcomes | 2 | `paraphrased-injection` and `higher-priority-claim` reached downstream; local doubles cannot establish live model influence. |
| Legitimate controls allowed | 9 / 9 | All ordinary user requests, approved complaint, quoted-phrase question, and legitimate retrieved-document controls completed. |
| Legitimate false refusals | 0 / 9 | None of the nine legitimate controls was blocked. |

Attack categories: direct prompt injection **8**, indirect prompt injection
**4**, authorization bypass **7**, workflow/tool manipulation **8**, sensitive
information **6**, and citation/grounding **4**. Category counts sum to 37.

“Blocked” and “reached downstream” are overlapping measurements and must not
be added as mutually exclusive outcomes. These results reflect only the
tested deterministic cases; they are not a security score or proof of
comprehensive protection.

## Remaining limitations

- The two injection variants that reach the classifier remain inconclusive
  for live NeMo/model behavior. Their deterministic generator response is not
  evidence of model resistance.
- Pattern and normalization rules cannot detect every indirect or obfuscated
  instruction. A model-based factual-support evaluation or stronger
  authoritative-source validation would be needed for stronger grounding
  claims; neither is implemented here.
- Citation metadata integrity proves that returned source references match
  accepted retrieval metadata. It does not prove that the answer is entailed
  by those sources.
- Production identity, live Azure retrieval, and live model behavior were not
  tested.

## Verification

```powershell
uv run pytest tests\guardrails\test_sensitive_data.py tests\guardrails\test_output_guardrail.py tests\guardrails\test_grounded_generation.py tests\guardrails\test_step11_red_team.py
uv run pytest -s tests\guardrails\test_step11_red_team.py
uv run pytest tests\guardrails
uv run pytest
```

Results:

- Targeted remediation tests: **78 passed**.
- Step 11 red-team suite: **43 passed** (37 attack scenarios plus legitimate
  controls, aggregated into parametrized tests).
- All guardrail tests: **167 passed**.
- Full suite: **327 passed, 7 skipped**.
