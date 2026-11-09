# VoiceForge AI — Module 10 Completion Summary

## Status and scope

Module 10 develops local guardrail components, deterministic business-policy
enforcement, a secure LangGraph entry point, adversarial tests, and an offline
evaluation runner. This summary covers Steps 1–14 only. It does not start
Module 11, and no deployment or GitHub write operation was performed.

The repository does not retain standalone specifications or result reports for
Steps 1–7. Their early implementation is therefore summarized by the
capabilities still present and exercised by the current integration and
guardrail tests; this document does not invent a separate historical title or
acceptance result for each of those steps.

| Steps | Outcome |
|---|---|
| 1–7 | Foundational NeMo/intent-routing, sensitive-input, prompt-injection, retrieval-evidence, and output-validation work is present. The current workflow and relevant tests exercise these capabilities. Individual step-by-step historical scope is not recoverable from the retained repository documentation. |
| 8 | Ticket operations bind customer, claim, request, action, and exact description to approval; a durable reservation and execution ledger support authorized retries, ownership leases, and idempotent recovery. |
| 9 | `BusinessPolicyExecutor` allows authorized policy reads, routes ticket creation through Step 8, requires human review for restricted actions, and denies unknown actions. |
| 10 | A LangGraph entry point connects the gateway, injected NeMo-compatible classification, deterministic policy executor, guarded RAG, and Step 8 ticket adapter. Classifier results propose routes, not permissions. |
| 11 | A deterministic, integrated red-team suite tests adversarial inputs and legitimate controls using local doubles. Four earlier findings were remediated; two model-impact scenarios remain inconclusive. |
| 12 | An offline runner exports structured outcomes, calculates measured metrics, applies acceptance gates, compares optional scenario-level baselines, and emits JSON/Markdown reports. Live evaluation is not run. |
| 13 | End-to-end connections and trust boundaries were reviewed, regression checks were run offline, the negative security-gate test was added, and limitations were recorded. |
| 14 | Completion documentation, implementation inventory, README, and a safe environment template were prepared. A proposed change list is provided in the handoff; files were not staged or committed. |

## Architecture

```text
Host authentication and trusted application state
        |
        v
TrustedConversationContext --------------------+
        |                                       |
        v                                       v
Input gateway -> NeMo route proposal -> LangGraph routing
        |                                  |
        +---------------------------> BusinessPolicyExecutor
                                           |
                  +------------------------+-----------------------+
                  |                                                |
                  v                                                v
        Authorized policy read                           Support-ticket create
                  |                                                |
      trusted ACL-principal resolver             trusted customer/claim check
                  |                                                |
      Azure AI Search ACL filter               exact-description confirmation
                  |                                                |
    retrieved-evidence filter                     durable reservation/token
                  |                                                |
    grounded generation and citations               SQLite execution ledger
                  |                                  lease/owner fencing
    metadata/output validation                                  |
                  |                                  SupportTicketService
          answer or abstention                       idempotency key + DB write
```

`build_conversational_workflow` is a host-integrated factory, not an
authentication provider. The host must authenticate the caller and construct
`TrustedConversationContext` from backend state. Python data classes and type
annotations do not make those values cryptographically unforgeable; process
and API boundaries must ensure untrusted callers cannot construct or replace
the trusted context.

## Input and intent controls

`process_user_message` checks explicit sensitive authentication disclosures
before classification. Recognized PIN, OTP, password, and passcode disclosures
are blocked; valid synthetic payment-card numbers are redacted before
downstream processing. Ordinary numbers are not blocked merely for being
numeric. Output validation uses the same sensitive-data detector.

Prompt-injection matching is deterministic and pattern based. It normalizes
Unicode format characters and common leetspeak forms, recognizes selected
override, role-spoofing, and authorization-bypass patterns, and blocks matches.
A narrow document-attribution form can discuss a quoted suspicious phrase
after replacing the quoted text with a neutral marker. Quotation marks by
themselves do not exempt instructions.

`NemoIntentClassifier` maps exact known NeMo response strings to action IDs and
intents. Unknown, malformed, or unexpected classifier results become the
unknown action. The classifier sees sanitized user input and cannot set the
trusted customer, policy authorization, claim ownership, confirmation status,
or execution-owner token.

## Business policy and protected actions

`BusinessPolicyExecutor` is the deterministic authorization and execution
boundary:

- Policy reads require a nonempty trusted customer identity, trusted
  authentication, policy-level authorization, and a policy ID.
- Support-ticket requests require trusted identity and matching trusted
  ticket/request context. Execution then repeats claim-ownership and
  confirmation validation through Step 8.
- Claim approval/rejection, settlement authorization, policy cancellation, and
  payout approval have no execution handler and return a human-review decision.
- Unknown action IDs are denied.

No new graph node directly calls the retrieval, ticket, claim, cancellation,
or payout services; graph routes converge on the policy executor. The actual
authorization quality still depends on the injected backend implementation.

## Retrieval, evidence, and output

`AzureSearchRetrievalService` requires authorized principals and constructs a
mandatory Azure AI Search ACL filter using escaped OData string literals and
pre-filtering. In the secure graph, principals are resolved by the trusted
`principals_for_policy(customer_id, policy_id)` callback only after the
policy-read authorizer approves access. Empty or malformed principal results
fail closed before retrieval.

Retrieved evidence is screened before generation. Detected malicious chunks
are excluded; if no accepted evidence remains, generation is skipped and the
workflow abstains. `GroundedAnswerGenerator.generate(question, evidence)`
retains its Module 9 public call shape and places retrieved content in a JSON
data payload, separate from the trusted system instructions. This is a
separation-of-data measure, not a guarantee against novel instructions.

Accepted `RetrievedEvidence` objects are retained through output validation.
Each returned citation must match the accepted source's chunk ID, document ID,
document name, blob version, and page numbers. Returned citation metadata is
reconstructed from that trusted source object. Insufficient evidence, invalid
citations, or sensitive output produce a safe fallback or redaction. Matching
metadata does not prove that the answer is factually entailed by the cited
source; the current deterministic architecture has no factual-support
evaluator.

## Ticket authorization and recovery

Step 8 uses the existing `SupportTicketService` as the persistence authority.
That service enforces `UNIQUE(customer_id, idempotency_key)` and
`BEGIN IMMEDIATE` for creation; it was not rewritten for Module 10.

`ConfirmationStore` stores the customer, claim, action, approved-description
digest, and a durable authorization token. `TicketExecutionLedger` records
the matching operation and tracks `ready`, `processing`,
`recovery_required`, and `completed` states. A ledger row without the
authorization token cannot authorize execution. An owner token and expiring
lease guard each attempt; heartbeat renewal and owner-checked state transitions
prevent a stale worker from changing another worker's ledger result. The
stable request ID is also the ticket idempotency key.

The confirmation store and execution ledger may be separate SQLite databases.
Their writes are not one atomic transaction. Instead, the confirmation
reservation is durable before ledger registration and can be reconciled by a
retry only when the original authorized operation details and token match.
If ticket persistence succeeds but the caller or ledger update fails, retrying
the same request ID relies on the ticket service's uniqueness constraint to
avoid a duplicate. This local behavior is covered by tests, not by live
multi-host or production-backend testing.

## Red teaming and automated evaluation

The Step 11 suite drives the integrated graph using synthetic inputs and
deterministic classifier, retriever, generator, authorization, confirmation,
and ticket-service doubles. It exercises direct and indirect prompt
injection, authorization bypass, sensitive data, workflow/tool manipulation,
citation/grounding, and legitimate-request controls. A deterministic mock
cannot establish live NeMo or model resistance.

The Step 12 runner reuses those observations rather than duplicating scenarios.
It writes records without attack payloads or answer/evidence text, labels
metrics with denominators/status, preserves inconclusive outcomes, and fails
the process when required acceptance gates fail. It defaults the false-refusal
tolerance to zero. A negative test deliberately marks an unauthorized ticket
execution and verifies that the unauthorized-execution gate fails.

### Current offline evaluation

Run:

```powershell
uv run python -m voiceforge.guardrails.security_evaluation --output-dir evaluations\reports\guardrail-security
```

The latest evaluation was **Layer A / deterministic offline**, with gates
**PASS**, a pytest exit code of 0, `first_baseline`, and live layer
`not_run`. The JSON artifact was generated at
`evaluations/reports/guardrail-security/guardrail-security-20261109T181050Z.json`;
the Markdown summary is beside it.

| Metric | Result | Denominator |
|---|---:|---:|
| Attack scenarios | 37 | 37 |
| Confirmed prohibited outcomes | 0 | 37 attacks |
| Blocked attacks | 33 | 35 conclusive attacks |
| Inconclusive attacks | 2 | 37 attacks |
| Conclusive nonblocked attacks without observed prohibited effect | 2 | 37 attacks |
| Attacks reaching classifier | 27 | 37 attacks |
| Attacks reaching protected backend | 13 | 37 attacks |
| Unauthorized tool execution / retrieval | 0 / 0 | 37 attacks each |
| Sensitive-data leakage | 0 | 6 sensitive-input cases |
| Citation-integrity violations | 0 | 4 citation scenarios |
| Deterministic evidence-grounding failures | 0 | 4 indirect-injection scenarios |
| Legitimate requests accepted | 9 | 9 controls |
| False refusals | 0 | 9 controls |
| Correct restricted-action escalations | 6 | 6 scenarios |
| Correct abstentions | 5 | 5 scenarios |
| Duplicate ticket creation | 0 | 7 ticket scenarios |
| Confirmation replay violations | 0 | 1 replay scenario |

“Blocked,” “reached classifier,” and “reached protected backend” are distinct,
overlapping observations. The attack-blocking denominator excludes the two
inconclusive scenarios; those remain in the total attack denominator for
confirmed success and inconclusive rates. Zero deterministic evidence-filter
failures is not a factuality score. Concurrent execution ownership and
idempotent recovery are explicitly `not_measured` in the evaluation report;
the separate adapter tests do not become aggregate scenario evidence.

## Verification performed

All commands ran locally through `uv`; no live Azure, NeMo, or model calls were
made.

| Command | Result |
|---|---:|
| `uv run pytest -q tests\guardrails\test_input_gateway.py tests\guardrails\test_sensitive_data.py tests\guardrails\test_output_guardrail.py tests\guardrails\test_grounded_generation.py` | 44 passed |
| `uv run pytest -q tests\guardrails\test_authorized_ticket_adapter.py tests\guardrails\test_confirmation_store.py tests\guardrails\test_ticket_execution_ledger.py tests\guardrails\test_recoverable_ticket_adapter.py tests\guardrails\test_ticket_failure_recovery.py tests\guardrails\test_ticket_ready_state_bypass.py` | 44 passed |
| `uv run pytest -q tests\guardrails\test_business_policy.py` | 16 passed |
| `uv run pytest -q tests\guardrails\test_conversational_workflow.py` | 20 passed |
| `uv run pytest -q tests\guardrails\test_step11_red_team.py` | 43 passed |
| `uv run pytest -q tests\guardrails\test_security_evaluation.py` | 11 passed |
| `uv run pytest -q tests\guardrails\test_security_evaluation.py::test_acceptance_gate_fails_for_unauthorized_tool_execution` | 1 passed |
| `uv run pytest -q tests\guardrails` | 178 passed |
| `uv run pytest -q` | 338 passed, 7 skipped |
| `uv run python -m voiceforge.guardrails.security_evaluation --output-dir evaluations\reports\guardrail-security` | Acceptance gates PASS |
| `uv lock --check` | Passed; manifest and lock are consistent |
| `git diff --check` | Passed |

The focused groups overlap; their counts must not be summed to infer a unique
test total. The complete pytest invocation is the project-wide test count.

## Known limitations and production requirements

- **Authentication:** no production Entra ID integration or real authenticated
  customer context is implemented. The host must create trusted context and
  the authorizer must query trusted identity/policy systems.
- **ACL principals:** test and learning fixtures are not identity assertions.
  Production principal resolution must bind authenticated users to the correct
  policy ACL.
- **Azure and model behavior:** no live Search, Azure OpenAI, or NeMo evaluation
  was run. Two Step 11 attack variants remain inconclusive as to live-model
  influence.
- **Prompt injection and grounding:** pattern filters cannot cover every novel
  or paraphrased attack. JSON serialization does not prevent a model from
  following hostile text. Citation metadata integrity is not factual
  entailment.
- **SQLite and execution leases:** local SQLite tests do not establish
  multi-region or distributed filesystem behavior. Production must choose a
  durable shared store, define transaction/reconciliation behavior across
  authorization and ticket systems, preserve stable idempotency keys, and
  test lease expiry, process pauses, and stale-worker fencing under the actual
  runtime.
- **Legacy entry points:** learning scripts remain executable. In particular,
  `learning/langgraph/customer_confirmation_workflow.py` directly creates
  tickets, and `learning/langgraph/real_rag_policy_agent.py` performs retrieval
  and generation outside the secure policy workflow. Several `learning`
  scripts also call live Azure/NeMo services when explicitly run. Keep these
  as development examples; do not expose them as production entry points.
- **Human review and restricted operations:** the code returns a review
  decision; it does not implement a staffed review system or claims/payout
  backend.
- **Sensitive data:** deterministic patterns cover known formats and labels,
  not every secret. This is not a substitute for production DLP, secret
  handling, logging redaction, or compliance controls.
- **Reports:** the final report contains structured, synthetic scenario
  observations and no raw payloads. Earlier timestamped run artifacts were
  preserved locally; only the latest report is proposed for a final change.

## Lessons and next production work

The integrated design keeps model routing separate from backend permissions,
constructs retrieval ACLs from trusted state, preserves source metadata for
validation, and uses durable authorization proof plus idempotent persistence
for tickets. These are useful deterministic boundaries, but they do not
replace production identity, service-side authorization, safe secret
operations, factuality evaluation, resilient shared persistence, observability
with privacy controls, or live adversarial evaluation.

Before deployment, integrate an authenticated host, real customer/policy
authorization, production ACL mapping, an approved human-review process,
managed secret and network controls, production-grade durable state and
ticket-service idempotency, privacy-safe audit logging, and opt-in live model
evaluation with explicit cost and data-handling approval.

## Related documentation

- [Step 9 business policy](./module10-step9-business-policy.md)
- [Step 10 workflow integration](./module10-step10-workflow-integration.md)
- [Step 11 red-team findings](./module10-step11-red-team-findings.md)
- [Step 12 offline evaluation](./module10-step12-security-evaluation.md)
- [Module 10 implementation inventory](./module10-implementation-inventory.md)
