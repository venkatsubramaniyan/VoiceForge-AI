# Module 10 Implementation Inventory

This inventory describes the code and artifacts in the current worktree. Files
under `learning/` are educational examples, not production entry points.

## Secure workflow source

All files below are under `src/voiceforge/guardrails/`. Shared RAG code is
identified separately.

| File | Purpose | Upstream / downstream |
|---|---|---|
| `authorized_ticket_adapter.py` | Earlier confirmation-callback ticket adapter retained for compatibility and focused tests. | Uses `tool_guardrail.TicketCreator`; not the Step 10 execution path. |
| `business_policy.py` | Defines action IDs, trusted context, deterministic authorization, and the only supported policy/ticket execution routes. | Uses trusted authorizer/reader protocols and Step 8 confirmation, ledger, and recoverable adapter. |
| `confirmation_store.py` | SQLite confirmation decisions, exact-description digest, one-time reservation, and durable operation authorization token. | Used by `recoverable_ticket_adapter.py`; no transaction spans a separate ledger database. |
| `conversational_workflow.py` | LangGraph entry point, NeMo response adapter, trusted context plumbing, deterministic routes, response validation. | Calls input gateway, policy executor, guarded RAG, and ticket authorization boundary. |
| `evidence_guardrail.py` | Quarantines retrieved evidence matching recognized document-instruction patterns while preserving accepted metadata. | Called by `guarded_rag.py`; consumes `RetrievedEvidence`. |
| `guarded_rag.py` | Defines retriever/generator protocols, applies evidence filtering, skips generation when nothing is accepted. | Called by `guarded_response.py` and the secure workflow. |
| `guarded_response.py` | Converts guarded RAG and output-validation results into safe responses and trusted citations. | Uses guarded RAG and `output_guardrail.py`; consumed by policy workflow. |
| `input_gateway.py` | Blocks recognized secret/injection input or forwards sanitized text. | Runs `sensitive_data.py` and `prompt_injection.py` before classifier/downstream callback. |
| `output_guardrail.py` | Requires sufficient evidence, validates complete citation metadata, and blocks/redacts recognized sensitive output. | Uses `sensitive_data.py` and `RetrievedEvidence`; called by guarded response. |
| `prompt_injection.py` | Deterministic direct-input and retrieved-document pattern detection, normalization, narrow quote-discussion sanitization. | Used by input gateway and evidence guardrail. |
| `recoverable_ticket_adapter.py` | Performs trusted claim check, durable confirmation reservation, ledger registration/acquisition, lease heartbeat, ticket persistence, and owner-checked completion/recovery. | Uses `ConfirmationStore`, `TicketExecutionLedger`, and existing ticket-service protocol. |
| `retrieval_guardrail.py` | Earlier text-only retrieved-chunk filtering helper. | Kept for focused/learning compatibility; the evidence-aware path uses `evidence_guardrail.py`. |
| `security_evaluation.py` | Pydantic result schemas, scenario-derived metrics, acceptance gates, baseline comparison, Markdown/JSON report generation, and CLI. | Runs `tests/guardrails/test_step11_red_team.py`; does not call Azure or live models. |
| `sensitive_data.py` | Detects selected labeled authentication secrets and redacts valid card numbers. | Used by input and output guardrails. |
| `ticket_execution_ledger.py` | SQLite ledger schema/migration, durable authorization matching, processing leases, owner tokens, stale-attempt recovery, fenced state updates. | Used by recoverable ticket adapter; `SupportTicketService` remains persistence source of truth. |
| `tool_guardrail.py` | Trusted ticket context and ticket service protocol; earlier callback-based authorization helper. | Used by ticket adapters; construction of trusted context belongs to the host. |

## Shared RAG source

These are shared Module 9 RAG components used by Module 10. Only
`generation.py` was changed for the Step 11 evidence-as-data remediation.

| File | Module 10 role | Dependencies |
|---|---|---|
| `src/voiceforge/rag/acl.py` | Escapes and builds required Azure AI Search ACL filters from trusted principals. | Called by retrieval service. |
| `src/voiceforge/rag/retrieval.py` | Hybrid Azure AI Search retrieval with required ACL filter and pre-filter mode. | Azure Search/OpenAI clients, `acl.py`, evidence models. |
| `src/voiceforge/rag/models.py` | Pydantic schemas for retrieved evidence, grounded answers, and citations. | Shared by retrieval, generation, and guardrails. |
| `src/voiceforge/rag/generation.py` | Module 9 generator interface; serializes evidence as JSON data separate from trusted system instructions and reconstructs source metadata. | OpenAI-compatible client, Pydantic models. Public `generate(question, evidence)` signature is preserved. |
| `src/voiceforge/rag/correctness.py` | Existing correctness utilities; not changed or used as a model factual-support evaluator by this step. | Existing RAG evaluation workflow. |
| `src/voiceforge/rag/evaluation.py` | Existing RAG evaluation utilities; not used by the offline security runner. | Existing RAG evaluation workflow; may require live Azure configuration depending on the selected entry point. |

## Guardrail tests

All files are under `tests/guardrails/`.

| File | Coverage |
|---|---|
| `test_authorized_ticket_adapter.py` | Trusted ownership/confirmation checks and compatibility adapter behavior. |
| `test_business_policy.py` | Allowed reads, authentication/ownership, human review, unknown action denial, and Step 8 execution enforcement. |
| `test_confirmation_store.py` | Approval, rejection, consumption, replay, exact-description binding, reservation matching, and non-destructive schema migration. |
| `test_conversational_workflow.py` | Integrated LangGraph routes, gateway ordering, trusted authorization context, protected backend invocation, guarded RAG, and response behavior. |
| `test_grounded_generation.py` | Generator call shape, structured evidence-as-data formatting, trusted/untrusted message separation, and citation behavior. |
| `test_input_gateway.py` | Secret blocking, payment-card redaction, allowed requests, and downstream suppression. |
| `test_output_guardrail.py` | Evidence sufficiency, complete citation metadata checks, and sensitive output controls. |
| `test_recoverable_ticket_adapter.py` | Authorized execution, pre/post-persistence failure recovery, replay, stale processing, ownership, and competing attempts. |
| `test_security_evaluation.py` | Metric denominators, inconclusive handling, baseline comparison, privacy-safe reports, unique paths, and security-gate failures including unauthorized execution. |
| `test_sensitive_data.py` | Positive secret/card cases and ordinary-number negative controls. |
| `test_step11_red_team.py` | Integrated synthetic attacks and legitimate controls; exports structured observations without raw payloads. |
| `test_ticket_execution_ledger.py` | Ledger migration, authorization requirements, ownership/lease transitions, and completion fencing. |
| `test_ticket_failure_recovery.py` | Recovery and ticket persistence failure scenarios. |
| `test_ticket_ready_state_bypass.py` | Ensures unconfirmed `ready`/`recovery_required` records cannot authorize ticket creation. |

The project-wide verification commands and exact current counts are in
`module10-guardrails-complete-summary.md`.

## Learning and integration examples

### `learning/guardrails/`

| File | Role | Execution boundary |
|---|---|---|
| `azure_embedding_smoke.py` | Azure embedding connectivity smoke check. | Live Azure call; not run in this assignment. |
| `insurance_intents.co` | NeMo/Colang insurance-intent response flows, including restricted-operation responses. | Configuration input; response mapping is not authorization. |
| `nemo_config_check.py` | Validates NeMo Azure endpoint/model configuration without making an LLM request. | Reads local `.env`; not run because no live configuration validation was needed. |
| `nemo_embedding_config.py` | Builds and asserts an embeddings-only NeMo configuration. | Local configuration check; reads `.env`. |
| `nemo_embedding_provider_smoke.py` | Invokes NeMo embedding provider and checks vector dimensions. | Live provider call; not run. |
| `nemo_intent_matching.py` | Runs configured NeMo intent matching through the input gateway. | Live Azure/NeMo call; not run. |
| `nemo_live_smoke.py` | Sends a request through a live NeMo rail after the input gateway. | Live model call; not run. |
| `real_guarded_rag_integration.py` | Creates Azure Search/OpenAI RAG services and exercises evidence filtering/citations. | Live Azure calls and development `VOICEFORGE_EVAL_PRINCIPALS`; not run. |
| `real_safe_rag_integration.py` | Exercises the live safe response pipeline through the input gateway. | Imports the live service builder; not run. |
| `first_insurance_guardrail/config.yml` | Minimal NeMo model configuration. | Requires valid local configuration for live use. |
| `first_insurance_guardrail/main.co` | Initial insurance prompt/response flow demonstration. | Learning artifact, not policy enforcement. |

### Legacy LangGraph learning workflows

The following existing Module 9 examples remain runnable but are not the
Module 10 entry point:

- `learning/langgraph/customer_confirmation_workflow.py` directly invokes
  ticket persistence and does not use the Step 10 secure graph.
- `learning/langgraph/real_rag_policy_agent.py` performs retrieval and
  generation outside the Step 9 business-policy and Step 10 guarded workflow.
- Other approval, ticket, checkpoint, failure-recovery, and multi-agent
  experiments under `learning/langgraph/` are isolated demonstrations. Their
  names include `validated_support_ticket_experiment.py`,
  `integrated_approval_lifecycle.py`, `crash_recovery_experiment.py`, and
  `multi_agent_ticket_integration.py`.

Do not expose learning scripts as production entry points. Some use local
SQLite databases, test principals, or Azure services, and several predate the
secure workflow.

## Configuration and dependencies

| File | Role / review result |
|---|---|
| `pyproject.toml` | Adds the direct, pinned dependency `nemoguardrails==0.24.1`; existing Python requirement remains `>=3.12`. |
| `uv.lock` | Resolver-generated transitive lock additions for NeMo Guardrails; `uv lock --check` passes. No indiscriminate dependency upgrade was performed in this assignment. |
| `.env.example` | Safe blank-key template for existing STT/Azure variables and the `VOICEFORGE_*` learning integration settings. Contains no credentials and no `OPENAI_API_KEY` variable. |
| `.env` | Local-only file; ignored by `.gitignore`. Its contents were not read or printed. |
| `learning/guardrails/insurance_intents.co` and NeMo config files | Static routing/model configuration examples; not a trusted authorization source. |

The direct dependency addition is NeMo Guardrails 0.24.1. The lockfile adds
the resolved NeMo dependency graph, including aiohappyeyeballs, aiohttp,
aiohttp-retry, aiosignal, dataclasses-json, frozenlist, lark, marshmallow,
multidict, mypy-extensions, nest-asyncio, prompt-toolkit, propcache,
simpleeval, typing-inspect, wcwidth, and yarl. Existing package versions
remain governed by the checked lockfile.

## Evaluation artifacts

The runner is `src/voiceforge/guardrails/security_evaluation.py`. It writes a
uniquely named JSON schema-validated report and concise Markdown summary under
`evaluations/reports/guardrail-security/`. The latest verified pair is:

- `guardrail-security-20261109T181050Z.json`
- `guardrail-security-20261109T181050Z.md`

Earlier artifact pairs `guardrail-security-20261109T174554Z.*`,
`guardrail-security-20261109T174959Z.*`,
`guardrail-security-20261109T175251Z.*`, and
`guardrail-security-20261109T180357Z.*` were preserved as local intermediate
runs. They are not recommended for the final commit; use the latest pair.
Current reports omit raw attack payloads, generated answers, retrieved text,
and customer identifiers.

## Documentation map

- `README.md` — project status, Module 10 capability summary, local commands,
  limitations, and links to detailed docs.
- `docs/module10-step9-business-policy.md` — Step 9 deterministic action policy.
- `docs/module10-step10-workflow-integration.md` — Step 10 graph wiring and
  trust boundaries.
- `docs/module10-step11-red-team-findings.md` — adversarial findings,
  remediation, metrics, and model limitations.
- `docs/module10-step12-security-evaluation.md` — offline runner, metrics,
  acceptance gates, and baseline usage.
- `docs/module10-guardrails-complete-summary.md` — final architecture,
  all-step status, actual verification, findings, and production limitations.
- `docs/module10-implementation-inventory.md` — this component and artifact
  inventory.

## Git and secret review

No files were staged, committed, pushed, or deployed. The focused scan for
literal credential assignments in source/config/documentation matched no
files; secret values were not printed. `.env` is ignored, the example file is
blank and safe to share, and no `OPENAI_API_KEY` setting was added. Review the
current `git status` before staging; this worktree includes unrelated and
previously accumulated Module 10 changes that must not be staged by a broad
`git add .`.
