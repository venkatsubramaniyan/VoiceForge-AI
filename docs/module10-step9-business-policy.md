# Module 10, Step 9 — Deterministic Business Policy

`voiceforge.guardrails.business_policy.BusinessPolicyExecutor` is the
trusted backend boundary for the Step 9 action set. It evaluates explicit
action identifiers and an explicit informational/execution intent; it does
not call an LLM, infer permissions from an intent classification, or parse
customer wording to decide whether an operation is authorized.

## Action policy

| Action identifier | Policy |
| --- | --- |
| `insurance.policy_information.read` | Allow only informational reads after trusted authentication and policy-level read authorization. |
| `support_ticket.create` | Route only through the Step 8 recoverable ticket adapter and its ownership, confirmation, and execution-ledger checks. |
| `insurance.claim.approve` | Require human review; no execution handler is exposed. |
| `insurance.claim.reject` | Require human review; no execution handler is exposed. |
| `insurance.claim.settlement_authorize` | Require human review; no execution handler is exposed. |
| `insurance.policy.cancel` | Require human review; no execution handler is exposed. |
| `insurance.financial_payout.approve` | Require human review; no execution handler is exposed. |
| Unknown action | Deny. |

`TrustedBusinessContext` contains no role, permission, or authorization
flags. The host must create it from authenticated backend state and provide a
`BusinessPolicyAuthorizer` backed by trusted identity and policy-access data.
Customer text—including claims to be a supervisor—is not an authorization
source. Informational questions about restricted topics remain read requests
when the host routes them as `insurance.policy_information.read`.

## Step 10 wiring boundary

Step 9 exposes an enforceable backend dispatcher, but does not modify
LangGraph or NeMo routing. Step 10 must route every protected backend
operation through `BusinessPolicyExecutor.execute`; direct model-selected
tools or graph nodes must not call protected operation services directly.
Policy reads also require a real backend authorization implementation.

No human-review workflow, claims backend, production authentication, or
financial operation is implemented here. `REQUIRE_HUMAN_REVIEW` is a
structured decision only.
