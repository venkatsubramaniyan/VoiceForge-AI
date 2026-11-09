# Module 10, Step 10 — Guarded Workflow Integration

`voiceforge.guardrails.conversational_workflow.build_conversational_workflow`
creates the Step 10 LangGraph entry point. Its sequence is:

1. Run the existing input gateway. Blocked secrets and recognized prompt
   injection stop before classification; redacted card data continues only
   in sanitized form.
2. Classify sanitized text through the injected classifier. The
   `NemoIntentClassifier` adapts the existing NeMo response flows into
   explicit action IDs. Unrecognized or malformed responses map to an
   unknown action.
3. Route in LangGraph to a policy-read, support-ticket, restricted, or
   unknown request builder.
4. Send every route to `BusinessPolicyExecutor.execute`. No route node calls
   a protected service directly.
5. Policy reads use the executor's injected
   `GuardedPolicyInformationReader`, which resolves ACL principals through a
   trusted callback and invokes the existing guarded RAG and output
   validation path.
6. Ticket requests use Step 8's recoverable ticket adapter. Request ID,
   ticket description, customer, claim, and confirmation context come from
   trusted application state, not classifier output. Missing confirmation
   results in a denial; the graph never creates approval.
7. Restricted actions return a fixed human-review response without invoking
   a claim, cancellation, or payout backend.

NeMo classification and LangGraph routing are advisory only. Neither can
authorize access. NeMo response-to-route mapping is deliberately exact and
unknown responses fail closed; this mapping does not replace business-policy
checks.

## Legacy examples

`learning/langgraph/customer_confirmation_workflow.py` and
`learning/langgraph/real_rag_policy_agent.py` remain unchanged learning
examples. The former directly calls `SupportTicketService.create_ticket`;
the latter retrieves and generates without the Step 9 executor/guarded RAG.
Do not expose either script as a production entry point. Use the new
conversational workflow, and migrate or disable those legacy entry points
before production deployment.

No Azure connections, real identity provider, human-review workflow, or
live ticket backend is configured by this module. The host must inject the
trusted authorizer, ACL-principal resolver, Step 8 ticket dependencies, and
NeMo classifier configuration.
