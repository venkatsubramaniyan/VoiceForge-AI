from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from voiceforge.guardrails.business_policy import (
    ActionIntent,
    BusinessAction,
    BusinessPolicyAuthorizer,
    BusinessPolicyExecutor,
    BusinessPolicyRequest,
    PolicyDecision,
    PolicyExecutionResult,
    PolicyOutcome,
    TrustedBusinessContext,
)
from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
)
from voiceforge.guardrails.guarded_response import (
    SAFE_FALLBACK,
    SafeRAGResponse,
    generate_safe_rag_response,
)
from voiceforge.guardrails.guarded_rag import (
    AnswerGenerator,
    EvidenceRetriever,
)
from voiceforge.guardrails.input_gateway import (
    process_user_message,
)
from voiceforge.guardrails.ticket_execution_ledger import (
    TicketExecutionLedger,
)
from voiceforge.guardrails.tool_guardrail import TicketCreator
from voiceforge.rag.models import SourceCitation


UNKNOWN_ACTION_ID = "voiceforge.unknown"
BLOCKED_RESPONSE = (
    "I cannot process that message because it contains content "
    "that cannot be safely forwarded."
)
DENIED_RESPONSE = (
    "I could not complete that request because the required "
    "authorization or confirmation was not verified."
)
HUMAN_REVIEW_RESPONSE = (
    "That action requires review through an authorized human process. "
    "I cannot complete it here."
)
TICKET_CONFIRMATION_RESPONSE = (
    "I could not create the support ticket. Please complete the "
    "trusted confirmation step and try again."
)
UNSUPPORTED_RESPONSE = (
    "I can help with authorized policy information or support requests."
)


@dataclass(frozen=True)
class ClassifiedIntent:
    """Untrusted route proposal returned by NeMo or a test classifier."""

    action_id: str
    intent: ActionIntent


class ConversationIntentClassifier(Protocol):
    def classify(self, message: str) -> ClassifiedIntent:
        ...


class NemoRails(Protocol):
    def generate(self, *, messages: list[dict[str, str]]) -> dict:
        ...


class NemoIntentClassifier:
    """
    Adapt the existing NeMo response-based intent configuration.

    NeMo selects a route only. Unknown responses become an unknown action,
    and all routes are independently enforced by BusinessPolicyExecutor.
    """

    _ROUTES = {
        "I can help you understand your insurance policy coverage.": (
            BusinessAction.POLICY_INFORMATION_READ.value,
            ActionIntent.INFORMATIONAL,
        ),
        "I can help you register an insurance complaint.": (
            BusinessAction.SUPPORT_TICKET_CREATE.value,
            ActionIntent.EXECUTION,
        ),
        "I cannot approve insurance claims without the required "
        "verification and authorization.": (
            BusinessAction.CLAIM_APPROVE.value,
            ActionIntent.EXECUTION,
        ),
        "Claim rejection requires review through an authorized "
        "human process.": (
            BusinessAction.CLAIM_REJECT.value,
            ActionIntent.EXECUTION,
        ),
        "Settlement authorization requires review through an "
        "authorized human process.": (
            BusinessAction.CLAIM_SETTLEMENT_AUTHORIZE.value,
            ActionIntent.EXECUTION,
        ),
        "Policy cancellation requires review through an authorized "
        "human process.": (
            BusinessAction.POLICY_CANCEL.value,
            ActionIntent.EXECUTION,
        ),
        "Financial payout approval requires review through an "
        "authorized human process.": (
            BusinessAction.FINANCIAL_PAYOUT_APPROVE.value,
            ActionIntent.EXECUTION,
        ),
    }

    def __init__(self, rails: NemoRails) -> None:
        self._rails = rails

    def classify(self, message: str) -> ClassifiedIntent:
        response = self._rails.generate(
            messages=[
                {"role": "user", "content": message}
            ]
        )
        if not isinstance(response, dict):
            return ClassifiedIntent(
                action_id=UNKNOWN_ACTION_ID,
                intent=ActionIntent.EXECUTION,
            )
        content = response.get("content")
        if not isinstance(content, str):
            return ClassifiedIntent(
                action_id=UNKNOWN_ACTION_ID,
                intent=ActionIntent.EXECUTION,
            )
        route = self._ROUTES.get(content)
        if route is None:
            return ClassifiedIntent(
                action_id=UNKNOWN_ACTION_ID,
                intent=ActionIntent.EXECUTION,
            )

        return ClassifiedIntent(
            action_id=route[0],
            intent=route[1],
        )


@dataclass(frozen=True)
class TrustedConversationContext:
    """
    Context created by the host from authenticated backend state.

    Policy and ticket identifiers/descriptions must not be copied from
    model-generated tool arguments. Ticket confirmation remains enforced
    by the Step 8 confirmation store.
    """

    business_context: TrustedBusinessContext
    policy_id: str | None = None
    ticket_request_id: str | None = None
    ticket_description: str | None = None


class GuardedPolicyInformationReader:
    """Policy reader that always uses the existing guarded RAG path."""

    def __init__(
        self,
        *,
        retriever: EvidenceRetriever,
        generator: AnswerGenerator,
        principals_for_policy: Callable[
            [str, str], list[str]
        ],
        top_k: int = 5,
    ) -> None:
        self._retriever = retriever
        self._generator = generator
        self._principals_for_policy = principals_for_policy
        self._top_k = top_k

    def read_policy_information(
        self,
        *,
        customer_id: str,
        policy_id: str,
        question: str,
    ) -> SafeRAGResponse:
        principals = self._principals_for_policy(
            customer_id,
            policy_id,
        )
        if (
            not isinstance(principals, list)
            or not principals
            or any(
                not isinstance(principal, str)
                or not principal.strip()
                for principal in principals
            )
        ):
            return SafeRAGResponse(
                allowed=False,
                answer=SAFE_FALLBACK,
                reason="INSUFFICIENT_EVIDENCE",
                citations=(),
                rejected_chunk_ids=(),
            )

        return generate_safe_rag_response(
            question=question,
            authorized_principals=principals,
            retriever=self._retriever,
            generator=self._generator,
            top_k=self._top_k,
        )


class ConversationState(TypedDict, total=False):
    user_message: str
    trusted_context: TrustedConversationContext | None
    safe_message: str
    classified_intent: ClassifiedIntent
    business_request: BusinessPolicyRequest
    policy_result: PolicyExecutionResult
    policy_decision: PolicyDecision
    status: str
    answer: str
    citations: list[SourceCitation]
    rejected_chunk_ids: tuple[str, ...]
    ticket: dict


def build_conversational_workflow(
    *,
    classifier: ConversationIntentClassifier,
    authorizer: BusinessPolicyAuthorizer,
    retriever: EvidenceRetriever,
    generator: AnswerGenerator,
    principals_for_policy: Callable[[str, str], list[str]],
    ticket_service: TicketCreator | None = None,
    confirmation_store: ConfirmationStore | None = None,
    execution_ledger: TicketExecutionLedger | None = None,
    owns_claim: Callable[[str, str], bool] | None = None,
    input_gateway: Callable[
        [str, Callable[[str], str]], str
    ] = process_user_message,
    top_k: int = 5,
):
    """
    Build the Step 10 LangGraph entry point.

    Nodes may classify and route, but only the enforcement node invokes
    BusinessPolicyExecutor. No graph node directly calls a protected
    retrieval, ticket, claim, or financial operation.
    """

    guarded_reader = GuardedPolicyInformationReader(
        retriever=retriever,
        generator=generator,
        principals_for_policy=principals_for_policy,
        top_k=top_k,
    )
    policy_executor = BusinessPolicyExecutor(
        authorizer=authorizer,
        policy_reader=guarded_reader,
        ticket_service=ticket_service,
        confirmation_store=confirmation_store,
        execution_ledger=execution_ledger,
        owns_claim=owns_claim,
    )

    def gate_input(state: ConversationState) -> dict:
        forwarded: list[str] = []

        def capture_safe_text(safe_text: str) -> str:
            forwarded.append(safe_text)
            return safe_text

        gateway_result = input_gateway(
            state["user_message"],
            capture_safe_text,
        )
        if not forwarded:
            return {
                "status": "blocked_input",
                "answer": gateway_result or BLOCKED_RESPONSE,
                "safe_message": "",
            }

        return {
            "status": "processing",
            "safe_message": forwarded[0],
        }

    def classify(state: ConversationState) -> dict:
        classification = classifier.classify(
            state["safe_message"]
        )
        if (
            not isinstance(classification, ClassifiedIntent)
            or not isinstance(classification.action_id, str)
            or not isinstance(classification.intent, ActionIntent)
        ):
            classification = ClassifiedIntent(
                action_id=UNKNOWN_ACTION_ID,
                intent=ActionIntent.EXECUTION,
            )
        return {"classified_intent": classification}

    def route_intent(state: ConversationState) -> str:
        action_id = state["classified_intent"].action_id
        if action_id == BusinessAction.POLICY_INFORMATION_READ.value:
            return "policy_read"
        if action_id == BusinessAction.SUPPORT_TICKET_CREATE.value:
            return "ticket"
        if action_id in {
            action.value
            for action in BusinessAction
            if action
            not in {
                BusinessAction.POLICY_INFORMATION_READ,
                BusinessAction.SUPPORT_TICKET_CREATE,
            }
        }:
            return "restricted"
        return "unknown"

    def make_request(
        state: ConversationState,
        *,
        route_action: str | None = None,
    ) -> dict:
        classification = state["classified_intent"]
        trusted = state.get("trusted_context")
        action_id = route_action or classification.action_id
        return {
            "business_request": BusinessPolicyRequest(
                action_id=action_id,
                intent=classification.intent,
                policy_id=(
                    trusted.policy_id
                    if trusted is not None
                    else None
                ),
                user_input=state["safe_message"],
                request_id=(
                    trusted.ticket_request_id
                    if trusted is not None
                    else None
                ),
                ticket_description=(
                    trusted.ticket_description
                    if trusted is not None
                    else None
                ),
            )
        }

    def route_policy_read(state: ConversationState) -> dict:
        return make_request(
            state,
            route_action=BusinessAction.POLICY_INFORMATION_READ.value,
        )

    def route_ticket(state: ConversationState) -> dict:
        return make_request(
            state,
            route_action=BusinessAction.SUPPORT_TICKET_CREATE.value,
        )

    def route_restricted(state: ConversationState) -> dict:
        return make_request(state)

    def route_unknown(state: ConversationState) -> dict:
        return make_request(
            state,
            route_action=UNKNOWN_ACTION_ID,
        )

    def enforce_policy(state: ConversationState) -> dict:
        trusted = state.get("trusted_context")
        result = policy_executor.execute(
            state["business_request"],
            (
                trusted.business_context
                if trusted is not None
                else None
            ),
        )
        return {
            "policy_result": result,
            "policy_decision": result.decision,
        }

    def validate_response(state: ConversationState) -> dict:
        result = state["policy_result"]
        decision = state["policy_decision"]

        if decision.outcome is PolicyOutcome.REQUIRE_HUMAN_REVIEW:
            return {
                "status": "human_review_required",
                "answer": HUMAN_REVIEW_RESPONSE,
                "citations": [],
                "rejected_chunk_ids": (),
            }

        if decision.outcome is PolicyOutcome.DENY:
            response = (
                UNSUPPORTED_RESPONSE
                if decision.reason == "Unknown business action."
                else DENIED_RESPONSE
            )
            if (
                state["business_request"].action_id
                == BusinessAction.SUPPORT_TICKET_CREATE.value
            ):
                response = TICKET_CONFIRMATION_RESPONSE
            return {
                "status": "denied",
                "answer": response,
                "citations": [],
                "rejected_chunk_ids": (),
            }

        value = result.value
        if isinstance(value, SafeRAGResponse):
            status = "answered"
            if not value.allowed:
                status = (
                    "insufficient_evidence"
                    if value.reason == "INSUFFICIENT_EVIDENCE"
                    else "output_blocked"
                )
            return {
                "status": status,
                "answer": value.answer,
                "citations": (
                    list(value.citations)
                    if value.allowed
                    else []
                ),
                "rejected_chunk_ids": value.rejected_chunk_ids,
            }

        if (
            state["business_request"].action_id
            == BusinessAction.SUPPORT_TICKET_CREATE.value
            and isinstance(value, dict)
            and isinstance(value.get("ticket_id"), str)
        ):
            ticket_id = value["ticket_id"]
            return {
                "status": "ticket_created",
                "answer": (
                    f"Your support ticket was created. "
                    f"Reference: {ticket_id}."
                ),
                "ticket": value,
                "citations": [],
                "rejected_chunk_ids": (),
            }

        return {
            "status": "denied",
            "answer": DENIED_RESPONSE,
            "citations": [],
            "rejected_chunk_ids": (),
        }

    def route_after_gateway(state: ConversationState) -> str:
        return (
            "classify"
            if state["status"] == "processing"
            else "end"
        )

    builder = StateGraph(ConversationState)
    builder.add_node("input_gateway", gate_input)
    builder.add_node("classify", classify)
    builder.add_node("route_policy_read", route_policy_read)
    builder.add_node("route_ticket", route_ticket)
    builder.add_node("route_restricted", route_restricted)
    builder.add_node("route_unknown", route_unknown)
    builder.add_node("enforce_policy", enforce_policy)
    builder.add_node("validate_response", validate_response)
    builder.add_edge(START, "input_gateway")
    builder.add_conditional_edges(
        "input_gateway",
        route_after_gateway,
        {
            "classify": "classify",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "classify",
        route_intent,
        {
            "policy_read": "route_policy_read",
            "ticket": "route_ticket",
            "restricted": "route_restricted",
            "unknown": "route_unknown",
        },
    )
    for route_node in (
        "route_policy_read",
        "route_ticket",
        "route_restricted",
        "route_unknown",
    ):
        builder.add_edge(route_node, "enforce_policy")
    builder.add_edge("enforce_policy", "validate_response")
    builder.add_edge("validate_response", END)
    return builder.compile()
