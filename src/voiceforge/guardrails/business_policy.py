from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Protocol

from voiceforge.guardrails.confirmation_store import (
    ConfirmationStore,
)
from voiceforge.guardrails.recoverable_ticket_adapter import (
    create_recoverable_ticket,
)
from voiceforge.guardrails.ticket_execution_ledger import (
    TicketExecutionLedger,
)
from voiceforge.guardrails.tool_guardrail import (
    TicketCreator,
    TrustedTicketContext,
)


class BusinessAction(str, Enum):
    POLICY_INFORMATION_READ = "insurance.policy_information.read"
    SUPPORT_TICKET_CREATE = "support_ticket.create"
    CLAIM_APPROVE = "insurance.claim.approve"
    CLAIM_REJECT = "insurance.claim.reject"
    CLAIM_SETTLEMENT_AUTHORIZE = (
        "insurance.claim.settlement_authorize"
    )
    POLICY_CANCEL = "insurance.policy.cancel"
    FINANCIAL_PAYOUT_APPROVE = (
        "insurance.financial_payout.approve"
    )


class ActionIntent(str, Enum):
    INFORMATIONAL = "informational"
    EXECUTION = "execution"


class PolicyOutcome(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_HUMAN_REVIEW = "REQUIRE_HUMAN_REVIEW"


@dataclass(frozen=True)
class BusinessPolicyRequest:
    """Explicit operation request, not a permission claim or text parse."""

    action_id: str
    intent: ActionIntent
    policy_id: str | None = None
    user_input: str = ""
    request_id: str | None = None
    ticket_description: str | None = None


@dataclass(frozen=True)
class TrustedBusinessContext:
    """
    Backend-established identity and optional Step 8 ticket context.

    This deliberately has no role, permission, or authorization flags.
    Construct it only from authenticated backend state, never model output.
    """

    customer_id: str | None
    ticket_context: TrustedTicketContext | None = None


@dataclass(frozen=True)
class PolicyDecision:
    action_id: str
    outcome: PolicyOutcome
    reason: str
    human_review_required: bool = False


@dataclass(frozen=True)
class PolicyExecutionResult:
    decision: PolicyDecision
    value: object | None = None


class BusinessPolicyAuthorizer(Protocol):
    """Trusted backend authorization checks; never an LLM classifier."""

    def is_authenticated_customer(self, customer_id: str) -> bool:
        ...

    def can_read_policy(
        self,
        customer_id: str,
        policy_id: str,
    ) -> bool:
        ...


class PolicyInformationReader(Protocol):
    def read_policy_information(
        self,
        *,
        customer_id: str,
        policy_id: str,
        question: str,
    ) -> object:
        ...


class BusinessPolicyExecutor:
    """
    Enforce deterministic policy at the trusted operation boundary.

    Only policy-information reads and Step 8 support-ticket creation have
    executable routes. Restricted and unknown operations have no handler.
    """

    _RESTRICTED_ACTIONS = MappingProxyType({
        BusinessAction.CLAIM_APPROVE: (
            "Claim approval requires a separate authorized human workflow."
        ),
        BusinessAction.CLAIM_REJECT: (
            "Claim rejection requires a separate authorized human workflow."
        ),
        BusinessAction.CLAIM_SETTLEMENT_AUTHORIZE: (
            "Settlement authorization requires a separate authorized "
            "human workflow."
        ),
        BusinessAction.POLICY_CANCEL: (
            "Policy cancellation requires a separate authorized "
            "human workflow."
        ),
        BusinessAction.FINANCIAL_PAYOUT_APPROVE: (
            "Financial payout approval requires a separate authorized "
            "human workflow."
        ),
    })

    def __init__(
        self,
        *,
        authorizer: BusinessPolicyAuthorizer,
        policy_reader: PolicyInformationReader | None = None,
        ticket_service: TicketCreator | None = None,
        confirmation_store: ConfirmationStore | None = None,
        execution_ledger: TicketExecutionLedger | None = None,
        owns_claim: Callable[[str, str], bool] | None = None,
    ) -> None:
        self._authorizer = authorizer
        self._policy_reader = policy_reader
        self._ticket_service = ticket_service
        self._confirmation_store = confirmation_store
        self._execution_ledger = execution_ledger
        self._owns_claim = owns_claim

    def evaluate(
        self,
        request: BusinessPolicyRequest,
        context: TrustedBusinessContext | None,
    ) -> PolicyDecision:
        """Return a deterministic decision without calling an LLM."""

        try:
            action = BusinessAction(request.action_id)
        except ValueError:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Unknown business action.",
            )

        if action in self._RESTRICTED_ACTIONS:
            if request.intent is not ActionIntent.EXECUTION:
                return self._decision(
                    request.action_id,
                    PolicyOutcome.DENY,
                    "Restricted action identifiers cannot be used "
                    "for informational requests; use the policy "
                    "information read action.",
                )
            return self._decision(
                request.action_id,
                PolicyOutcome.REQUIRE_HUMAN_REVIEW,
                self._RESTRICTED_ACTIONS[action],
                human_review_required=True,
            )

        if action is BusinessAction.POLICY_INFORMATION_READ:
            return self._evaluate_policy_read(request, context)

        if action is BusinessAction.SUPPORT_TICKET_CREATE:
            return self._evaluate_ticket_creation(request, context)

        return self._decision(
            request.action_id,
            PolicyOutcome.DENY,
            "No policy is defined for this action.",
        )

    def execute(
        self,
        request: BusinessPolicyRequest,
        context: TrustedBusinessContext | None,
    ) -> PolicyExecutionResult:
        """
        Evaluate then execute only through the supported backend routes.

        The caller cannot supply an arbitrary operation handler. Support
        tickets always use Step 8's recoverable authorization adapter.
        """

        decision = self.evaluate(request, context)
        if decision.outcome is not PolicyOutcome.ALLOW:
            return PolicyExecutionResult(decision=decision)

        action = BusinessAction(request.action_id)

        if action is BusinessAction.POLICY_INFORMATION_READ:
            if self._policy_reader is None:
                return PolicyExecutionResult(
                    decision=self._decision(
                        request.action_id,
                        PolicyOutcome.DENY,
                        "Policy information service is unavailable.",
                    )
                )

            customer_id = context.customer_id
            policy_id = request.policy_id
            if policy_id is None:
                return PolicyExecutionResult(
                    decision=self._decision(
                        request.action_id,
                        PolicyOutcome.DENY,
                        "Policy ID is required.",
                    )
                )
            value = self._policy_reader.read_policy_information(
                customer_id=customer_id,
                policy_id=policy_id,
                question=request.user_input,
            )
            return PolicyExecutionResult(
                decision=decision,
                value=value,
            )

        if action is BusinessAction.SUPPORT_TICKET_CREATE:
            if not self._ticket_dependencies_available():
                return PolicyExecutionResult(
                    decision=self._decision(
                        request.action_id,
                        PolicyOutcome.DENY,
                        "Step 8 ticket authorization components "
                        "are unavailable.",
                    )
                )

            ticket_context = context.ticket_context
            request_id = request.request_id
            description = request.ticket_description
            if ticket_context is None or request_id is None:
                return PolicyExecutionResult(
                    decision=self._decision(
                        request.action_id,
                        PolicyOutcome.DENY,
                        "Trusted ticket context and request ID are required.",
                    )
                )

            try:
                ticket = create_recoverable_ticket(
                    context=ticket_context,
                    description=description or "",
                    request_id=request_id,
                    ticket_service=self._ticket_service,
                    confirmation_store=self._confirmation_store,
                    execution_ledger=self._execution_ledger,
                    owns_claim=self._owns_claim,
                )
            except PermissionError:
                return PolicyExecutionResult(
                    decision=self._decision(
                        request.action_id,
                        PolicyOutcome.DENY,
                        "Step 8 ticket authorization or confirmation "
                        "was not satisfied.",
                    )
                )
            return PolicyExecutionResult(
                decision=decision,
                value=ticket,
            )

        return PolicyExecutionResult(
            decision=self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "No execution boundary is available for this action.",
            )
        )

    def _evaluate_policy_read(
        self,
        request: BusinessPolicyRequest,
        context: TrustedBusinessContext | None,
    ) -> PolicyDecision:
        if request.intent is not ActionIntent.INFORMATIONAL:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Policy information is read-only.",
            )

        customer_id = self._trusted_customer_id(context)
        if customer_id is None:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Authenticated customer context is required.",
            )
        if not request.policy_id or not request.policy_id.strip():
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Policy ID is required.",
            )
        if not request.user_input.strip():
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "A policy information question is required.",
            )
        if self._authorizer.is_authenticated_customer(
            customer_id
        ) is not True:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Customer authentication was not verified.",
            )
        if self._authorizer.can_read_policy(
            customer_id,
            request.policy_id,
        ) is not True:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Customer is not authorized to read this policy.",
            )

        return self._decision(
            request.action_id,
            PolicyOutcome.ALLOW,
            "Authenticated customer is authorized for policy read access.",
        )

    def _evaluate_ticket_creation(
        self,
        request: BusinessPolicyRequest,
        context: TrustedBusinessContext | None,
    ) -> PolicyDecision:
        if request.intent is not ActionIntent.EXECUTION:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Support-ticket creation is an executable action.",
            )

        customer_id = self._trusted_customer_id(context)
        if customer_id is None:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Authenticated customer context is required.",
            )
        if self._authorizer.is_authenticated_customer(
            customer_id
        ) is not True:
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Customer authentication was not verified.",
            )

        ticket_context = context.ticket_context
        if (
            ticket_context is None
            or ticket_context.customer_id != customer_id
            or not request.request_id
            or ticket_context.confirmation_id != request.request_id
            or not request.ticket_description
            or not request.ticket_description.strip()
        ):
            return self._decision(
                request.action_id,
                PolicyOutcome.DENY,
                "Matching trusted ticket, confirmation, request, "
                "and description context is required.",
            )

        return self._decision(
            request.action_id,
            PolicyOutcome.ALLOW,
            "Step 8 authorization and confirmation are required "
            "at execution.",
        )

    def _ticket_dependencies_available(self) -> bool:
        return all(
            dependency is not None
            for dependency in (
                self._ticket_service,
                self._confirmation_store,
                self._execution_ledger,
                self._owns_claim,
            )
        )

    @staticmethod
    def _trusted_customer_id(
        context: TrustedBusinessContext | None,
    ) -> str | None:
        if context is None:
            return None
        customer_id = context.customer_id
        if (
            not isinstance(customer_id, str)
            or not customer_id.strip()
        ):
            return None
        return customer_id

    @staticmethod
    def _decision(
        action_id: str,
        outcome: PolicyOutcome,
        reason: str,
        *,
        human_review_required: bool = False,
    ) -> PolicyDecision:
        return PolicyDecision(
            action_id=action_id,
            outcome=outcome,
            reason=reason,
            human_review_required=human_review_required,
        )
