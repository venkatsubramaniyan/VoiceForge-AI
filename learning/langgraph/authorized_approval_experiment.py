
from dataclasses import dataclass
from typing import Literal, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


@dataclass(frozen=True)
class TestIdentity:
    user_id: str
    roles: frozenset[str]


class ApprovalState(TypedDict):
    customer_id: str
    issue: str
    status: str
    decision: str


def prepare_request(state: ApprovalState) -> dict:
    print("NODE: prepare_request")
    return {"status": "awaiting_approval"}


def request_approval(state: ApprovalState) -> dict:
    print("NODE: request_approval")

    decision = interrupt({
        "message": "Supervisor approval required",
        "issue": state["issue"],
    })

    if decision not in ("approve", "reject"):
        raise ValueError("Invalid approval decision")

    return {"decision": decision}


def route_decision(
    state: ApprovalState,
) -> Literal["approve", "reject"]:
    return state["decision"]


def approved(state: ApprovalState) -> dict:
    print("NODE: approved")
    return {"status": "approved"}


def rejected(state: ApprovalState) -> dict:
    print("NODE: rejected")
    return {"status": "rejected"}


def build_graph():
    builder = StateGraph(ApprovalState)

    builder.add_node("prepare_request", prepare_request)
    builder.add_node("request_approval", request_approval)
    builder.add_node("approved", approved)
    builder.add_node("rejected", rejected)

    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "request_approval")

    builder.add_conditional_edges(
        "request_approval",
        route_decision,
        {
            "approve": "approved",
            "reject": "rejected",
        },
    )

    builder.add_edge("approved", END)
    builder.add_edge("rejected", END)

    return builder.compile(checkpointer=InMemorySaver())


def authorize_supervisor(identity: TestIdentity) -> None:
    # Test-only role validation.
    # Production roles must come from verified identity tokens
    # and workflow-specific authorization policies.
    if "claims_supervisor" not in identity.roles:
        raise PermissionError(
            "Only an authorized claims supervisor can decide"
        )


def submit_decision(
    graph,
    config: dict,
    identity: TestIdentity,
    decision: str,
) -> dict:
    # Reject unauthorized users BEFORE resuming the graph.
    authorize_supervisor(identity)

    if decision not in ("approve", "reject"):
        raise ValueError("Invalid decision")

    snapshot = graph.get_state(config)

    if not snapshot.values or not any(
        task.interrupts for task in snapshot.tasks
    ):
        raise RuntimeError("No pending approval for this workflow")

    return graph.invoke(
        Command(resume=decision),
        config=config,
    )


def main() -> None:
    graph = build_graph()

    config = {
        "configurable": {
            "thread_id": "rbac-demo-claim-101",
        }
    }

    customer = TestIdentity(
        user_id="customer_101",
        roles=frozenset({"customer"}),
    )

    supervisor = TestIdentity(
        user_id="supervisor_01",
        roles=frozenset({"claims_supervisor"}),
    )

    graph.invoke(
        {
            "customer_id": "customer_101",
            "issue": "Claim pending for 20 days",
            "status": "new",
            "decision": "",
        },
        config=config,
    )

    print("\n--- CUSTOMER ATTEMPTS APPROVAL ---")

    try:
        submit_decision(
            graph, config, customer, "approve"
        )
    except PermissionError as error:
        print("ACCESS DENIED:", error)
    else:
        raise AssertionError(
            "Customer approval should have been rejected"
        )

    snapshot = graph.get_state(config)

    assert snapshot.values["status"] == "awaiting_approval"
    assert any(task.interrupts for task in snapshot.tasks)

    print("Workflow still awaiting approval: True")

    print("\n--- AUTHORIZED SUPERVISOR APPROVES ---")

    result = submit_decision(
        graph, config, supervisor, "approve"
    )

    print("Final status:", result["status"])
    print("Decision:", result["decision"])

    assert result["status"] == "approved"
    assert result["decision"] == "approve"
    assert graph.get_state(config).next == ()

    print("\nRBAC APPROVAL TEST: PASSED")


if __name__ == "__main__":
    main()
