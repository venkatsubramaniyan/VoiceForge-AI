
import argparse
from pathlib import Path
from typing import Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


DB_PATH = Path("learning/langgraph/hitl_checkpoints.db")
THREAD_ID = "hitl-claim-escalation-demo-102"


class EscalationState(TypedDict):
    customer_id: str
    issue: str
    status: str
    decision: str


def prepare_request(state: EscalationState) -> dict:
    print("NODE: prepare_request")
    return {"status": "awaiting_approval"}


def request_approval(state: EscalationState) -> dict:
    print("NODE: request_approval")

    # No external business action occurs before approval.
    decision = interrupt({
        "message": "Supervisor approval required",
        "issue": state["issue"],
        "customer_id": state["customer_id"],
    })

    if decision not in ("approve", "reject"):
        raise ValueError("Invalid supervisor decision")

    return {"decision": decision}


def route_decision(
    state: EscalationState,
) -> Literal["approve", "reject"]:
    return state["decision"]


def approved(state: EscalationState) -> dict:
    print("NODE: approved")
    return {"status": "approved"}


def rejected(state: EscalationState) -> dict:
    print("NODE: rejected")
    return {"status": "rejected"}


def build_graph(checkpointer: SqliteSaver):
    builder = StateGraph(EscalationState)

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

    return builder.compile(checkpointer=checkpointer)


def main(mode: str) -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    config = {"configurable": {"thread_id": THREAD_ID}}

    with SqliteSaver.from_conn_string(str(DB_PATH)) as saver:
        graph = build_graph(saver)

        if mode == "start":
            existing = graph.get_state(config)

            if existing.values:
                raise RuntimeError(
                    "Demo thread already exists. "
                    "Use a fresh thread ID for another run."
                )

            result = graph.invoke(
                {
                    "customer_id": "customer_a",
                    "issue": "Claim pending for 20 days",
                    "status": "new",
                    "decision": "",
                },
                config=config,
            )

            assert "__interrupt__" in result
            print("Workflow interrupted:", result["__interrupt__"])
            print("Next nodes:", graph.get_state(config).next)

        else:
            snapshot = graph.get_state(config)

            if not snapshot.values or not snapshot.tasks:
                raise RuntimeError("No saved workflow found")

            if not any(task.interrupts for task in snapshot.tasks):
                raise RuntimeError(
                    "Workflow is not awaiting approval"
                )

            result = graph.invoke(
                Command(resume=mode),
                config=config,
            )

            print("Final state:", result)
            print("Next nodes:", graph.get_state(config).next)

            assert result["status"] == (
                "approved" if mode == "approve" else "rejected"
            )
            assert graph.get_state(config).next == ()

            print("HITL RESUME: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        choices=["start", "approve", "reject"],
    )
    args = parser.parse_args()
    main(args.mode)
