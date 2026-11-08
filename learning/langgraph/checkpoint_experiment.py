
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class WorkflowState(TypedDict):
    customer_id: str
    issue: str
    status: str


def prepare_request(state: WorkflowState) -> dict:
    print("NODE: prepare_request")

    return {"status": "request_prepared"}


builder = StateGraph(WorkflowState)

builder.add_node("prepare_request", prepare_request)
builder.add_edge(START, "prepare_request")
builder.add_edge("prepare_request", END)

# Save workflow checkpoints in application memory.
checkpointer = InMemorySaver()

graph = builder.compile(checkpointer=checkpointer)


def run_workflow(thread_id: str, customer_id: str) -> None:
    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    result = graph.invoke(
        {
            "customer_id": customer_id,
            "issue": "Claim escalation request",
            "status": "new",
        },
        config=config,
    )

    print("Final state:", result)

    # Read the saved checkpoint.
    snapshot = graph.get_state(config)

    print("Saved state:", snapshot.values)
    print("Next nodes:", snapshot.next)


if __name__ == "__main__":
    print("\n--- CUSTOMER A ---")
    run_workflow("thread-customer-a", "customer_a")

    print("\n--- CUSTOMER B ---")
    run_workflow("thread-customer-b", "customer_b")
