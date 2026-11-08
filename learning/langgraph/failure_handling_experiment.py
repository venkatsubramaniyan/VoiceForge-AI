
from typing import TypedDict

from langgraph.graph import START, END, StateGraph
from langgraph.types import RetryPolicy


class WorkflowState(TypedDict):
    question: str
    answer: str


def build_graph(failure_mode: str):
    attempts = {"count": 0}

    def retrieve_policy(state: WorkflowState) -> dict:
        attempts["count"] += 1
        attempt = attempts["count"]

        print(f"NODE: retrieve_policy | Attempt {attempt}")

        if failure_mode == "temporary" and attempt == 1:
            print("Simulated temporary service failure")
            raise ConnectionError("Azure Search temporarily unavailable")

        if failure_mode == "unauthorized":
            print("Simulated authorization denial")
            raise PermissionError("Policy access denied")

        return {
            "answer": "Authorized policy evidence retrieved."
        }

    builder = StateGraph(WorkflowState)

    builder.add_node(
        "retrieve_policy",
        retrieve_policy,
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_interval=0.1,
            backoff_factor=1.0,
            max_interval=0.1,
            jitter=False,
            retry_on=(ConnectionError,),
        ),
    )

    builder.add_edge(START, "retrieve_policy")
    builder.add_edge("retrieve_policy", END)

    return builder.compile(), attempts


def main():
    print("\n--- TEST 1: TEMPORARY SERVICE FAILURE ---")

    graph, attempts = build_graph("temporary")

    result = graph.invoke({
        "question": "What are my policy benefits?",
        "answer": "",
    })

    assert attempts["count"] == 2
    assert result["answer"] == (
        "Authorized policy evidence retrieved."
    )

    print("Final answer:", result["answer"])
    print("Total attempts:", attempts["count"])
    print("TEMPORARY FAILURE RECOVERY: PASSED")

    print("\n--- TEST 2: AUTHORIZATION FAILURE ---")

    graph, attempts = build_graph("unauthorized")

    try:
        graph.invoke({
            "question": "Show another customer's policy.",
            "answer": "",
        })
    except PermissionError as error:
        print("ACCESS DENIED:", error)
    else:
        raise AssertionError(
            "Unauthorized request should have failed"
        )

    assert attempts["count"] == 1

    print("Total attempts:", attempts["count"])
    print("AUTHORIZATION FAILURE HANDLING: PASSED")

    print("\nFAILURE HANDLING EXPERIMENT: PASSED")


if __name__ == "__main__":
    main()
