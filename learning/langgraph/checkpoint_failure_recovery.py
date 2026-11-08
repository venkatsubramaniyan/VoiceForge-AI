
import argparse
from pathlib import Path
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, END, StateGraph
from langgraph.types import RetryPolicy


DB_PATH = Path("learning/langgraph/failure_recovery.db")
THREAD_ID = "failure-recovery-demo-101"


class RecoveryState(TypedDict):
    question: str
    prepared: bool
    answer: str


def build_graph(service_available: bool):
    attempts = {"count": 0}

    def prepare_request(state: RecoveryState) -> dict:
        print("NODE: prepare_request")
        return {"prepared": True}

    def retrieve_policy(state: RecoveryState) -> dict:
        attempts["count"] += 1

        print(
            "NODE: retrieve_policy | Attempt",
            attempts["count"],
        )

        if not state["prepared"]:
            raise RuntimeError("Request not prepared")

        if not service_available:
            raise ConnectionError(
                "Simulated Azure AI Search outage"
            )

        return {
            "answer": "Policy evidence retrieved successfully."
        }

    builder = StateGraph(RecoveryState)

    builder.add_node(
        "prepare_request",
        prepare_request,
    )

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

    builder.add_edge(START, "prepare_request")
    builder.add_edge("prepare_request", "retrieve_policy")
    builder.add_edge("retrieve_policy", END)

    return builder, attempts


def main(mode: str):
    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "configurable": {
            "thread_id": THREAD_ID,
        }
    }

    # Start simulates an outage.
    # Recover simulates the service becoming available.
    service_available = mode == "recover"

    builder, attempts = build_graph(
        service_available=service_available
    )

    with SqliteSaver.from_conn_string(
        str(DB_PATH)
    ) as saver:

        graph = builder.compile(checkpointer=saver)

        if mode == "start":
            existing = graph.get_state(config)

            if existing.values:
                raise RuntimeError(
                    "Demo workflow already exists"
                )

            print("\n--- SIMULATED SERVICE OUTAGE ---")

            try:
                graph.invoke(
                    {
                        "question": "What is my policy coverage?",
                        "prepared": False,
                        "answer": "",
                    },
                    config=config,
                )

            except ConnectionError as error:
                print("Retries exhausted:", error)

            else:
                raise AssertionError(
                    "Expected the retrieval node to fail"
                )

            snapshot = graph.get_state(config)

            print("Prepared:", snapshot.values["prepared"])
            print("Next nodes:", snapshot.next)
            print("Attempts:", attempts["count"])

            assert attempts["count"] == 3
            assert snapshot.values["prepared"] is True
            assert snapshot.next == ("retrieve_policy",)
            assert snapshot.values["answer"] == ""

            print("\nFAILED WORKFLOW CHECKPOINT: PASSED")

        elif mode == "recover":
            print("\n--- RECOVER AFTER RESTART ---")

            snapshot = graph.get_state(config)

            if not snapshot.values:
                raise RuntimeError(
                    "No checkpoint found"
                )

            assert snapshot.next == ("retrieve_policy",)
            assert snapshot.values["prepared"] is True

            # Continue unfinished work, not a new workflow.
            result = graph.invoke(
                None,
                config=config,
            )

            final_snapshot = graph.get_state(config)

            print("Final answer:", result["answer"])
            print("Recovery attempts:", attempts["count"])
            print("Next nodes:", final_snapshot.next)

            assert attempts["count"] == 1
            assert result["prepared"] is True
            assert result["answer"] == (
                "Policy evidence retrieved successfully."
            )
            assert final_snapshot.next == ()

            print("\nCHECKPOINT FAILURE RECOVERY: PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["start", "recover"],
    )

    args = parser.parse_args()
    main(args.mode)
