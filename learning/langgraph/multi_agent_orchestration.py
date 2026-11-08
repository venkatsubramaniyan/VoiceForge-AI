
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    question: str
    selected_agent: str
    answer: str


def supervisor_agent(state: AgentState) -> dict:
    print("AGENT: supervisor")

    question = state["question"].lower()

    if any(
        keyword in question
        for keyword in ("complaint", "ticket", "support")
    ):
        selected_agent = "support"
    else:
        selected_agent = "policy"

    return {"selected_agent": selected_agent}


def route_to_agent(
    state: AgentState,
) -> Literal["policy", "support"]:
    return state["selected_agent"]


def policy_agent(state: AgentState) -> dict:
    print("AGENT: policy")

    return {
        "answer": (
            "Policy Agent: I will retrieve the relevant "
            "insurance coverage information."
        )
    }


def support_agent(state: AgentState) -> dict:
    print("AGENT: support")

    return {
        "answer": (
            "Support Agent: I will assist with your "
            "support request."
        )
    }


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_agent)
    builder.add_node("policy", policy_agent)
    builder.add_node("support", support_agent)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_to_agent,
        {
            "policy": "policy",
            "support": "support",
        },
    )

    builder.add_edge("policy", END)
    builder.add_edge("support", END)

    return builder.compile()


def main():
    graph = build_graph()

    questions = [
        "What is my hospitalization coverage?",
        "I want to raise a complaint ticket.",
    ]

    expected_agents = ["policy", "support"]

    for question, expected_agent in zip(
        questions,
        expected_agents,
    ):
        print("\nQuestion:", question)

        result = graph.invoke({
            "question": question,
            "selected_agent": "",
            "answer": "",
        })

        print("Selected agent:", result["selected_agent"])
        print("Answer:", result["answer"])

        assert result["selected_agent"] == expected_agent

    print("\nMULTI-AGENT ORCHESTRATION: PASSED")


if __name__ == "__main__":
    main()
