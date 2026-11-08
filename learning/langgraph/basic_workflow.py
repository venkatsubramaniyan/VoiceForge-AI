
from typing import Literal, TypedDict

from langgraph.graph import StateGraph, START, END


# 1. Define workflow state
class VoiceAgentState(TypedDict):
    question: str
    intent: str
    answer: str


# 2. Define nodes
def identify_intent(state: VoiceAgentState) -> dict:
    question = state["question"].lower()

    if "ticket" in question or "complaint" in question:
        intent = "support_request"
    else:
        intent = "policy_question"

    print("NODE: identify_intent")
    return {"intent": intent}


def retrieve_policy(state: VoiceAgentState) -> dict:
    print("NODE: retrieve_policy")

    return {
        "answer": "Policy coverage information retrieved."
    }


def create_support_ticket(state: VoiceAgentState) -> dict:
    print("NODE: create_support_ticket")

    return {
        "answer": "Support ticket created successfully."
    }


# 3. Define conditional routing
def route_by_intent(
    state: VoiceAgentState,
) -> Literal["policy_question", "support_request"]:
    return state["intent"]


# 4. Build the graph
builder = StateGraph(VoiceAgentState)

builder.add_node("identify_intent", identify_intent)
builder.add_node("retrieve_policy", retrieve_policy)
builder.add_node("create_support_ticket", create_support_ticket)

builder.add_edge(START, "identify_intent")

builder.add_conditional_edges(
    "identify_intent",
    route_by_intent,
    {
        "policy_question": "retrieve_policy",
        "support_request": "create_support_ticket",
    },
)

builder.add_edge("retrieve_policy", END)
builder.add_edge("create_support_ticket", END)

graph = builder.compile()


# 5. Execute the graph
if __name__ == "__main__":
    questions = [
        "What is my hospitalization coverage?",
        "I want to raise a complaint ticket.",
    ]

    for question in questions:
        print("\nQuestion:", question)

        result = graph.invoke(
            {
                "question": question,
                "intent": "",
                "answer": "",
            }
        )

        print("Final state:", result)
