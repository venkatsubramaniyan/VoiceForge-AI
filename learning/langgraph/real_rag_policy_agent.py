
import os
from typing import Literal, TypedDict

from dotenv import load_dotenv

from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.search.documents import SearchClient
from openai import OpenAI

from langgraph.graph import START, END, StateGraph

from voiceforge.rag.retrieval import AzureSearchRetrievalService
from voiceforge.rag.generation import GroundedAnswerGenerator


# Load project configuration.
load_dotenv()


def required_setting(name: str) -> str:
    value = os.getenv(name, "").strip()

    if not value:
        raise RuntimeError(
            f"Missing required .env setting: {name}"
        )

    return value


SEARCH_ENDPOINT = required_setting(
    "VOICEFORGE_SEARCH_ENDPOINT"
)

SEARCH_INDEX = required_setting(
    "VOICEFORGE_SEARCH_INDEX"
)

OPENAI_ENDPOINT = required_setting(
    "VOICEFORGE_OPENAI_ENDPOINT"
)

EMBEDDING_DEPLOYMENT = required_setting(
    "VOICEFORGE_EMBEDDING_DEPLOYMENT"
)

CHAT_DEPLOYMENT = required_setting(
    "VOICEFORGE_CHAT_DEPLOYMENT"
)


# Test-only authorized principals.
# These must come from trusted configuration,
# never directly from a customer's question.
AUTHORIZED_PRINCIPALS = [
    principal.strip()
    for principal in required_setting(
        "VOICEFORGE_EVAL_PRINCIPALS"
    ).split(",")
    if principal.strip()
]

if not AUTHORIZED_PRINCIPALS:
    raise RuntimeError(
        "At least one authorized principal is required"
    )


class AgentState(TypedDict):
    question: str
    selected_agent: str
    answer: str
    citations: list[dict]
    has_sufficient_evidence: bool


def create_rag_services():
    credential = DefaultAzureCredential()

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    openai_client = OpenAI(
        base_url=OPENAI_ENDPOINT,
        api_key=token_provider,
    )

    search_client = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=SEARCH_INDEX,
        credential=credential,
    )

    retrieval_service = AzureSearchRetrievalService(
        search_client=search_client,
        embedding_client=openai_client,
        embedding_deployment=EMBEDDING_DEPLOYMENT,
    )

    answer_generator = GroundedAnswerGenerator(
        client=openai_client,
        deployment=CHAT_DEPLOYMENT,
    )

    return retrieval_service, answer_generator


def build_graph(retrieval_service, answer_generator):
    def supervisor_agent(state: AgentState) -> dict:
        print("AGENT: supervisor")

        question = state["question"].lower()

        if any(
            keyword in question
            for keyword in (
                "complaint",
                "ticket",
                "support",
            )
        ):
            return {"selected_agent": "support"}

        return {"selected_agent": "policy"}

    def route_agent(
        state: AgentState,
    ) -> Literal["policy", "support"]:
        return state["selected_agent"]

    def policy_agent(state: AgentState) -> dict:
        print("AGENT: policy")
        print("Retrieving authorized Azure AI Search evidence...")

        evidence = retrieval_service.retrieve(
            question=state["question"],
            authorized_principals=AUTHORIZED_PRINCIPALS,
            top_k=5,
        )

        print("Retrieved evidence chunks:", len(evidence))

        grounded_answer = answer_generator.generate(
            question=state["question"],
            evidence=evidence,
        )

        return {
            "answer": grounded_answer.answer,
            "citations": [
                citation.model_dump()
                for citation in grounded_answer.citations
            ],
            "has_sufficient_evidence": (
                grounded_answer.has_sufficient_evidence
            ),
        }

    def support_agent(state: AgentState) -> dict:
        print("AGENT: support")

        # Support backend integration comes later.
        return {
            "answer": "Support workflow integration pending.",
            "citations": [],
            "has_sufficient_evidence": False,
        }

    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor_agent)
    builder.add_node("policy", policy_agent)
    builder.add_node("support", support_agent)

    builder.add_edge(START, "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_agent,
        {
            "policy": "policy",
            "support": "support",
        },
    )

    builder.add_edge("policy", END)
    builder.add_edge("support", END)

    return builder.compile()


def main():
    retrieval_service, answer_generator = (
        create_rag_services()
    )

    graph = build_graph(
        retrieval_service,
        answer_generator,
    )

    question = "What are the delivery benefits?"

    print("\n--- REAL LANGGRAPH + AZURE RAG TEST ---")
    print("Question:", question)

    result = graph.invoke({
        "question": question,
        "selected_agent": "",
        "answer": "",
        "citations": [],
        "has_sufficient_evidence": False,
    })

    print("\n--- RESULT ---")
    print("Selected agent:", result["selected_agent"])
    print("Answer:", result["answer"])

    print(
        "Sufficient evidence:",
        result["has_sufficient_evidence"],
    )

    print("\n--- CITATIONS ---")

    for citation in result["citations"]:
        print("Document:", citation["document_name"])
        print("Pages:", citation["page_numbers"])
        print("Chunk:", citation["chunk_id"])
        print("Version:", citation["blob_version_id"])
        print()

    assert result["selected_agent"] == "policy"

    if result["has_sufficient_evidence"]:
        assert result["citations"], (
            "A grounded answer must contain citations"
        )
    else:
        assert not result["citations"], (
            "An abstention should not contain citations"
        )

    print("\nREAL LANGGRAPH RAG INTEGRATION: PASSED")


if __name__ == "__main__":
    main()
