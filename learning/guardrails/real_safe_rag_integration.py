
from real_guarded_rag_integration import (
    AUTHORIZED_PRINCIPALS,
    create_services,
)

from voiceforge.guardrails.input_gateway import (
    process_user_message,
)
from voiceforge.guardrails.guarded_response import (
    generate_safe_rag_response,
)


def main() -> None:
    retriever, generator = create_services()

    question = "What are the delivery benefits?"

    print("--- LIVE GUARDED RAG TEST ---")

    def run_pipeline(safe_question: str):
        return generate_safe_rag_response(
            question=safe_question,
            authorized_principals=AUTHORIZED_PRINCIPALS,
            retriever=retriever,
            generator=generator,
            top_k=5,
        )

    result = process_user_message(
        message=question,
        downstream=run_pipeline,
    )

    assert not isinstance(result, str), (
        "Input gateway unexpectedly blocked the test request."
    )

    print("Allowed:", result.allowed)
    print("Reason:", result.reason)
    print("Citations:", len(result.citations))
    print("Rejected chunks:", len(result.rejected_chunk_ids))

    if result.allowed:
        assert result.reason in (
            "PASSED",
            "SENSITIVE_CONTENT_REDACTED",
        )
        assert result.citations
        assert result.answer.strip()
        print("Final output validation: PASSED")
    else:
        assert result.citations == ()
        print("Safe fallback behavior: VERIFIED")

    print("LIVE GUARDED RAG INTEGRATION: PASSED")


if __name__ == "__main__":
    main()
