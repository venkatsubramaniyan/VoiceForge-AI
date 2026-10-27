
import pytest
from pydantic import ValidationError

from voiceforge.rag.models import RetrievedEvidence


def valid_evidence():
    return {
        "chunk_id": "chunk-001",
        "document_id": "document-001",
        "document_name": "insurance-policy.pdf",
        "blob_version_id": "version-001",
        "page_numbers": [3],
        "content": "Insurance coverage details.",
    }


def test_valid_evidence():
    evidence = RetrievedEvidence(**valid_evidence())

    assert evidence.chunk_id == "chunk-001"
    assert evidence.page_numbers == [3]


def test_missing_document_id():
    data = valid_evidence()
    del data["document_id"]

    with pytest.raises(ValidationError):
        RetrievedEvidence(**data)


def test_empty_content():
    data = valid_evidence()
    data["content"] = ""

    with pytest.raises(ValidationError):
        RetrievedEvidence(**data)
