
from pydantic import BaseModel, Field


class RetrievedEvidence(BaseModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    blob_version_id: str = Field(min_length=1)

    page_numbers: list[int] = Field(min_length=1)
    content: str = Field(min_length=1)


class SourceCitation(BaseModel):
    chunk_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    document_name: str = Field(min_length=1)
    blob_version_id: str = Field(min_length=1)

    page_numbers: list[int] = Field(min_length=1)


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[SourceCitation]
    has_sufficient_evidence: bool
