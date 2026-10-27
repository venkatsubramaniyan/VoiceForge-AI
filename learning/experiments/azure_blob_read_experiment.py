
from io import BytesIO

import tiktoken

from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient

from docling.datamodel.base_models import InputFormat
from docling.datamodel.document import DocumentStream
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import (
    DocumentConverter,
    PdfFormatOption,
)
from docling.chunking import HybridChunker

from docling_core.transforms.chunker.tokenizer.openai import (
    OpenAITokenizer,
)


# --------------------------------------------------
# Azure Blob configuration
# --------------------------------------------------

STORAGE_ACCOUNT = "stvoiceforge37bb4aefdev"
CONTAINER_NAME = "insurance-policy-documents"
BLOB_NAME = "star-first-comprehensive-policy.pdf"

EXPECTED_VERSION = "2026-10-25T14:46:59.0227756Z"

ACCOUNT_URL = (
    f"https://{STORAGE_ACCOUNT}.blob.core.windows.net"
)


# --------------------------------------------------
# Step 1: Download the PDF
# --------------------------------------------------

credential = DefaultAzureCredential()

blob_service_client = BlobServiceClient(
    account_url=ACCOUNT_URL,
    credential=credential,
)

blob_client = blob_service_client.get_blob_client(
    container=CONTAINER_NAME,
    blob=BLOB_NAME,
    version_id=EXPECTED_VERSION,
)

pdf_bytes = blob_client.download_blob().readall()

assert pdf_bytes.startswith(b"%PDF")

print("[PDF DOWNLOADED]", len(pdf_bytes), "bytes")


# --------------------------------------------------
# Step 2: Convert PDF using Docling
# --------------------------------------------------

pipeline_options = PdfPipelineOptions(
    do_ocr=False,
)

converter = DocumentConverter(
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_options=pipeline_options,
        )
    }
)

pdf_stream = BytesIO(pdf_bytes)

document_stream = DocumentStream(
    name=BLOB_NAME,
    stream=pdf_stream,
)

conversion_result = converter.convert(document_stream)

document = conversion_result.document

print("[PDF CONVERTED USING DOCLING]")


# --------------------------------------------------
# Step 3: Configure HybridChunker
# --------------------------------------------------

tokenizer = OpenAITokenizer(
    tokenizer=tiktoken.encoding_for_model(
        "text-embedding-3-large"
    ),
    max_tokens=1024,
)

chunker = HybridChunker(
    tokenizer=tokenizer,
    merge_peers=True,
)

chunks = list(chunker.chunk(dl_doc=document))

print("[TOTAL CHUNKS]", len(chunks))

assert len(chunks) == 30


# --------------------------------------------------
# Step 4: Inspect metadata for all chunks
# --------------------------------------------------

print("\n[DOCLING SECTION METADATA INSPECTION]")

for index, chunk in enumerate(chunks):

    headings = chunk.meta.headings or []
    doc_items = chunk.meta.doc_items or []

    labels = [
        str(item.label)
        for item in doc_items
    ]

    pages = sorted({
        provenance.page_no
        for item in doc_items
        for provenance in (item.prov or [])
    })

    preview = " ".join(
        chunk.text.split()
    )[:150]

    print(f"\n[CHUNK {index}]")
    print("[PAGES]", pages)
    print("[HEADINGS]", headings)
    print("[SOURCE ITEM LABELS]", labels)
    print("[TEXT PREVIEW]", preview)


print("\n[SECTION METADATA INSPECTION COMPLETED]")
