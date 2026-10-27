
import hashlib
import json
import os
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote
from azure.servicebus.exceptions import SessionLockLostError

import tiktoken
from dotenv import load_dotenv

from azure.core import MatchConditions
from azure.core.exceptions import (
    ResourceNotFoundError,
    ResourceModifiedError,
    HttpResponseError,
)
from azure.identity import (
    DefaultAzureCredential,
    get_bearer_token_provider,
)
from azure.servicebus import ServiceBusClient, AutoLockRenewer
from azure.storage.blob import BlobServiceClient
from azure.search.documents import SearchClient

from openai import OpenAI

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
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def setting(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing .env setting: {name}")
    return value


NAMESPACE = setting("SERVICEBUS_FULLY_QUALIFIED_NAMESPACE")
QUEUE = setting("SERVICEBUS_QUEUE_NAME")
SESSION = setting("SERVICEBUS_SESSION_ID")

ACCOUNT = setting("STORAGE_ACCOUNT_NAME")
CONTAINER = setting("DOCUMENT_CONTAINER_NAME")

SEARCH_ENDPOINT = setting("AZURE_SEARCH_ENDPOINT")
INDEX_NAME = setting("AZURE_SEARCH_INDEX_NAME")

OPENAI_ENDPOINT = setting("AZURE_OPENAI_ENDPOINT")
EMBEDDING_MODEL = setting(
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT"
)

PRINCIPALS = [
    value.strip()
    for value in setting(
        "INGESTION_ALLOWED_PRINCIPALS"
    ).split(",")
    if value.strip()
]

MAX_ATTEMPTS = 5
BATCH_SIZE = 100
SESSION_RENEWAL_SECONDS = 3600


class InvalidEventError(Exception):
    """An event cannot be processed safely."""


class StaleEventError(Exception):
    """The blob no longer matches this upload event."""


def normalized_etag(value):
    return str(value).strip().strip('"')


def document_id_for(blob_name):
    return f"{CONTAINER}/{blob_name}"


# --------------------------------------------------
# 2. Azure clients
# --------------------------------------------------

def create_clients(credential):
    blob_service = BlobServiceClient(
        account_url=(
            f"https://{ACCOUNT}.blob.core.windows.net"
        ),
        credential=credential,
    )

    search = SearchClient(
        endpoint=SEARCH_ENDPOINT,
        index_name=INDEX_NAME,
        credential=credential,
    )

    token_provider = get_bearer_token_provider(
        credential,
        "https://cognitiveservices.azure.com/.default",
    )

    openai_client = OpenAI(
        base_url=OPENAI_ENDPOINT,
        api_key=token_provider,
    )

    return blob_service, search, openai_client


# --------------------------------------------------
# 3. Parse and validate Event Grid events
# --------------------------------------------------

def parse_event(message):
    try:
        event = json.loads(str(message))
    except (ValueError, TypeError) as error:
        raise InvalidEventError(
            "Invalid JSON event body"
        ) from error

    if not isinstance(event, dict):
        raise InvalidEventError(
            "Expected an Event Grid event object"
        )

    event_type = event.get("eventType")

    supported = {
        "Microsoft.Storage.BlobCreated",
        "Microsoft.Storage.BlobDeleted",
    }

    if event_type not in supported:
        raise InvalidEventError(
            f"Unsupported event type: {event_type}"
        )

    prefix = (
        f"/blobServices/default/"
        f"containers/{CONTAINER}/blobs/"
    )

    subject = event.get("subject", "")

    if not subject.startswith(prefix):
        raise InvalidEventError(
            "Event belongs to an unexpected container"
        )

    blob_name = unquote(subject[len(prefix):])

    if not blob_name or not blob_name.lower().endswith(".pdf"):
        raise InvalidEventError(
            "Only PDF document events are supported"
        )

    data = event.get("data") or {}

    if event_type == "Microsoft.Storage.BlobCreated":
        if not data.get("eTag"):
            raise InvalidEventError(
                "BlobCreated event is missing ETag"
            )

    return event_type, blob_name, data, event.get("id")


# --------------------------------------------------
# 4. Blob helpers
# --------------------------------------------------

def get_blob_client(blob_service, blob_name):
    return blob_service.get_blob_client(
        container=CONTAINER,
        blob=blob_name,
    )


def get_current_blob_properties(blob_service, blob_name):
    blob = get_blob_client(blob_service, blob_name)

    try:
        return blob.get_blob_properties()
    except ResourceNotFoundError:
        return None


def download_pdf(blob_service, blob_name, event_etag):
    blob = get_blob_client(blob_service, blob_name)

    try:
        pdf_bytes = blob.download_blob(
            etag=event_etag,
            match_condition=MatchConditions.IfNotModified,
        ).readall()

    except (ResourceModifiedError, HttpResponseError) as error:
        # HTTP 412 means the event refers to an older blob.
        if getattr(error, "status_code", None) == 412:
            raise StaleEventError(
                "Blob was replaced after this event"
            ) from error
        raise

    if not pdf_bytes.startswith(b"%PDF"):
        raise InvalidEventError(
            "Downloaded file is not a valid PDF header"
        )

    properties = get_current_blob_properties(
        blob_service,
        blob_name,
    )

    if properties is None:
        raise StaleEventError(
            "Blob was deleted after this event"
        )

    if normalized_etag(properties.etag) != normalized_etag(
        event_etag
    ):
        raise StaleEventError(
            "Blob ETag changed during download"
        )

    print("[PDF DOWNLOADED]", len(pdf_bytes), "bytes")

    return pdf_bytes, properties.version_id


# --------------------------------------------------
# 5. Docling conversion and chunking
# --------------------------------------------------

def extract_chunks(pdf_bytes, blob_name):
    options = PdfPipelineOptions(
        do_ocr=False,
    )

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=options,
            )
        }
    )

    stream = DocumentStream(
        name=Path(blob_name).name,
        stream=BytesIO(pdf_bytes),
    )

    document = converter.convert(stream).document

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

    if not chunks:
        raise RuntimeError(
            "Docling generated no document chunks"
        )

    print("[CHUNKS CREATED]", len(chunks))

    return chunks, chunker


# --------------------------------------------------
# 6. Embeddings and search documents
# --------------------------------------------------

def build_search_documents(
    chunks,
    chunker,
    blob_name,
    etag,
    version_id,
    openai_client,
):
    texts = [
        chunker.contextualize(chunk)
        for chunk in chunks
    ]

    vectors = {}

    # Batch embeddings to avoid oversized API requests.
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        response = openai_client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            dimensions=3072,
        )

        for item in response.data:
            vectors[start + item.index] = item.embedding

    if len(vectors) != len(chunks):
        raise RuntimeError(
            "Embedding count does not match chunk count"
        )

    doc_id = document_id_for(blob_name)
    version_key = version_id or normalized_etag(etag)

    documents = []

    for index, chunk in enumerate(chunks):
        headings = chunk.meta.headings or []
        items = chunk.meta.doc_items or []

        pages = sorted({
            provenance.page_no
            for item in items
            for provenance in (item.prov or [])
        })

        raw_key = f"{doc_id}:{version_key}:{index}"

        chunk_id = hashlib.sha256(
            raw_key.encode("utf-8")
        ).hexdigest()

        documents.append({
            "chunk_id": chunk_id,
            "document_id": doc_id,
            "blob_version_id": version_id or "",
            "section_id": str(index),
            "section_heading": " / ".join(headings),
            "document_name": Path(blob_name).name,
            "document_type": "pdf",
            "page_numbers": pages,
            "content": texts[index],
            "content_vector": vectors[index],
            "allowed_principals": PRINCIPALS,
        })

    return documents


# --------------------------------------------------
# 7. Azure AI Search lifecycle operations
# --------------------------------------------------

def get_existing_chunk_ids(search, blob_name):
    doc_id = document_id_for(blob_name)

    # Escape a single quote for Azure Search OData.
    escaped = doc_id.replace("'", "''")

    results = search.search(
        search_text="*",
        filter=f"document_id eq '{escaped}'",
        select=["chunk_id"],
    )

    return {
        result["chunk_id"]
        for result in results
    }


def check_search_results(results, operation):
    failures = [
        str(result.key)
        for result in results
        if not result.succeeded
    ]

    if failures:
        raise RuntimeError(
            f"{operation} failed for keys: {failures}"
        )


def upload_documents(search, documents):
    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start:start + BATCH_SIZE]

        results = search.upload_documents(
            documents=batch
        )

        check_search_results(results, "Upload")

    print("[INDEXING SUCCEEDED]", len(documents))


def delete_chunk_ids(search, chunk_ids):
    chunk_ids = list(chunk_ids)

    for start in range(0, len(chunk_ids), BATCH_SIZE):
        batch = chunk_ids[start:start + BATCH_SIZE]

        results = search.delete_documents(
            documents=[
                {"chunk_id": key}
                for key in batch
            ]
        )

        check_search_results(results, "Delete")

    print("[CHUNKS REMOVED]", len(chunk_ids))


# --------------------------------------------------
# 8. BlobCreated event handling
# --------------------------------------------------

def process_blob_created(
    blob_service,
    search,
    openai_client,
    blob_name,
    data,
):
    event_etag = data["eTag"]

    properties = get_current_blob_properties(
        blob_service,
        blob_name,
    )

    if properties is None:
        print("[STALE UPLOAD EVENT] Blob no longer exists")
        return

    if normalized_etag(properties.etag) != normalized_etag(
        event_etag
    ):
        print("[STALE UPLOAD EVENT] Newer version exists")
        return

    pdf_bytes, version_id = download_pdf(
        blob_service,
        blob_name,
        event_etag,
    )

    chunks, chunker = extract_chunks(
        pdf_bytes,
        blob_name,
    )

    documents = build_search_documents(
        chunks,
        chunker,
        blob_name,
        event_etag,
        version_id,
        openai_client,
    )

    # Ensure no replacement happened during expensive
    # PDF conversion and embedding generation.
    latest = get_current_blob_properties(
        blob_service,
        blob_name,
    )

    if latest is None or (
        normalized_etag(latest.etag)
        != normalized_etag(event_etag)
    ):
        print("[STALE UPLOAD EVENT] Skipping indexing")
        return

    upload_documents(search, documents)

    # Do not remove old versions if the blob changed.
    latest = get_current_blob_properties(
        blob_service,
        blob_name,
    )

    if latest is None or (
        normalized_etag(latest.etag)
        != normalized_etag(event_etag)
    ):
        raise StaleEventError(
            "Blob changed during search indexing"
        )

    expected_ids = {
        item["chunk_id"]
        for item in documents
    }

    existing_ids = get_existing_chunk_ids(
        search,
        blob_name,
    )

    old_ids = existing_ids - expected_ids

    if old_ids:
        delete_chunk_ids(search, old_ids)

    print("[DOCUMENT INDEX SYNCHRONIZED]", blob_name)


# --------------------------------------------------
# 9. BlobDeleted event handling
# --------------------------------------------------

def process_blob_deleted(
    blob_service,
    search,
    blob_name,
):
    current = get_current_blob_properties(
        blob_service,
        blob_name,
    )

    if current is not None:
        # A deletion may have been followed by a new upload.
        # Never erase an existing replacement document.
        print("[STALE DELETE EVENT] Blob exists")
        return

    chunk_ids = get_existing_chunk_ids(
        search,
        blob_name,
    )

    if chunk_ids:
        delete_chunk_ids(search, chunk_ids)

    print("[DOCUMENT REMOVED FROM SEARCH]", blob_name)


# --------------------------------------------------
# 10. Event routing
# --------------------------------------------------

def process_event(
    message,
    blob_service,
    search,
    openai_client,
):
    event_type, blob_name, data, event_id = (
        parse_event(message)
    )

    print("\n[EVENT ID]", event_id)
    print("[EVENT TYPE]", event_type)
    print("[DOCUMENT]", blob_name)

    if event_type == "Microsoft.Storage.BlobCreated":
        process_blob_created(
            blob_service,
            search,
            openai_client,
            blob_name,
            data,
        )

    elif event_type == "Microsoft.Storage.BlobDeleted":
        process_blob_deleted(
            blob_service,
            search,
            blob_name,
        )


# --------------------------------------------------
# 11. Continuous Service Bus worker
# --------------------------------------------------


def main():
    print("[VOICEFORGE AUTOMATIC INGESTION STARTED]")
    print("[QUEUE]", QUEUE)
    print("[SESSION]", SESSION)
    print("[PRESS CTRL+C TO STOP]")

    credential = DefaultAzureCredential()

    blob_service, search, openai_client = (
        create_clients(credential)
    )

    with ServiceBusClient(
        fully_qualified_namespace=NAMESPACE,
        credential=credential,
    ) as service_bus:

        while True:
            try:
                print("[CONNECTING TO SERVICE BUS SESSION]")

                with service_bus.get_queue_receiver(
                    queue_name=QUEUE,
                    session_id=SESSION,
                    max_wait_time=10,
                ) as receiver:

                    with AutoLockRenewer() as renewer:
                        renewer.register(
                            receiver,
                            receiver.session,
                            max_lock_renewal_duration=(
                                SESSION_RENEWAL_SECONDS
                            ),
                        )

                        print("[SESSION CONNECTED]")

                        while True:
                            messages = receiver.receive_messages(
                                max_message_count=1,
                                max_wait_time=10,
                            )

                            if not messages:
                                continue

                            for message in messages:
                                try:
                                    process_event(
                                        message,
                                        blob_service,
                                        search,
                                        openai_client,
                                    )

                                except InvalidEventError as error:
                                    print("[INVALID EVENT]", error)

                                    receiver.dead_letter_message(
                                        message,
                                        reason="InvalidEvent",
                                        error_description=str(error)[:1000],
                                    )
                                    print("[MESSAGE DEAD-LETTERED]")

                                except SessionLockLostError:
                                    raise

                                except Exception as error:
                                    print("[PROCESSING ERROR]", error)

                                    if message.delivery_count >= MAX_ATTEMPTS:
                                        receiver.dead_letter_message(
                                            message,
                                            reason="ProcessingFailed",
                                            error_description=str(error)[:1000],
                                        )
                                        print("[MESSAGE DEAD-LETTERED]")
                                    else:
                                        receiver.abandon_message(message)
                                        print("[MESSAGE RETRY SCHEDULED]")

                                else:
                                    receiver.complete_message(message)
                                    print("[MESSAGE COMPLETED]")

            except SessionLockLostError as error:
                print("[SESSION LOCK LOST]", error)
                print("[RECONNECTING TO SESSION]")
                time.sleep(3)

            except KeyboardInterrupt:
                raise


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[WORKER STOPPED]")
