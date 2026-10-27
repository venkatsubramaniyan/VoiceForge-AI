
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from azure.servicebus import ServiceBusClient, ServiceBusMessage


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


def main():
    namespace = os.environ[
        "SERVICEBUS_FULLY_QUALIFIED_NAMESPACE"
    ]
    queue_name = os.environ["SERVICEBUS_QUEUE_NAME"]
    session_id = os.environ["SERVICEBUS_SESSION_ID"]

    account = os.environ["STORAGE_ACCOUNT_NAME"]
    container = os.environ["DOCUMENT_CONTAINER_NAME"]

    blob_name = "insurance-replacement-test.pdf.pdf"

    credential = DefaultAzureCredential()

    blob_service = BlobServiceClient(
        account_url=f"https://{account}.blob.core.windows.net",
        credential=credential,
    )

    blob_client = blob_service.get_blob_client(
        container=container,
        blob=blob_name,
    )

    properties = blob_client.get_blob_properties()

    event_id = str(uuid4())

    # Same event payload will be sent twice.
    event = {
        "id": event_id,
        "eventType": "Microsoft.Storage.BlobCreated",
        "subject": (
            f"/blobServices/default/containers/"
            f"{container}/blobs/{blob_name}"
        ),
        "eventTime": datetime.now(
            timezone.utc
        ).isoformat(),
        "data": {
            "eTag": str(properties.etag).strip('"'),
            "contentType": properties.content_settings.content_type,
            "contentLength": properties.size,
            "url": blob_client.url,
        },
        "dataVersion": "",
        "metadataVersion": "1",
    }

    payload = json.dumps(event)

    with ServiceBusClient(
        fully_qualified_namespace=namespace,
        credential=credential,
    ) as client:

        with client.get_queue_sender(
            queue_name=queue_name
        ) as sender:

            for number in (1, 2):
                message = ServiceBusMessage(
                    body=payload,
                    session_id=session_id,
                    message_id=str(uuid4()),
                )

                sender.send_messages(message)

                print(
                    f"[DUPLICATE EVENT SENT {number}] "
                    f"Event ID: {event_id}"
                )

    print("[TEST EVENTS SUBMITTED]")


if __name__ == "__main__":
    main()
