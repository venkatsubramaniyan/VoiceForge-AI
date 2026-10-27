
import json
import os
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.servicebus import (
    ServiceBusClient,
    ServiceBusMessage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")


def main():
    namespace = os.environ[
        "SERVICEBUS_FULLY_QUALIFIED_NAMESPACE"
    ]
    queue_name = os.environ["SERVICEBUS_QUEUE_NAME"]
    session_id = os.environ["SERVICEBUS_SESSION_ID"]

    # Synthetic event with an unsupported event type.
    # No real Blob Storage operation is performed.
    event = {
        "id": str(uuid4()),
        "eventType": "VoiceForge.Test.InvalidEvent",
        "subject": "/test/invalid-event",
        "data": {
            "test": True
        },
        "dataVersion": "",
        "metadataVersion": "1",
    }

    message = ServiceBusMessage(
        body=json.dumps(event),
        session_id=session_id,
        message_id=str(uuid4()),
    )

    credential = DefaultAzureCredential()

    with ServiceBusClient(
        fully_qualified_namespace=namespace,
        credential=credential,
    ) as client:
        with client.get_queue_sender(
            queue_name=queue_name,
        ) as sender:
            sender.send_messages(message)

    print("[INVALID TEST EVENT SENT]")
    print("[EVENT ID]", event["id"])
    print("[EXPECTED] Worker moves event to dead-letter queue")


if __name__ == "__main__":
    main()
