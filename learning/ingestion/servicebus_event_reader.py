
import json
import os

from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential
from azure.servicebus import ServiceBusClient


# Load configuration from the project's .env file.
load_dotenv()

NAMESPACE = os.environ["SERVICEBUS_FULLY_QUALIFIED_NAMESPACE"]
QUEUE_NAME = os.environ["SERVICEBUS_QUEUE_NAME"]
SESSION_ID = os.environ["SERVICEBUS_SESSION_ID"]


def main():
    credential = DefaultAzureCredential()

    print("[CONNECTING TO SERVICE BUS]")

    with ServiceBusClient(
        fully_qualified_namespace=NAMESPACE,
        credential=credential,
    ) as client:

        # This queue uses Service Bus sessions.
        with client.get_queue_receiver(
            queue_name=QUEUE_NAME,
            session_id=SESSION_ID,
        ) as receiver:

            # Peek is non-destructive.
            messages = receiver.peek_messages(
                max_message_count=1
            )

            if not messages:
                print("[NO MESSAGES FOUND]")
                return

            for message in messages:
                event = json.loads(str(message))

                print("[EVENT RECEIVED]")
                print("Event:", event.get("eventType"))
                print("Subject:", event.get("subject"))
                print("Event ID:", event.get("id"))

                data = event.get("data", {})

                print("Blob URL:", data.get("url"))
                print("Content Type:", data.get("contentType"))
                print("Content Length:", data.get("contentLength"))
                print("ETag:", data.get("eTag"))

                if event.get("eventType") == (
                    "Microsoft.Storage.BlobCreated"
                ):
                    print("[DOCUMENT UPLOAD DETECTED]")

            print("[MESSAGE PRESERVED IN QUEUE]")


if __name__ == "__main__":
    main()
