
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


# Load the existing worker without changing its code.
WORKER_FILE = (
    Path(__file__).resolve().parents[1]
    / "automatic_document_ingestion.py"
)

spec = importlib.util.spec_from_file_location(
    "automatic_document_ingestion",
    WORKER_FILE,
)

worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


class RetryRecoveryTests(unittest.TestCase):

    def run_worker_with_messages(
        self,
        messages,
        processing_results,
    ):
        receiver = MagicMock()

        # Simulate incoming messages, then stop the
        # continuous loop using KeyboardInterrupt.
        receiver.receive_messages.side_effect = [
            [message] for message in messages
        ] + [KeyboardInterrupt()]

        receiver_context = MagicMock()
        receiver_context.__enter__.return_value = receiver

        service_bus = MagicMock()
        service_bus.get_queue_receiver.return_value = (
            receiver_context
        )

        service_bus_context = MagicMock()
        service_bus_context.__enter__.return_value = (
            service_bus
        )

        with (
            patch.object(worker, "DefaultAzureCredential"),
            patch.object(
                worker,
                "create_clients",
                return_value=(None, None, None),
            ),
            patch.object(
                worker,
                "ServiceBusClient",
                return_value=service_bus_context,
            ),
            patch.object(worker, "AutoLockRenewer"),
            patch.object(
                worker,
                "process_event",
                side_effect=processing_results,
            ) as process_mock,
            patch.object(worker.time, "sleep"),
        ):
            with self.assertRaises(KeyboardInterrupt):
                worker.main()

        return receiver, process_mock

    def test_temporary_failure_then_success(self):
        print("\n[TEST 1 - RETRY RECOVERY]")

        # Represent two delivery attempts for the
        # same logical Service Bus message.
        first_delivery = MagicMock()
        first_delivery.delivery_count = 1

        second_delivery = MagicMock()
        second_delivery.delivery_count = 2

        receiver, processor = (
            self.run_worker_with_messages(
                messages=[
                    first_delivery,
                    second_delivery,
                ],
                processing_results=[
                    RuntimeError("Temporary failure"),
                    None,
                ],
            )
        )

        self.assertEqual(processor.call_count, 2)

        receiver.abandon_message.assert_called_once_with(
            first_delivery
        )

        receiver.complete_message.assert_called_once_with(
            second_delivery
        )

        receiver.dead_letter_message.assert_not_called()

        print("[TEMPORARY FAILURE RETRIED]")
        print("[SECOND ATTEMPT COMPLETED]")
        print("[TEST 1 PASSED]")

    def test_max_attempts_dead_letter(self):
        print("\n[TEST 2 - RETRY EXHAUSTION]")

        message = MagicMock()
        message.delivery_count = worker.MAX_ATTEMPTS

        receiver, processor = (
            self.run_worker_with_messages(
                messages=[message],
                processing_results=[
                    RuntimeError("Persistent failure"),
                ],
            )
        )

        self.assertEqual(processor.call_count, 1)

        receiver.dead_letter_message.assert_called_once()

        args, kwargs = (
            receiver.dead_letter_message.call_args
        )

        self.assertIs(args[0], message)
        self.assertEqual(
            kwargs["reason"],
            "ProcessingFailed",
        )

        receiver.complete_message.assert_not_called()
        receiver.abandon_message.assert_not_called()

        print("[MAXIMUM ATTEMPTS REACHED]")
        print("[MESSAGE DEAD-LETTERED]")
        print("[TEST 2 PASSED]")


if __name__ == "__main__":
    unittest.main(verbosity=2)
