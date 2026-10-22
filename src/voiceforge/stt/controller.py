
import queue
import threading
import uuid

from voiceforge.stt.failure_coordinator import STTFailureCoordinator
from voiceforge.stt.transcript_buffer import TranscriptBuffer


class STTController:
    def __init__(self, active_provider="azure"):
        self._lock = threading.RLock()

        self.error_queue = queue.Queue()
        self.coordinator = STTFailureCoordinator()

        self.transcript_buffer = TranscriptBuffer()
        self.failed_buffers = []

        self.active_provider = active_provider
        self.active_session_id = str(uuid.uuid4())

        self.pending_provider = None
        self.pending_session_id = None

        self._failed_session = None

    def receive_transcription(self, result, session_id):
        with self._lock:
            if (
                result.provider != self.active_provider
                or session_id != self.active_session_id
                or session_id == self._failed_session
            ):
                print("Ignoring transcription from inactive or failed session")
                return

            self.transcript_buffer.add(result)

    def report_error(self, provider, error_message, session_id):
        with self._lock:
            if (
                provider != self.active_provider
                or session_id != self.active_session_id
                or session_id == self._failed_session
            ):
                print("Ignoring error from inactive or failed session")
                return

            self._failed_session = session_id
            self.transcript_buffer.mark_failed()

            self.error_queue.put(
                (provider, error_message, session_id)
            )

    def process_next_error(self):
        try:
            provider, error_message, session_id = (
                self.error_queue.get_nowait()
            )
        except queue.Empty:
            return None

        try:
            with self._lock:
                if (
                    provider != self.active_provider
                    or session_id != self.active_session_id
                    or session_id != self._failed_session
                ):
                    print("Ignoring error from inactive session")
                    return None

                print("STT provider failed:", provider)
                print("Failure reason:", error_message)

                self.failed_buffers.append(
                    self.transcript_buffer
                )

                decision = self.coordinator.handle_failure(provider)

                print("Recovery decision:", decision)

                self.active_provider = None
                self.active_session_id = None
                self._failed_session = None

                if decision.startswith("fallback_to_"):
                    self.pending_provider = decision.removeprefix(
                        "fallback_to_"
                    )
                    self.pending_session_id = str(uuid.uuid4())

                    print(
                        "Prepared fallback provider:",
                        self.pending_provider
                    )
                else:
                    self.pending_provider = None
                    self.pending_session_id = None

                return decision

        finally:
            self.error_queue.task_done()

    def confirm_provider_started(self, provider):
        with self._lock:
            if provider != self.pending_provider:
                raise ValueError(
                    "Unexpected provider startup confirmation"
                )

            self.active_provider = self.pending_provider
            self.active_session_id = self.pending_session_id

            self.pending_provider = None
            self.pending_session_id = None

            self.transcript_buffer = TranscriptBuffer()

            print(
                "Activated STT provider:",
                self.active_provider
            )

    def reject_provider_startup(self):
        with self._lock:
            print(
                "Fallback startup failed:",
                self.pending_provider
            )

            self.pending_provider = None
            self.pending_session_id = None

            self.active_provider = None
            self.active_session_id = None
