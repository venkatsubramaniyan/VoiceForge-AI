
import os
import queue
import threading

import sounddevice as sd
from deepgram import DeepgramClient
from deepgram.core.events import EventType
from deepgram.listen.v1.types import ListenV1Results
from dotenv import load_dotenv

from voiceforge.stt.interface import STTInterface
from voiceforge.stt.models import TranscriptionResult


class DeepgramSTTAdapter(STTInterface):

    def __init__(self, on_transcription, on_error):
        load_dotenv()

        self.on_transcription = on_transcription
        self.on_error = on_error

        api_key = os.getenv("DEEPGRAM_API_KEY")
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is missing from .env")

        self.client = DeepgramClient(api_key=api_key)

        self.audio_queue = queue.Queue(maxsize=20)
        self.lifecycle_lock = threading.RLock()

        self.running = False
        self.stopping = False
        self.failure_reported = False
        self.state = "idle"

        self.sender_finished = threading.Event()
        self.audio_drain_successful = threading.Event()
        self.final_received = threading.Event()

        self.shutdown_finalizing = False

        self.connection_context = None
        self.connection = None
        self.microphone = None
        self.listener_thread = None
        self.sender_thread = None

    def microphone_callback(self, indata, frames, time_info, status):
        if status:
            self.on_error(f"Microphone status: {status}")

        if not self.running or self.stopping:
            return

        try:
            self.audio_queue.put_nowait(bytes(indata))
        except queue.Full:
            self.report_failure(
                "Incomplete audio delivery: "
                "microphone audio queue overflow; chunk dropped"
            )

    def handle_message(self, message):
        if not isinstance(message, ListenV1Results):
            return

        if not message.channel.alternatives:
            return

        text = message.channel.alternatives[0].transcript.strip()

        if text:
            self.on_transcription(
                TranscriptionResult(
                    text=text,
                    is_final=message.is_final,
                    provider="deepgram"
                )
            )

        if message.is_final and self.shutdown_finalizing:
            self.final_received.set()

    def report_failure(self, error):
        with self.lifecycle_lock:
            if self.failure_reported:
                return

            self.failure_reported = True
            self.running = False

            if not self.stopping:
                self.state = "failed"

        self.on_error(str(error))

    def handle_error(self, error):
        if not self.stopping:
            self.report_failure(
                f"Deepgram runtime error: {error}"
            )

    def handle_close(self, event):
        if self.running and not self.stopping:
            self.report_failure(
                "Deepgram connection closed unexpectedly"
            )

    def send_audio(self):
        """
        Send queued audio chunks to Deepgram.

        sender_finished:
            Set whenever this thread exits.

        audio_drain_successful:
            Set only if the sender exits normally with
            an empty queue and no detected failure.
        """

        successful = False

        try:
            while True:
                try:
                    chunk = self.audio_queue.get(timeout=0.2)

                except queue.Empty:
                    if self.stopping:
                        successful = (
                            self.audio_queue.empty()
                            and not self.failure_reported
                        )
                        break

                    if not self.running:
                        break

                    continue

                try:
                    if self.connection is None:
                        raise RuntimeError(
                            "Deepgram connection is unavailable"
                        )

                    self.connection.send_media(chunk)

                except Exception as error:
                    self.report_failure(
                        f"Deepgram audio streaming failed: {error}"
                    )
                    break

                finally:
                    self.audio_queue.task_done()

        finally:
            if successful:
                self.audio_drain_successful.set()

            self.sender_finished.set()

    def start(self):
        with self.lifecycle_lock:
            if self.state != "idle":
                self.on_error(
                    f"Cannot start Deepgram adapter: state is {self.state}"
                )
                return False

            self.state = "starting"
            self.running = False
            self.stopping = False
            self.failure_reported = False
            self.shutdown_finalizing = False

            self.sender_finished.clear()
            self.audio_drain_successful.clear()
            self.final_received.clear()

            self.audio_queue = queue.Queue(maxsize=20)

        try:
            self.microphone = sd.RawInputStream(
                samplerate=16000,
                channels=1,
                dtype="int16",
                blocksize=1600,
                callback=self.microphone_callback
            )
            self.microphone.start()

            self.connection_context = self.client.listen.v1.connect(
                model="nova-3",
                language="en",
                encoding="linear16",
                sample_rate=16000,
                channels=1,
                interim_results=True,
                smart_format=True
            )

            self.connection = self.connection_context.__enter__()

            self.connection.on(
                EventType.MESSAGE,
                self.handle_message
            )
            self.connection.on(
                EventType.ERROR,
                self.handle_error
            )
            self.connection.on(
                EventType.CLOSE,
                self.handle_close
            )

            with self.lifecycle_lock:
                self.running = True
                self.state = "running"

            self.listener_thread = threading.Thread(
                target=self.connection.start_listening,
                daemon=True
            )
            self.listener_thread.start()

            self.sender_thread = threading.Thread(
                target=self.send_audio,
                daemon=True
            )
            self.sender_thread.start()

            print("Deepgram STT recognition started.")
            return True

        except Exception as error:
            self.report_failure(
                f"Deepgram startup failed: {error}"
            )
            self.stop()
            return False

    def stop(self):
        with self.lifecycle_lock:
            if self.state in ("idle", "stopping"):
                return

            was_running = self.state == "running"

            self.stopping = True
            self.state = "stopping"

        try:
            # 1. Stop capturing new microphone audio.
            if self.microphone is not None:
                self.microphone.stop()
                self.microphone.close()
                self.microphone = None

            # 2. Wait for queued audio to be transmitted.
            if self.sender_thread is not None:
                completed = self.sender_finished.wait(timeout=3)

                if not completed:
                    self.report_failure(
                        "Incomplete audio delivery: "
                        "sender did not finish within 3 seconds"
                    )

                self.sender_thread.join(timeout=1)

                if not self.sender_thread.is_alive():
                    self.sender_thread = None

            # 3. Check whether the queue was drained successfully.
            # No sender thread exists in certain startup-failure
            # paths, so successful draining is not assumed.
            if was_running and not self.audio_drain_successful.is_set():
                self.report_failure(
                    "Incomplete audio delivery: "
                    "audio queue was not drained successfully"
                )

            # 4. Request finalization only after successful draining.
            if (
                was_running
                and self.connection is not None
                and self.audio_drain_successful.is_set()
                and not self.failure_reported
            ):
                self.final_received.clear()
                self.shutdown_finalizing = True

                try:
                    self.connection.send_finalize()

                    print(
                        "Waiting for Deepgram final transcription..."
                    )

                    received = self.final_received.wait(timeout=3)

                    if not received:
                        print(
                            "No additional final transcription "
                            "received before timeout."
                        )

                except Exception as error:
                    self.report_failure(
                        f"Deepgram finalization failed: {error}"
                    )

                finally:
                    self.shutdown_finalizing = False

            # 5. Close the WebSocket stream.
            if self.connection is not None:
                try:
                    self.connection.send_close_stream()
                except Exception as error:
                    self.on_error(
                        f"Deepgram close stream failed: {error}"
                    )

            if self.connection_context is not None:
                try:
                    self.connection_context.__exit__(
                        None, None, None
                    )
                except Exception as error:
                    self.on_error(
                        f"Deepgram context cleanup failed: {error}"
                    )

                self.connection_context = None
                self.connection = None

            if self.listener_thread is not None:
                self.listener_thread.join(timeout=2)
                self.listener_thread = None

        finally:
            with self.lifecycle_lock:
                self.running = False
                self.stopping = False
                self.shutdown_finalizing = False
                self.state = "idle"

        print("Deepgram STT recognition stopped.")
