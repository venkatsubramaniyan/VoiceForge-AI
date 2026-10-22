
import os
import queue
import threading

import sounddevice as sd
from deepgram import DeepgramClient
from deepgram.core.events import EventType
from deepgram.listen.v1.types import ListenV1Results
from dotenv import load_dotenv


SAMPLE_RATE = 16000
CHUNK_SIZE = 1600
audio_queue = queue.Queue(maxsize=20)


def microphone_callback(indata, frames, time_info, status):
    if status:
        print("MICROPHONE STATUS:", status)

    try:
        audio_queue.put_nowait(bytes(indata))
    except queue.Full:
        print("WARNING: Audio queue full; chunk dropped")


def on_message(message):
    if not isinstance(message, ListenV1Results):
        return

    if not message.channel.alternatives:
        return

    transcript = message.channel.alternatives[0].transcript.strip()

    if not transcript:
        return

    if message.is_final:
        print("FINAL:", transcript)
    else:
        print("PARTIAL:", transcript)


def main():
    load_dotenv()

    api_key = os.getenv("DEEPGRAM_API_KEY")
    if not api_key:
        raise ValueError("DEEPGRAM_API_KEY is missing from .env")

    client = DeepgramClient(api_key=api_key)

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
        blocksize=CHUNK_SIZE,
        callback=microphone_callback,
    ):
        print("Microphone started.")

        with client.listen.v1.connect(
            model="nova-3",
            language="en",
            encoding="linear16",
            sample_rate=SAMPLE_RATE,
            channels=1,
            interim_results=True,
            smart_format=True,
        ) as connection:

            connection.on(
                EventType.OPEN,
                lambda _: print("Deepgram connected")
            )
            connection.on(EventType.MESSAGE, on_message)
            connection.on(
                EventType.ERROR,
                lambda error: print("DEEPGRAM ERROR:", error)
            )
            connection.on(
                EventType.CLOSE,
                lambda _: print("Deepgram disconnected")
            )

            listener = threading.Thread(
                target=connection.start_listening,
                daemon=True,
            )
            listener.start()

            print("Speak now. Press Ctrl+C to stop.")

            try:
                while True:
                    audio_chunk = audio_queue.get(timeout=1)
                    connection.send_media(audio_chunk)

            except KeyboardInterrupt:
                print("\nStopping microphone stream...")

            except queue.Empty:
                print("No microphone audio available.")

            except Exception as error:
                print("STREAMING ERROR:", error)

            finally:
                try:
                    connection.send_finalize()
                except Exception as error:
                    print("Finalize skipped:", error)

                try:
                    connection.send_close_stream()
                except Exception as error:
                    print("Close stream skipped:", error)


if __name__ == "__main__":
    main()
