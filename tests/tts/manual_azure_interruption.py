"""Opt-in Windows speaker test; run directly, not through pytest."""

import asyncio
import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path

from dotenv import dotenv_values


ROOT = Path(__file__).resolve().parents[2]
OPT_IN = "VOICEFORGE_RUN_AZURE_TTS_INTERRUPTION_MANUAL"
SESSION_TIMEOUT_SECONDS = 60
CLEANUP_TIMEOUT_SECONDS = 10
OBSERVATION_SECONDS = 3
CONFIRMATION_TIMEOUT_SECONDS = 20
PROCESS_TIMEOUT_SECONDS = 100
TEXT = (
    "This is the VoiceForge manual speaker interruption check. "
    "Listen until you clearly hear this voice, then press Enter to interrupt. "
    "The remaining sentences are deliberately longer than an ordinary reply. "
    "Imagine walking through a quiet garden in the early morning. "
    "A winding path passes a wooden bench and a small pond, where gentle "
    "ripples reflect the changing light. Beyond the pond, several tall trees "
    "provide shade for a group of bright flowers. You pause beside a stone "
    "bridge and notice a bird landing on the railing. Farther along the path, "
    "a gardener waters young plants and checks the soil around their roots. "
    "There is no need to wait for this paragraph to finish. Press Enter now "
    "if you can hear the speaker. After interruption, the voice should stop "
    "and no part of this buffered paragraph should resume. This harness "
    "measures software cancellation separately from what you actually hear. "
    "Only you can confirm whether the physical speaker stopped promptly."
)


def enabled(values: Mapping[str, str | None]) -> bool:
    return values.get(OPT_IN) == "1"


class SDKEvidence(logging.Handler):
    """Observe existing adapter stage logs without recording credentials or PCM."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.completed_at: float | None = None
        self.stop_returned = False
        self.worker_stopped = False
        self.cleanup_warning = False

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if "stage=synthesis_completion " in message:
            self.completed_at = time.monotonic()
        if message.startswith("Azure Speech stop returned "):
            self.stop_returned = True
        if message.startswith("Azure Speech worker stopped "):
            self.worker_stopped = True
        if record.levelno >= logging.WARNING:
            self.cleanup_warning = True

    def check(self, requested_at: float) -> None:
        if self.cleanup_warning:
            raise RuntimeError("TTS warnings/errors occurred; inspect logs, cleanup not verified")
        if self.completed_at is not None and self.completed_at < requested_at:
            raise RuntimeError(
                "Playback interrupted, but synthesis had already completed. "
                "Rerun and press Enter earlier to verify active Azure cancellation."
            )
        if not self.stop_returned or not self.worker_stopped:
            raise RuntimeError("Azure SDK stop/worker shutdown not verified in stage logs")


class EnterControl:
    """Polling console control with a bounded, joinable lifetime."""

    def __init__(
        self,
        interrupt: Callable[[], bool],
        playback_started: threading.Event,
        key_available: Callable[[], bool],
        read_key: Callable[[], str],
    ) -> None:
        self.interrupt = interrupt
        self.playback_started = playback_started
        self.key_available = key_available
        self.read_key = read_key
        self.stop = threading.Event()
        self.requested_at: float | None = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            while not self.stop.wait(0.02):
                if not self.key_available():
                    continue
                key = self.read_key()
                if key == "\x03":
                    self.error = KeyboardInterrupt()
                    self.interrupt()
                    return
                if key != "\r":
                    continue
                if not self.playback_started.is_set():
                    print("Device not started yet; wait until audible, then press Enter.")
                    continue
                requested_at = time.monotonic()
                if self.interrupt() and self.requested_at is None:
                    self.requested_at = requested_at
                    print(f"Interrupt requested: monotonic={requested_at:.6f}")
        except BaseException as error:
            self.error = error
            self.interrupt()


async def verify() -> None:
    import msvcrt

    import sounddevice as sd

    from voiceforge.tts import (
        LLMResponseAudioStreamer,
        PCMPlayback,
        StreamingInterruptionHandle,
        StreamingResponsePlayer,
        TTSStreamOrchestrator,
    )
    from voiceforge.tts.azure_speech_adapter import AzureSpeechTTSProvider

    started = threading.Event()
    devices = []
    cleanup_errors: list[Exception] = []

    class ObservedDevice:
        def __init__(self, **kwargs) -> None:
            self.device = sd.RawOutputStream(**kwargs)
            self.aborted = False
            self.closed = False
            devices.append(self)

        @property
        def latency(self):
            return self.device.latency

        def start(self) -> None:
            self.device.start()
            started.set()
            print("Device started. Once AUDIBLE, press Enter to interrupt.")

        def abort(self) -> None:
            try:
                self.device.abort()
                self.aborted = True
            except Exception as error:
                cleanup_errors.append(error)
                raise

        def close(self) -> None:
            try:
                self.device.close()
                self.closed = True
            except Exception as error:
                cleanup_errors.append(error)
                raise

    handle = StreamingInterruptionHandle()
    player = StreamingResponsePlayer(
        LLMResponseAudioStreamer(TTSStreamOrchestrator(AzureSpeechTTSProvider())),
        PCMPlayback(output_stream_factory=ObservedDevice),
    )
    control = EnterControl(handle.interrupt, started, msvcrt.kbhit, msvcrt.getwch)
    thread = threading.Thread(target=control.run, name="manual-tts-enter-control")
    task = asyncio.create_task(player.speak(TEXT))
    evidence = SDKEvidence()
    tts_logger = logging.getLogger("voiceforge.tts")
    tts_logger.addHandler(evidence)
    cancelled = False
    print("Starting real Azure synthesis and speaker output. No microphone is used.")
    thread.start()
    try:
        with handle.track(task):
            done, _ = await asyncio.wait({task}, timeout=SESSION_TIMEOUT_SECONDS)
            if not done:
                raise TimeoutError("No completed interruption within 60 seconds")
            completed_at = time.monotonic()
            try:
                await task
            except asyncio.CancelledError:
                cancelled = True
        control.stop.set()
        thread.join(timeout=1)
        if thread.is_alive():
            raise RuntimeError("Console control did not stop")
        if control.error is not None:
            raise control.error
        if control.requested_at is None or not cancelled:
            raise RuntimeError("Not verified: Enter must interrupt active audible playback")
        print(
            f"Response task completion observed: monotonic={completed_at:.6f}; "
            f"request-to-task latency={completed_at - control.requested_at:.3f}s "
            "(software, NOT measured speaker latency)"
        )
    finally:
        control.stop.set()
        thread.join(timeout=1)
        if not task.done():
            task.cancel()
        done, _ = await asyncio.wait({task}, timeout=CLEANUP_TIMEOUT_SECONDS)
        if done:
            # Retrieve errors even when the session deadline or Ctrl+C won the race.
            await asyncio.gather(task, return_exceptions=True)
        try:
            await asyncio.wait_for(
                player.shutdown(), timeout=CLEANUP_TIMEOUT_SECONDS
            )
        finally:
            tts_logger.removeHandler(evidence)
            if thread.is_alive() or not done:
                raise RuntimeError("Cleanup incomplete; outer process watchdog will bound exit")

    evidence.check(control.requested_at)
    if cleanup_errors or not devices or not all(
        device.aborted and device.closed for device in devices
    ):
        raise RuntimeError("Output device abort/close verification failed")
    if handle.interrupt():
        raise RuntimeError("Response handle remained active after completion")
    print("Device abort/close returned successfully; response handle is inactive.")
    print(f"Listen for {OBSERVATION_SECONDS} seconds: buffered speech must NOT resume.")
    await asyncio.sleep(OBSERVATION_SECONDS)
    while msvcrt.kbhit():
        msvcrt.getwch()
    print("Did audio stop promptly and stay silent? Press Y to confirm, N to fail.")
    deadline = time.monotonic() + CONFIRMATION_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if msvcrt.kbhit():
            key = msvcrt.getwch().lower()
            if key == "y":
                print("MANUAL PASS: audible interruption confirmed by operator.")
                print("SDK stop returned, worker stopped, and device abort/close returned. "
                      "Software timing does not measure physical speaker latency.")
                return
            if key == "n":
                raise RuntimeError("Operator reported delayed stop or resumed audio")
            if key == "\x03":
                raise KeyboardInterrupt
        await asyncio.sleep(0.02)
    raise TimeoutError("No manual audibility confirmation within 20 seconds")


def main() -> int:
    if not enabled(dotenv_values(ROOT / ".env")):
        print(f"Disabled. Set {OPT_IN}=1 in project-root .env to opt in.")
        return 2
    if sys.platform != "win32" or not sys.stdin.isatty():
        print("This manual test requires an interactive Windows console.")
        return 2
    if sys.argv[1:] == ["--child"]:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s %(message)s",
        )
        asyncio.run(verify())
        return 0

    # Bound even blocking SDK/device teardown or asyncio executor shutdown.
    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--child"])
    try:
        return process.wait(timeout=PROCESS_TIMEOUT_SECONDS)
    except KeyboardInterrupt:
        print("Ctrl+C: allowing child cancellation/cleanup up to 10 seconds.")
        try:
            process.wait(timeout=CLEANUP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            print("Cleanup did not finish; terminating only the harness child.")
        return 130
    except subprocess.TimeoutExpired:
        print("FAIL: 100-second watchdog expired; graceful cleanup not verified.")
        return 1
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
