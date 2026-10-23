from enum import Enum


class State(Enum):
    WAITING = "WAITING"
    SPEAKING = "SPEAKING"
    POSSIBLE_END = "POSSIBLE_END"
    TURN_COMPLETE = "TURN_COMPLETE"


class EndpointingController:
    def __init__(self, silence_threshold=0.5, min_speech_frames=3):
        self.speech_started_at = None
        self.state = State.WAITING
        self.silence_threshold = silence_threshold
        self.silence_started_at = None
        self.min_speech_frames = min_speech_frames
        self.speech_frames = 0

    def reset(self):
        self.speech_started_at = None
        self.state = State.WAITING
        self.silence_started_at = None
        self.speech_frames = 0

    def process(self, is_speech, timestamp):
        previous_state = self.state
        if self.state == State.WAITING:
            if is_speech:
                if self.speech_frames == 0:
                    self.speech_started_at = timestamp

                self.speech_frames += 1

                if self.speech_frames >= self.min_speech_frames:
                    self.state = State.SPEAKING
                    self.speech_frames = 0
            else:
                self.speech_frames = 0
                self.speech_started_at = None

        elif self.state == State.SPEAKING:
            if not is_speech:
                self.state = State.POSSIBLE_END
                self.silence_started_at = timestamp

        elif self.state == State.POSSIBLE_END:
            if is_speech:
                self.state = State.SPEAKING
                self.silence_started_at = None

            elif timestamp - self.silence_started_at >= (
                self.silence_threshold - 1e-9
            ):
                self.state = State.TURN_COMPLETE

        if self.state != previous_state:
            if self.state == State.SPEAKING and previous_state == State.WAITING:
                print(
                    f"{self.speech_started_at:.2f}s | SPEECH_STARTED "
                    f"(confirmed at {timestamp:.2f}s)"
                )
            else:
                print(
                    f"{timestamp:.2f}s | "
                    f"{previous_state.value} -> {self.state.value}"
                )
