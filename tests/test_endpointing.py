import contextlib
import io
import unittest

from voiceforge.endpointing import EndpointingController, State


class EndpointingControllerTests(unittest.TestCase):
    def process_quietly(self, controller, is_speech, timestamp):
        with contextlib.redirect_stdout(io.StringIO()):
            controller.process(is_speech, timestamp)

    def confirm_speech(self, controller, start=0.0):
        for frame in range(3):
            self.process_quietly(controller, True, start + frame * 0.032)

    def test_three_positive_frames_confirm_speech(self):
        controller = EndpointingController()

        self.process_quietly(controller, True, 0.0)
        self.process_quietly(controller, True, 0.032)
        self.assertEqual(controller.state, State.WAITING)

        self.process_quietly(controller, True, 0.064)
        self.assertEqual(controller.state, State.SPEAKING)

    def test_isolated_positive_frames_are_rejected(self):
        controller = EndpointingController()

        for timestamp in (0.0, 0.064, 0.128):
            self.process_quietly(controller, True, timestamp)
            self.process_quietly(controller, False, timestamp + 0.032)

        self.assertEqual(controller.state, State.WAITING)
        self.assertEqual(controller.speech_frames, 0)
        self.assertIsNone(controller.speech_started_at)

    def test_speech_onset_is_first_positive_frame(self):
        controller = EndpointingController()
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            controller.process(True, 0.032)
            controller.process(True, 0.064)
            controller.process(True, 0.096)

        self.assertEqual(controller.speech_started_at, 0.032)
        self.assertIn(
            "0.03s | SPEECH_STARTED (confirmed at 0.10s)",
            output.getvalue(),
        )

    def test_interrupted_confirmation_resets_candidate_onset(self):
        controller = EndpointingController()

        self.process_quietly(controller, True, 0.1)
        self.process_quietly(controller, True, 0.2)
        self.process_quietly(controller, False, 0.3)

        self.assertEqual(controller.speech_frames, 0)
        self.assertIsNone(controller.speech_started_at)

        self.process_quietly(controller, True, 0.4)
        self.process_quietly(controller, True, 0.5)
        self.process_quietly(controller, True, 0.6)

        self.assertEqual(controller.state, State.SPEAKING)
        self.assertEqual(controller.speech_started_at, 0.4)

    def test_300_ms_pause_does_not_complete_500_ms_turn(self):
        controller = EndpointingController(silence_threshold=0.5)
        self.confirm_speech(controller)
        self.process_quietly(controller, False, 0.096)
        self.process_quietly(controller, False, 0.396)

        self.assertEqual(controller.state, State.POSSIBLE_END)

    def test_600_ms_pause_completes_turn(self):
        controller = EndpointingController(silence_threshold=0.5)
        self.confirm_speech(controller)
        self.process_quietly(controller, False, 0.096)
        self.process_quietly(controller, False, 0.696)

        self.assertEqual(controller.state, State.TURN_COMPLETE)

    def test_multiple_consecutive_turns(self):
        controller = EndpointingController(silence_threshold=0.5)
        completions = 0
        events = [
            (True, 0.032),
            (True, 0.064),
            (True, 0.096),
            (False, 0.128),
            (False, 0.728),
            (True, 0.760),
            (True, 0.792),
            (True, 0.824),
            (False, 0.856),
            (False, 1.456),
        ]

        for is_speech, timestamp in events:
            self.process_quietly(controller, is_speech, timestamp)
            if controller.state == State.TURN_COMPLETE:
                completions += 1
                controller.reset()

        self.assertEqual(completions, 2)
        self.assertEqual(controller.state, State.WAITING)

    def test_reset_clears_candidate_and_turn_state(self):
        controller = EndpointingController()
        self.process_quietly(controller, True, 0.0)
        self.process_quietly(controller, True, 0.032)
        controller.reset()

        self.assertEqual(controller.state, State.WAITING)
        self.assertIsNone(controller.speech_started_at)
        self.assertIsNone(controller.silence_started_at)
        self.assertEqual(controller.speech_frames, 0)

        self.confirm_speech(controller, start=0.1)
        self.process_quietly(controller, False, 0.196)
        controller.reset()

        self.assertEqual(controller.state, State.WAITING)
        self.assertIsNone(controller.speech_started_at)
        self.assertIsNone(controller.silence_started_at)
        self.assertEqual(controller.speech_frames, 0)

    def test_recording_end_does_not_complete_unfinished_turn(self):
        controller = EndpointingController(silence_threshold=0.5)
        self.confirm_speech(controller)
        self.process_quietly(controller, False, 0.096)
        self.process_quietly(controller, False, 0.396)

        self.assertEqual(controller.state, State.POSSIBLE_END)
        self.assertNotEqual(controller.state, State.TURN_COMPLETE)


if __name__ == "__main__":
    unittest.main()
