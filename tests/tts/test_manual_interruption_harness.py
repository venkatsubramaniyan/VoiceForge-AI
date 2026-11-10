import logging
import threading

import pytest

import manual_azure_interruption as manual


@pytest.mark.parametrize("value", [None, "", "0", "true", " 1", "1 "])
def test_manual_harness_requires_exact_dotenv_opt_in(value):
    assert not manual.enabled({manual.OPT_IN: value})


def test_manual_harness_accepts_explicit_opt_in():
    assert manual.enabled({manual.OPT_IN: "1"})


def test_disabled_harness_never_starts_azure_or_child(monkeypatch, capsys):
    monkeypatch.setattr(manual, "dotenv_values", lambda _path: {})

    def forbidden(*_args, **_kwargs):
        pytest.fail("Disabled manual harness must not start a child")

    monkeypatch.setattr(manual.subprocess, "Popen", forbidden)
    assert manual.main() == 2
    assert "Disabled" in capsys.readouterr().out


def test_enter_control_ignores_early_enter_and_handles_repeated_requests():
    playback_started = threading.Event()
    processed = threading.Event()
    keys = iter(["\r", "\r", "\r"])
    calls = []

    def read_key():
        key = next(keys)
        if calls:
            playback_started.set()
        calls.append("key")
        return key

    requests = []
    control = None

    def interrupt():
        requests.append(threading.get_ident())
        if len(requests) == 2:
            processed.set()
            control.stop.set()
        return len(requests) == 1

    control = manual.EnterControl(interrupt, playback_started, lambda: True, read_key)
    thread = threading.Thread(target=control.run)
    thread.start()
    try:
        assert processed.wait(timeout=1)
    finally:
        control.stop.set()
        thread.join(timeout=1)
    assert not thread.is_alive()
    assert control.error is None
    assert control.requested_at is not None
    assert len(requests) == 2
    assert requests == [thread.ident, thread.ident]


def test_console_control_error_requests_cleanup_and_exits():
    interrupted = threading.Event()

    def broken_console():
        raise OSError("fake console failure")

    control = manual.EnterControl(
        lambda: interrupted.set() or True,
        threading.Event(),
        broken_console,
        lambda: "",
    )
    thread = threading.Thread(target=control.run)
    thread.start()
    thread.join(timeout=1)
    assert not thread.is_alive()
    assert isinstance(control.error, OSError)
    assert interrupted.is_set()


def test_sdk_evidence_requires_stop_and_worker_shutdown():
    evidence = manual.SDKEvidence()
    with pytest.raises(RuntimeError, match="not verified"):
        evidence.check(100)
    for message in (
        "Azure Speech stop returned (stage=sdk_stop_wait elapsed_seconds=0.1)",
        "Azure Speech worker stopped (stage=sdk_worker_shutdown elapsed_seconds=0.1)",
    ):
        evidence.handle(logging.LogRecord("voiceforge.tts", logging.INFO, "", 0,
                                          message, (), None))
    evidence.check(100)
    evidence.completed_at = 99
    with pytest.raises(RuntimeError, match="already completed"):
        evidence.check(100)
    evidence.cleanup_warning = True
    with pytest.raises(RuntimeError, match="warnings/errors"):
        evidence.check(100)


@pytest.mark.parametrize("ctrl_c", [False, True])
def test_parent_watchdog_terminates_only_owned_child(monkeypatch, ctrl_c):
    monkeypatch.setattr(
        manual, "dotenv_values", lambda _path: {manual.OPT_IN: "1"}
    )
    monkeypatch.setattr(manual.sys, "platform", "win32")
    monkeypatch.setattr(manual.sys, "argv", ["manual_azure_interruption.py"])
    monkeypatch.setattr(manual.sys.stdin, "isatty", lambda: True)
    calls = []

    class Child:
        returncode = None
        waits = 0

        def wait(self, *, timeout):
            self.waits += 1
            calls.append(("wait", timeout))
            if self.waits == 1 and ctrl_c:
                raise KeyboardInterrupt
            if self.returncode is None:
                raise manual.subprocess.TimeoutExpired("fake child", timeout)
            return self.returncode

        def poll(self):
            return self.returncode

        def terminate(self):
            calls.append("terminate")
            self.returncode = 1

    monkeypatch.setattr(manual.subprocess, "Popen", lambda _args: Child())
    assert manual.main() == (130 if ctrl_c else 1)
    assert calls.count("terminate") == 1
