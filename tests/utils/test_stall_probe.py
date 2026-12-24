"""Tests for the stall probe."""

import ctypes
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from xtuner.v1.utils.stall_probe import StallProbe, watched


def _hold(seconds: float) -> None:
    time.sleep(seconds)


def _step_a() -> None:
    time.sleep(0.05)


def _step_b() -> None:
    time.sleep(0.05)


@pytest.fixture
def make_probe(tmp_path: Path):
    made = []

    def make(**overrides) -> tuple[StallProbe, list[str]]:
        lines: list[str] = []
        options = {"quiet": 0.2, "period": 0.02, "repeat": 0.05, "limit": 2} | overrides
        probe = StallProbe(emit=lines.append, directory=tmp_path, name="test", **options)
        made.append(probe)
        return probe, lines

    yield make

    for probe in made:
        probe.stop()


class TestStallProbe:
    def test_unchanged_stack_is_written_up_to_the_limit(self, make_probe, tmp_path):
        probe, lines = make_probe()
        with probe.watch("stalled"):
            _hold(1.0)
        assert len(lines) == 2
        assert "'stalled' unchanged for" in lines[0] and "(dump 1/2)" in lines[0]
        assert "_hold" in lines[0] and "time.sleep" in lines[0]
        assert "(dump 2/2)" in lines[1]
        assert (tmp_path / "stall-probe.test.err").read_text() == ""

    def test_moving_stack_is_not_written(self, make_probe):
        probe, lines = make_probe()
        with probe.watch("moving"):
            for _ in range(6):
                _step_a()
                _step_b()
        assert lines == []

    def test_nothing_is_written_outside_a_watched_phase(self, make_probe):
        _, lines = make_probe()
        _hold(0.5)
        assert lines == []

    def test_an_inner_phase_restores_the_outer_one(self, make_probe):
        probe, lines = make_probe(limit=1)
        with probe.watch("outer"):
            with probe.watch("inner"):
                pass
            _hold(0.6)
        assert len(lines) == 1 and "'outer'" in lines[0]

    def test_a_new_stall_is_written_again(self, make_probe):
        probe, lines = make_probe(limit=1)
        with probe.watch("twice"):
            _hold(0.6)
            _step_a()
            _step_b()
            _hold(0.6)
        assert len(lines) == 2

    def test_a_held_gil_still_gets_every_thread_written_by_the_interpreter(self, make_probe, tmp_path):
        probe, lines = make_probe(quiet=10, repeat=10, limit=1, fallback=0.4)
        _hold(0.15)
        ctypes.PyDLL(None).sleep(1)
        text = (tmp_path / "stall-probe.test.err").read_text()
        assert lines == []
        assert "Timeout (0:00:00.400000)!" in text
        assert "test_a_held_gil_still_gets_every_thread_written_by_the_interpreter" in text
        assert "_run" in text


class TestStart:
    def test_starts_only_when_the_environment_asks_for_it(self, monkeypatch):
        monkeypatch.delenv("XTUNER_STALL_PROBE", raising=False)
        assert StallProbe.maybe_start() is None
        monkeypatch.setenv("XTUNER_STALL_PROBE", "1")
        probe = StallProbe.maybe_start()
        assert probe is not None
        probe.stop()


class TestWatched:
    def test_names_the_phase_after_the_method_and_passes_arguments_through(self, make_probe):
        probe, _ = make_probe()
        seen = []
        original = probe.watch

        @contextmanager
        def watch(phase):
            seen.append(phase)
            with original(phase):
                yield

        probe.watch = watch

        class Host:
            stall_probe = probe

            @watched
            def rpc(self, value, factor=1):
                return value * factor

        assert Host().rpc(3, factor=2) == 6
        assert seen == ["rpc"]

    def test_calls_the_method_plainly_without_a_probe(self):
        class Host:
            stall_probe = None

            @watched
            def rpc(self):
                return "done"

        assert Host().rpc() == "done"
