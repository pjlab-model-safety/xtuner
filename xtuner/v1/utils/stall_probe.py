# Copyright (c) OpenMMLab. All rights reserved.

"""Writes a thread's Python stack while that thread stops moving inside a watched phase.

The NCCL watchdog aborts a rank whose collective stays incomplete for the process group timeout without
saying what the rank's thread was doing. Every ``period`` seconds the probe compares the watched thread's
stack with the previous one; once it has not changed for ``quiet`` seconds the stack is written to stderr
and to ``emit``, then again every ``repeat`` seconds, at most ``limit`` times per stall. While the probe
thread runs it re-arms a ``faulthandler`` timer, so a watched thread that blocks with the GIL held still
gets every thread's stack written to ``directory/stall-probe.<name>.err`` once the probe itself stops
running. It only runs with ``XTUNER_STALL_PROBE=1``.
"""

import faulthandler
import functools
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ParamSpec, TextIO, TypeVar, cast

from xtuner.v1.utils.type_helper import RemoteMethod


PERIOD = 30.0
QUIET = 60.0
REPEAT = 60.0
LIMIT = 10
FALLBACK = 120.0
FRAMES = 40

P = ParamSpec("P")
T = TypeVar("T")


class StallProbe:
    """A daemon thread that writes the watched thread's stack while that stack stops changing.

    Args:
        quiet (float): Seconds an unchanged stack is tolerated before the first write.
        period (float): Seconds between two comparisons.
        repeat (float): Seconds between two writes about one stall.
        limit (int): Most writes per stall.
        fallback (float): Seconds without a comparison after which ``faulthandler`` writes every thread.
        emit (Callable[[str], None] | None): Receives every write besides stderr.
        directory (Path | None): Directory that receives the fallback writes; the interpreter's stderr
            otherwise.
        name (str): Distinguishes the fallback file inside ``directory``.
    """

    def __init__(
        self,
        quiet: float = QUIET,
        period: float = PERIOD,
        repeat: float = REPEAT,
        limit: int = LIMIT,
        fallback: float = FALLBACK,
        emit: Callable[[str], None] | None = None,
        directory: Path | None = None,
        name: str = "probe",
    ) -> None:
        self.quiet = quiet
        self.period = period
        self.repeat = repeat
        self.limit = limit
        self.fallback = fallback
        self.emit = emit
        self.file: TextIO = sys.stderr
        if directory is not None:
            self.file = open(Path(directory) / f"stall-probe.{name}.err", "a", encoding="utf-8")
        self.phase: str | None = None
        self.tid = threading.get_ident()
        self.lock = threading.Lock()
        self.seen_phase: str | None = None
        self.last: tuple[tuple[str, int | None], ...] | None = None
        self.since = time.monotonic()
        self.dumped = 0
        self.last_dump = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._run, name="stall-probe", daemon=True)
        self.thread.start()

    @classmethod
    def maybe_start(
        cls,
        emit: Callable[[str], None] | None = None,
        directory: Path | None = None,
        name: str = "probe",
    ) -> "StallProbe | None":
        """Starts a probe only when ``XTUNER_STALL_PROBE=1``.

        Args:
            emit (Callable[[str], None] | None): Receives every write besides stderr.
            directory (Path | None): Directory that receives the fallback writes; the interpreter's stderr
                otherwise.
            name (str): Distinguishes the fallback file inside ``directory``.

        Returns:
            StallProbe | None: The probe, or None when disabled.
        """
        if os.getenv("XTUNER_STALL_PROBE", "0") != "1":
            return None
        return cls(emit=emit, directory=directory, name=name)

    @contextmanager
    def watch(self, phase: str) -> Iterator[None]:
        """Watches the calling thread until the context exits.

        Args:
            phase (str): Name written with every stack.
        """
        with self.lock:
            previous, self.phase, self.tid = self.phase, phase, threading.get_ident()
        try:
            yield
        finally:
            with self.lock:
                self.phase = previous

    def stop(self) -> None:
        """Stops the probe and cancels the fallback timer."""
        self.running = False
        self.thread.join(timeout=self.period + 5)
        faulthandler.cancel_dump_traceback_later()

    def _check(self) -> None:
        faulthandler.dump_traceback_later(self.fallback, repeat=True, file=self.file)
        with self.lock:
            phase, tid = self.phase, self.tid
        frame = None if phase is None else sys._current_frames().get(tid)
        if frame is None:
            self.seen_phase, self.last, self.dumped = phase, None, 0
            return
        if phase != self.seen_phase:
            self.seen_phase, self.last, self.dumped = phase, None, 0
        stack = traceback.extract_stack(frame)
        now = time.monotonic()
        current = tuple((item.filename, item.lineno) for item in stack)
        if current != self.last:
            self.last, self.since, self.dumped = current, now, 0
            return
        if self.dumped >= self.limit:
            return
        waited = now - (self.last_dump if self.dumped else self.since)
        if waited < (self.repeat if self.dumped else self.quiet):
            return
        self.dumped += 1
        self.last_dump = now
        head = (
            f"[stall-probe] pid {os.getpid()} rank {os.getenv('RANK', '?')} thread {tid}: '{phase}' unchanged"
            f" for {now - self.since:.0f}s (dump {self.dumped}/{self.limit})\n"
        )
        text = head + "".join(traceback.format_list(stack[-FRAMES:]))
        print(text, file=sys.stderr, flush=True)
        if self.emit is not None:
            self.emit(text)

    def _run(self) -> None:
        while self.running:
            time.sleep(self.period)
            try:
                self._check()
            except Exception:  # the probe must never take the rank down
                traceback.print_exc()


def watched(method: RemoteMethod[P, T]) -> RemoteMethod[P, T]:
    """Wraps a host RPC so that the host's ``stall_probe`` watches it; the Ray method decorator stays innermost."""
    name = method.__name__  # type: ignore[attr-defined]

    @functools.wraps(method)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> T:
        if self.stall_probe is None:
            return method(self, *args, **kwargs)
        with self.stall_probe.watch(name):
            return method(self, *args, **kwargs)

    return cast(RemoteMethod[P, T], wrapper)
