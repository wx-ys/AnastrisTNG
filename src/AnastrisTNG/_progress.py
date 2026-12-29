"""Shared progress displays for terminals, saved notebooks and redirected logs."""
import sys
import time
from threading import Event, Thread

from tqdm import tqdm

_notebook_display = None
if "ipykernel.zmqshell" in sys.modules:
    from IPython import get_ipython
    if getattr(get_ipython(), "kernel", None) is not None:
        from IPython.display import display as _notebook_display


def validate_progress(mode):
    if not (isinstance(mode, bool) or isinstance(mode, str) and mode == "auto"):
        raise ValueError("progress must be 'auto', True or False")


def progress_visible(mode):
    return mode is True or (mode == "auto" and (_notebook_display is not None or sys.stderr.isatty()))


def open_progress(mode, desc, *, started=None, **options):
    validate_progress(mode)
    desc = _display_text(desc)
    if progress_visible(mode):
        if _notebook_display is not None or not sys.stderr.isatty():
            return _TextProgressBar(desc=desc, started=started, notebook=_notebook_display is not None, **options)
        return _TerminalProgressBar(desc=desc, **options)
    return tqdm(desc=desc, disable=True, **options)


def _final_phase(detail, error):
    status = "Complete"
    if error is not None:
        status = "Interrupted" if isinstance(error, KeyboardInterrupt) else "Failed"
    return f"{status} ({detail})" if detail and detail != status else status


def _display_text(value):
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in str(value))


class _SafeProgressBar(tqdm):
    def set_description_str(self, desc=None, refresh=True):
        super().set_description_str(_display_text(desc or ""), refresh)

    def set_postfix_str(self, s="", refresh=True):
        super().set_postfix_str(_display_text(s), refresh)


class _TerminalProgressBar(_SafeProgressBar):
    def __exit__(self, exc_type, exc, traceback):
        self.set_postfix_str(_final_phase(self.postfix, exc), refresh=False)
        super().__exit__(exc_type, exc, traceback)


class _TextProgressBar(_SafeProgressBar):
    """Publish one plain-text notebook output, or occasional newline-delimited log messages."""

    def __init__(self, *, started=None, notebook=False, **options):
        super().__init__(gui=True, disable=False, mininterval=0.2 if notebook else 10.0, **options)
        self._notebook = notebook
        now = time.monotonic()
        self._started = now if started is None else started
        self._last_display = self._started
        self._closed = Event()
        # VS Code may still be clearing a previous run's outputs. Register the
        # display ID on the first throttled refresh, or publish the final text
        # directly if the operation finishes before then.
        self._handle = None
        # Particle reads already refresh their bar while waiting or assembling rows.
        if started is None:
            Thread(target=self._refresh_waiting, daemon=True).start()

    def _frame(self, now, status=None):
        elapsed = now - self._started
        rate = ""
        if self.unit == "B":
            total = self.format_sizeof(self.total, suffix="B") if self.total is not None else "?"
            amount = f"{self.format_sizeof(self.n, suffix='B')}/{total}"
            if not self.n and self.total is None and status is None:
                # The monitor refreshes once a second even before headers arrive.
                # Indicate activity without implying a fraction of bytes received.
                amount = "\u25d0\u25d3\u25d1\u25d2"[int(elapsed) % 4] if self._notebook else ""
            if self.n and elapsed > 0:
                rate = "avg " + self.format_sizeof(self.n / elapsed, suffix="B/s")
        else:
            amount = f"{self.n}/{self.total} {self.unit}"

        phase = status if status is not None else self.postfix or ("Reading" if self.n else "Waiting")
        header = f"{self.desc} | {phase}" if phase else self.desc
        bar = ""
        if self.total is not None and self.total > 0:
            percent = min(100, int(100 * self.n // self.total))
            filled = percent // 10
            full, empty = ("\u2588", "\u2591") if self._notebook else ("#", "-")
            bar = f"{full * filled}{empty * (10 - filled)}  {percent}%"
        metrics = " | ".join(filter(None, (bar, amount, f"{elapsed:.2f} s", rate)))
        return f"{header}\n{metrics}"

    def _publish(self, now, status=None):
        text = self._frame(now, status)
        if not self._notebook:
            print(text.replace("\n", " | "), file=sys.stderr, flush=True)
            return
        frame = {"text/plain": text}
        if self._handle is None:
            self._handle = _notebook_display(frame, raw=True, display_id=True)
        else:
            self._handle.update(frame, raw=True)

    def display(self, msg=None, pos=None):
        now = time.monotonic()
        if not self._closed.is_set() and now - self._last_display >= self.mininterval:
            self._last_display = now
            self._publish(now)

    def _refresh_waiting(self):
        interval = self.mininterval
        while not self._closed.wait(interval):
            self.refresh()
            interval = max(1.0, self.mininterval)

    def __exit__(self, exc_type, exc, traceback):
        try:
            # Synchronize with tqdm.refresh so a background tick cannot overwrite
            # the final frame. Always publish it, even immediately after an update.
            with self.get_lock():
                self._closed.set()
                phase = _final_phase(self.postfix, exc)
                if self._notebook and exc is None and self.total and self.n == self.total:
                    phase = self.postfix if self.postfix and self.postfix != "Complete" else ""
                self._publish(time.monotonic(), phase)
        finally:
            super().__exit__(exc_type, exc, traceback)
