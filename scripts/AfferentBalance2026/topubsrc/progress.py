"""Console progress for A/B; observes saved generations without altering the GA.

TTY output is redrawn in place. Redirected output contains plain, throttled
lines. No numerical callbacks, random generators or result files are changed.
"""
from contextlib import contextmanager, redirect_stdout
import json
from pathlib import Path
import sys
import threading
import time


def _duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


class ProgressBar:
    """Count completed units; ETA uses work completed during this invocation."""

    def __init__(self, total, label, *, initial=0, enabled=True, stream=None):
        if total <= 0 or not 0 <= initial <= total:
            raise ValueError('Expected total > 0 and 0 <= initial <= total')
        self.total, self.count, self.initial = total, initial, initial
        self.label, self.enabled = label, enabled
        self.stream = sys.stderr if stream is None else stream
        self.tty = self.stream.isatty()
        self.started = time.monotonic()
        self.last_write = float('-inf')
        self.width = 0
        self.visible = False
        self.log_pending = False
        self.lock = threading.RLock()

    def __enter__(self):
        self.update(self.count, force=True)
        return self

    def update(self, count, *, force=False, status=''):
        with self.lock:
            self.count = min(self.total, max(self.count, count))
            if not self.enabled:
                return
            now = time.monotonic()
            if not force and (self.log_pending or now-self.last_write < (0.2 if self.tty else 30.)):
                return
            elapsed = now-self.started
            done = self.count-self.initial
            eta = _duration(elapsed*(self.total-self.count)/done) if done else '--:--:--'
            if self.count == self.total:
                eta = '00:00:00'
            filled = int(20*self.count/self.total)
            bar = '#' * filled + '-' * (20-filled)
            line = (f'{self.label} [{bar}] {self.count}/{self.total} '
                    f'{100*self.count/self.total:5.1f}% '
                    f'elapsed {_duration(elapsed)} ETA {eta}')
            if status:
                line += f' ({status})'
            if self.tty:
                self.stream.write('\r' + line.ljust(self.width))
                self.width = len(line)
                self.visible = True
            else:
                self.stream.write(line + '\n')
            self.stream.flush()
            self.last_write = now

    def __exit__(self, exc_type, exc, traceback):
        status = 'completed' if exc_type is None and self.count == self.total else 'stopped'
        self.update(self.count, force=True, status=status)
        if self.enabled and self.tty:
            self.stream.write('\n')
            self.stream.flush()
            self.visible = False


class _TrainingOutput:
    """Keep ordinary checkpoint messages above the terminal progress bar."""

    def __init__(self, stream, bar):
        self.stream, self.bar = stream, bar

    def write(self, text):
        with self.bar.lock:
            if text and self.bar.visible:
                self.bar.stream.write('\r' + ' '*self.bar.width + '\r')
                self.bar.stream.flush()
                self.bar.visible = False
            result = self.stream.write(text)
            if text:
                self.bar.log_pending = not text.endswith('\n')
            return result

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def generation_progress(path, total, label, *, enabled=True):
    """Read the GA's atomically saved progress.json; stop polling on any exit.

    Generations count only after evaluation and checkpointing. Initial bank
    evaluation may take time at 0/total. A final read includes short runs that
    complete between polls. The monitor never writes to the training directory.
    """
    if not enabled:
        yield
        return
    path = Path(path)
    stopped = threading.Event()
    with ProgressBar(total, label) as bar:
        def refresh():
            try:
                record = json.loads(path.read_text())
            except (OSError, ValueError):
                return
            if not isinstance(record, dict):
                return
            count = record.get('generation')
            if record.get('generations') == total and type(count) is int and 0 <= count <= total:
                bar.update(count)

        def monitor():
            while not stopped.wait(0.2):
                refresh()

        thread = threading.Thread(target=monitor, name='generation-progress', daemon=True)
        thread.start()
        try:
            if bar.tty:
                with redirect_stdout(_TrainingOutput(sys.stdout, bar)):
                    yield
            else:
                yield
        finally:
            stopped.set()
            thread.join()
            refresh()
