"""Local advisory locks with a small liveness signal visible across Docker Desktop mounts."""

import fcntl
import os
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread
from time import time
from typing import BinaryIO

_INTERVAL = 3
_MARK = b"vlm-curator:running\n"


def _fresh(handle: BinaryIO) -> bool:
    info = os.fstat(handle.fileno())
    return (
        info.st_size == len(_MARK)
        and time() - info.st_mtime < 4 * _INTERVAL
        and os.pread(handle.fileno(), len(_MARK), 0) == _MARK
    )


def file_busy(path: Path) -> bool:
    if path.is_symlink():
        raise ValueError("Invalid lock file")
    if not path.is_file():
        return False
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return _fresh(handle)


@contextmanager
def exclusive(path: Path):
    """Hold flock for exclusion. A heartbeat supplements observation across VM boundaries.

    The marker is cleared on a clean exit. Following a hard kill a new writer may
    need to wait up to 12 seconds. This is not a distributed lock for network storage.
    """
    if path.is_symlink():
        raise ValueError("Invalid lock file")
    with path.open("a+b") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if _fresh(handle):
            raise BlockingIOError("Recent activity from another writer")
        handle.seek(0)
        if handle.read(len(_MARK) + 1) not in (b"", _MARK):
            raise ValueError("Unexpected lock file contents")
        handle.truncate(0)
        handle.write(_MARK)
        handle.flush()
        stop = Event()

        def pulse():
            while not stop.wait(_INTERVAL):
                os.utime(handle.fileno())

        thread = Thread(target=pulse, name="checkpoint-lease", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
            handle.truncate(0)
