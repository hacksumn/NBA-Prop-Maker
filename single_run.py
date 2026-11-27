"""Nonblocking OS-held pipeline lock; process exit releases ownership automatically."""
from __future__ import annotations

import json
import os
import socket
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


class AlreadyRunningError(RuntimeError):
    """A cooperating pipeline process already owns this workspace's run lock."""


@contextmanager
def single_run_lock(path):
    """Hold one stable inode/Windows byte lock; never unlink a lock during release.

    Metadata is diagnostic only. Stale PIDs never prevent a subsequent run because
    the OS lock, not file existence or PID probing, determines ownership.
    """
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        if path.stat().st_size == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise AlreadyRunningError(
                f'Another run_daily.py is running for this workspace ({path}); '
                'no pipeline steps started. Wait for that run to finish.'
            ) from exc
        try:
            metadata = {'pid': os.getpid(), 'host': socket.gethostname(),
                        'started_utc': datetime.now(timezone.utc).isoformat()}
            # a+b appends on writes; truncate only while owning the OS lock.
            handle.truncate(1)
            handle.write(json.dumps(metadata).encode('utf-8'))
            handle.flush()
            yield metadata
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
