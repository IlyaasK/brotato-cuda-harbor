"""Exclusive host-mounted flock mutex for serializing GPU 0 execution across containers.

Multiple Harbor rollouts (-n 4..6) think, edit, and compile on CPU concurrently
while acquiring this read-only bind-mounted host lock ONLY during GPU kernel
execution (fidelity gates, CUDA graph, memcheck, and paired timing).

On Linux, flock(2) LOCK_EX succeeds on an O_RDONLY file descriptor, so mounting
the host lock file read-only (:ro) into both agent and verifier containers lets
every process serialize on the shared host inode without being able to unlink,
truncate, or mutate the lock file.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import time
from typing import Iterator

DEFAULT_LOCK_PATH = "/run/brotato-gpu0.lock"


class GpuLockError(RuntimeError):
    """Fail-closed GPU lock acquisition or presence error."""


@contextlib.contextmanager
def acquire_gpu_lock(
    *,
    lock_path: str | None = None,
    timeout_sec: float = 1800.0,
    require: bool | None = None,
    poll_interval: float = 0.25,
    telemetry: dict | None = None,
) -> Iterator[float]:
    """Acquire exclusive flock on the shared GPU lock file.

    Yields wait duration in seconds. Fails closed if `require` is True (or
    BROTATO_REQUIRE_GPU_LOCK=1) and the lock file is absent or a symlink.
    """
    path = lock_path or os.environ.get("BROTATO_GPU_LOCK", DEFAULT_LOCK_PATH)
    if require is None:
        require = os.environ.get("BROTATO_REQUIRE_GPU_LOCK", "0").strip() == "1"

    if not os.path.exists(path):
        if require:
            raise GpuLockError(f"required GPU lock file missing: {path}")
        if telemetry is not None:
            telemetry["gpu_lock_active"] = False
            telemetry["gpu_lock_wait_sec"] = 0.0
        yield 0.0
        return

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise GpuLockError(f"failed to open GPU lock {path}: {exc}") from exc

    t0 = time.monotonic()
    acquired = False
    try:
        deadline = t0 + max(1.0, float(timeout_sec))
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EINTR):
                    raise GpuLockError(f"flock({path}) failed: {exc}") from exc
                if time.monotonic() >= deadline:
                    raise GpuLockError(
                        f"timed out after {timeout_sec:.1f}s waiting for GPU lock {path}"
                    ) from exc
                time.sleep(poll_interval)
        wait_sec = round(time.monotonic() - t0, 4)
        if telemetry is not None:
            telemetry["gpu_lock_active"] = True
            telemetry["gpu_lock_path"] = path
            telemetry["gpu_lock_wait_sec"] = wait_sec
        yield wait_sec
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass
