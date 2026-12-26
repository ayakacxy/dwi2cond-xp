"""Runtime helpers shared by Numba-backed kernels and thread pools."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import threading

from numba import config, get_num_threads, set_num_threads, threading_layer


_THREAD_LOCK = threading.RLock()
_SHARED_DEPTH = 0


def set_available_numba_threads(workers: int) -> int:
    """Use at most the thread slots exposed by the current Numba runtime."""

    active = min(int(workers), int(config.NUMBA_NUM_THREADS))
    set_num_threads(active)
    return active


@contextmanager
def numba_threads(workers: int) -> Iterator[int]:
    """Atomically set and restore Numba's process-global thread count."""

    with _THREAD_LOCK:
        shared = _SHARED_DEPTH > 0
        shared_active = min(int(workers), get_num_threads()) if shared else 0
    if shared:
        yield shared_active
        return
    with _THREAD_LOCK:
        if _SHARED_DEPTH > 0:
            shared = True
            shared_active = min(int(workers), get_num_threads())
        else:
            previous = get_num_threads()
            active = set_available_numba_threads(workers)
    if shared:
        yield shared_active
        return
    try:
        yield active
    finally:
        with _THREAD_LOCK:
            set_num_threads(previous)


@contextmanager
def shared_numba_threads(workers: int) -> Iterator[int]:
    """Pin a shared thread-safe Numba pool across concurrent caller threads."""

    global _SHARED_DEPTH
    with _THREAD_LOCK:
        previous = get_num_threads()
        active = set_available_numba_threads(workers)
        _SHARED_DEPTH += 1
    try:
        yield active
    finally:
        with _THREAD_LOCK:
            _SHARED_DEPTH -= 1
            if _SHARED_DEPTH == 0:
                set_num_threads(previous)


def configure_numba_worker() -> None:
    """Limit each outer Python worker to one inner Numba thread."""

    set_num_threads(1)


def create_numba_executor(
    workers: int, item_count: int
) -> tuple[ThreadPoolExecutor | None, int]:
    """Select a safe outer/inner parallel layout for the active Numba backend."""

    previous_numba_threads = get_num_threads()
    if workers > 1 and threading_layer() != "workqueue":
        return (
            ThreadPoolExecutor(
                max_workers=min(workers, item_count),
                initializer=configure_numba_worker,
            ),
            previous_numba_threads,
        )
    set_available_numba_threads(workers)
    return None, previous_numba_threads


def shutdown_numba_executor(
    executor: ThreadPoolExecutor | None, previous_numba_threads: int
) -> None:
    """Close an outer executor or restore the serial caller's Numba thread mask."""

    if executor is not None:
        executor.shutdown()
    else:
        set_num_threads(previous_numba_threads)
