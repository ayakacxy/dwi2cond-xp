"""Runtime helpers shared by Numba-backed kernels and thread pools."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from numba import config, get_num_threads, set_num_threads, threading_layer


def set_available_numba_threads(workers: int) -> int:
    """Use at most the thread slots exposed by the current Numba runtime."""

    active = min(int(workers), int(config.NUMBA_NUM_THREADS))
    set_num_threads(active)
    return active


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
