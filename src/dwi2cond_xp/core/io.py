"""Write large NIfTI files with parallel standard gzip while keeping small/uncompressed behavior."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
import gzip
import io
import operator
import os
from pathlib import Path
import tempfile
from threading import BoundedSemaphore

import nibabel as nib


_PARALLEL_MIN_BYTES = 8 * 1024 * 1024
_GZIP_BLOCK_BYTES = 4 * 1024 * 1024
_MAX_COMPRESSION_WORKERS = 8


class _GzipSink(io.RawIOBase):
    """Compress NiBabel serialized byte chunks directly without writing an uncompressed temp file."""

    def __init__(self, writer: NiftiWriter, output) -> None:
        self.writer = writer
        self.output = output
        self.buffer = bytearray()
        self.pending: deque[Future[bytes]] = deque()
        self.position = 0

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        target = offset if whence == 0 else self.position + offset
        if whence not in (0, 1) or target < self.position:
            raise io.UnsupportedOperation("NIfTI compression stream cannot seek backwards")
        while target > self.position:
            self.write(bytes(min(target - self.position, _GZIP_BLOCK_BYTES)))
        return self.position

    def write(self, data) -> int:
        view = memoryview(data).cast("B")
        size = len(view)
        while view:
            if not self.buffer and len(view) >= _GZIP_BLOCK_BYTES:
                self._submit_bytes(bytes(view[:_GZIP_BLOCK_BYTES]))
                view = view[_GZIP_BLOCK_BYTES:]
                continue
            take = min(len(view), _GZIP_BLOCK_BYTES - len(self.buffer))
            self.buffer.extend(view[:take])
            view = view[take:]
            if len(self.buffer) == _GZIP_BLOCK_BYTES:
                self._submit()
        self.position += size
        return size

    def _write_next(self) -> None:
        future = self.pending.popleft()
        try:
            self.output.write(future.result())
        finally:
            self.writer._slots.release()

    def _submit_bytes(self, payload: bytes) -> None:
        # Share the stage budget; drain this file's own chunks first to avoid deadlock.
        while not self.writer._slots.acquire(blocking=False):
            if self.pending:
                self._write_next()
            else:
                self.writer._slots.acquire()
                break
        try:
            future = self.writer._executor.submit(
                gzip.compress, payload, 1, mtime=0,
            )
        except BaseException:
            self.writer._slots.release()
            raise
        self.pending.append(future)

    def _submit(self) -> None:
        self._submit_bytes(bytes(self.buffer))
        self.buffer.clear()

    def finish(self) -> None:
        if self.buffer:
            self._submit()
        while self.pending:
            self._write_next()

    def discard(self) -> None:
        # On failure, wait for owned tasks to finish and return permits before raising.
        while self.pending:
            future = self.pending.popleft()
            try:
                future.result()
            except BaseException:
                pass
            finally:
                self.writer._slots.release()


class NiftiWriter:
    """Share compression threads and in-flight chunk limits across one stage."""

    def __init__(self, workers: int = 1) -> None:
        count = operator.index(workers)
        if count < 1:
            raise ValueError("workers must be a positive integer")
        self.workers = min(count, _MAX_COMPRESSION_WORKERS)
        self._executor = ThreadPoolExecutor(max_workers=self.workers)
        self._slots = BoundedSemaphore(self.workers)

    def __enter__(self) -> NiftiWriter:
        return self

    def __exit__(self, *exception: object) -> None:
        self._executor.shutdown(wait=True)

    def save(self, image: nib.spatialimages.SpatialImage, filename: str | Path) -> None:
        """Atomically replace target after compression completes; temp file lives beside target."""

        destination = Path(filename)
        elements = 1
        for size in image.shape:
            elements *= size
        storage_bytes = elements * image.get_data_dtype().itemsize
        if (
            self.workers == 1
            or not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image))
            or not destination.name.lower().endswith(".nii.gz")
            or storage_bytes < _PARALLEL_MIN_BYTES
        ):
            # Acquire a stage permit on the plain nib.save path too to bound concurrent I/O.
            with self._slots:
                nib.save(image, str(destination))
            return

        staged: Path | None = None
        sink = None
        try:
            descriptor, name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".gz-part", dir=destination.parent
            )
            os.close(descriptor)
            staged = Path(name)
            with staged.open("wb") as output:
                sink = _GzipSink(self, output)
                # Delegate header, scaling, endianness, and extensions to NiBabel's writer.
                original_map = image.file_map
                consumed = {
                    key: image.header[key].copy()
                    for key in ("scl_slope", "scl_inter", "vox_offset")
                }
                try:
                    image.to_file_map({
                        "image": nib.FileHolder(fileobj=sink),
                    })
                    sink.finish()
                except BaseException:
                    # Compression may fail mid-serialization; restore header fields before re-raising.
                    for key, value in consumed.items():
                        image.header[key] = value
                    raise
                finally:
                    image.file_map = original_map
            staged.replace(destination)
        finally:
            if sink is not None:
                sink.discard()
            if staged is not None:
                staged.unlink(missing_ok=True)


def save_nifti(
    image: nib.spatialimages.SpatialImage,
    filename: str | Path,
    *,
    writer: NiftiWriter | None = None,
    workers: int = 1,
) -> None:
    """Use a shared stage writer when provided, or manage a local writer lifecycle otherwise."""

    if writer is not None:
        writer.save(image, filename)
    else:
        with NiftiWriter(workers) as temporary_writer:
            temporary_writer.save(image, filename)
