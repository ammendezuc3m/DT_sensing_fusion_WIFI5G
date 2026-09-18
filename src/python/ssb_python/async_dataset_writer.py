"""Bounded asynchronous writer for live receiver datasets."""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path
from typing import BinaryIO

import numpy as np


class AsyncDatasetWriter:
    """Keep filesystem stalls out of the live acquisition/processing loop."""

    _STOP = object()

    def __init__(
        self,
        jsonl_path: Path,
        *,
        truncate: bool,
        binary_paths: dict[str, Path] | None = None,
        max_pending: int = 128,
        flush_every: int = 25,
    ) -> None:
        self._jsonl_path = Path(jsonl_path)
        self._truncate = truncate
        self._binary_paths = {
            key: Path(path) for key, path in (binary_paths or {}).items()
        }
        self._queue: queue.Queue[object] = queue.Queue(maxsize=max_pending)
        self._flush_every = flush_every
        self._error: BaseException | None = None
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="async-dataset-writer",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        row: dict,
        binaries: dict[str, np.ndarray] | None = None,
    ) -> None:
        if self._closed:
            raise RuntimeError("dataset writer is closed")
        self._raise_if_failed()
        item = (
            row,
            {
                key: np.ascontiguousarray(value, dtype=np.complex64).reshape(
                    -1, order="C"
                )
                for key, value in (binaries or {}).items()
            },
        )
        self._put(item)
        self._raise_if_failed()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._put(self._STOP)
        self._thread.join()
        self._raise_if_failed()

    def __enter__(self) -> "AsyncDatasetWriter":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            raise RuntimeError("asynchronous dataset writer failed") from self._error

    def _put(self, item: object) -> None:
        while True:
            self._raise_if_failed()
            try:
                self._queue.put(item, timeout=0.1)
                return
            except queue.Full:
                if not self._thread.is_alive():
                    self._raise_if_failed()
                    raise RuntimeError("asynchronous dataset writer stopped")

    def _flush(
        self,
        jsonl,
        binaries: dict[str, BinaryIO],
        *,
        durable: bool,
    ) -> None:
        jsonl.flush()
        for target in binaries.values():
            target.flush()
        if durable:
            os.fsync(jsonl.fileno())
            for target in binaries.values():
                os.fsync(target.fileno())

    def _run(self) -> None:
        try:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            for path in self._binary_paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            text_mode = "w" if self._truncate else "a"
            binary_mode = "wb" if self._truncate else "ab"
            with self._jsonl_path.open(text_mode, encoding="utf-8") as jsonl:
                targets: dict[str, BinaryIO] = {
                    key: path.open(binary_mode)
                    for key, path in self._binary_paths.items()
                }
                try:
                    written = 0
                    while True:
                        item = self._queue.get()
                        if item is self._STOP:
                            break
                        row, arrays = item
                        for key, values in arrays.items():
                            target = targets[key]
                            row[key]["byte_offset"] = target.tell()
                            values.tofile(target)
                        jsonl.write(
                            json.dumps(
                                row, separators=(",", ":"), allow_nan=False
                            )
                            + "\n"
                        )
                        written += 1
                        if written % self._flush_every == 0:
                            self._flush(jsonl, targets, durable=False)
                    self._flush(jsonl, targets, durable=True)
                finally:
                    for target in targets.values():
                        target.close()
        except BaseException as error:
            self._error = error
