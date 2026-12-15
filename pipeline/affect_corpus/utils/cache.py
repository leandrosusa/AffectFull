from __future__ import annotations

import json
import os
import random
import shutil
import socket
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from affect_corpus.utils.io import atomic_write_json, read_json, sharded_path

ArtifactValidator = Callable[[Path, dict[str, Any]], bool]


class DirectoryLock:
    """Cross-node lock based on atomic directory creation.

    Quest scratch/project storage is shared across compute nodes. Atomic
    ``mkdir`` is more dependable for this use case than advisory file locks
    when many Slurm array elements try to create the same cache object.
    """

    def __init__(
        self,
        path: str | Path,
        timeout: float = 7200.0,
        stale_after: float = 14400.0,
        poll_seconds: float = 0.25,
    ) -> None:
        self.path = Path(path)
        self.timeout = float(timeout)
        self.stale_after = float(stale_after)
        self.poll_seconds = float(poll_seconds)
        self.acquired = False

    def _remove_stale_lock(self) -> bool:
        try:
            age = time.time() - self.path.stat().st_mtime
        except FileNotFoundError:
            return False
        if age <= self.stale_after:
            return False

        quarantine = self.path.with_name(
            f"{self.path.name}.stale.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex}"
        )
        try:
            os.replace(self.path, quarantine)
        except (FileNotFoundError, OSError):
            return False
        shutil.rmtree(quarantine, ignore_errors=True)
        return True

    def __enter__(self) -> "DirectoryLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.path.mkdir()
                owner = {
                    "hostname": socket.gethostname(),
                    "pid": os.getpid(),
                    "created_unix": time.time(),
                }
                (self.path / "owner.json").write_text(
                    json.dumps(owner), encoding="utf-8"
                )
                self.acquired = True
                return self
            except FileExistsError:
                if self._remove_stale_lock():
                    continue
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for cache lock {self.path}")
                time.sleep(self.poll_seconds + random.random() * self.poll_seconds)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.acquired:
            shutil.rmtree(self.path, ignore_errors=True)
            self.acquired = False


class ArtifactCache:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def paths(self, key: str, suffix: str):
        artifact = sharded_path(self.root, key, suffix)
        metadata = artifact.with_suffix(artifact.suffix + ".json")
        lock_directory = artifact.with_suffix(artifact.suffix + ".lockdir")
        return artifact, metadata, lock_directory

    @staticmethod
    def _purge(artifact: Path, metadata: Path) -> None:
        artifact.unlink(missing_ok=True)
        metadata.unlink(missing_ok=True)

    @staticmethod
    def _fsync(path: Path) -> None:
        with path.open("rb") as handle:
            os.fsync(handle.fileno())

    def get_or_create(
        self,
        key: str,
        suffix: str,
        creator: Callable[[Path], dict[str, Any]],
        validator: ArtifactValidator | None = None,
    ):
        artifact, metadata, lock_directory = self.paths(key, suffix)
        artifact.parent.mkdir(parents=True, exist_ok=True)

        with DirectoryLock(lock_directory, timeout=7200.0, stale_after=14400.0):
            if artifact.exists() and metadata.exists():
                try:
                    cached_metadata = read_json(metadata)
                    if validator is None or validator(artifact, cached_metadata):
                        return artifact, cached_metadata, True
                except Exception:
                    pass
                self._purge(artifact, metadata)

            # Create on the same filesystem and atomically replace the final
            # artifact only after the creator and validator complete.
            temporary = artifact.parent / (
                f".{artifact.stem}.{socket.gethostname()}.{os.getpid()}."
                f"{uuid.uuid4().hex}{artifact.suffix}"
            )
            try:
                result = creator(temporary)
                if not temporary.exists():
                    raise RuntimeError(f"Cache creator did not produce {temporary}")
                self._fsync(temporary)
                if validator is not None and not validator(temporary, result):
                    raise RuntimeError(
                        f"Cache creator produced an invalid artifact: {temporary}"
                    )
                os.replace(temporary, artifact)
                atomic_write_json(metadata, result)
                return artifact, result, False
            finally:
                temporary.unlink(missing_ok=True)
