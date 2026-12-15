from __future__ import annotations
import time
from pathlib import Path
from filelock import FileLock


class SharedRateLimiter:
    """Cross-process pacing for Quest job arrays sharing one API project."""

    def __init__(
        self, state_path: str | Path, requests_per_minute: float, timeout: float
    ):
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(self.state_path) + ".lock", timeout=timeout)
        self.interval = 60.0 / max(requests_per_minute, 0.1)

    def wait(self) -> None:
        with self.lock:
            now = time.time()
            previous = 0.0
            if self.state_path.exists():
                try:
                    previous = float(self.state_path.read_text().strip())
                except ValueError:
                    previous = 0.0
            delay = self.interval - (now - previous)
            if delay > 0:
                time.sleep(delay)
            self.state_path.write_text(str(time.time()), encoding="utf-8")
