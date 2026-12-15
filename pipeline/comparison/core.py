"""Filesystem transactions, revision configuration, and read-only legacy access."""

from __future__ import annotations
import csv, hashlib, json, os, socket, tempfile, time, uuid
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    "one_shot",
    "unchanged_retry",
    "rule_based",
    "equal_weight_bandit",
    "optimized_bandit",
]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, default=str, separators=(",", ":")).encode()
    ).hexdigest()


def stable_seed(*x):
    return int(digest(x)[:16], 16) % (2**31 - 1)


def atomic_bytes(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + p.name + ".", dir=p.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def dump(path, data):
    atomic_bytes(
        path, (json.dumps(data, indent=2, default=str, allow_nan=False) + "\n").encode()
    )


def load(path):
    return json.loads(Path(path).read_text())


def save_csv(path, rows):
    import pandas as pd

    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    atomic_bytes(path, frame.to_csv(index=False).encode())


@contextmanager
def directory_lock(path, timeout=3600):
    """Atomic mkdir lock; never steals a live or merely old lock."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    while True:
        try:
            p.mkdir()
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Lock {p}. Check owner.json before removing a stale lock."
                )
            time.sleep(0.5)
    token = uuid.uuid4().hex
    dump(
        p / "owner.json",
        {
            "token": token,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "slurm_job": os.getenv("SLURM_JOB_ID"),
            "created": time.time(),
        },
    )
    try:
        yield
    finally:
        if (p / "owner.json").exists() and load(p / "owner.json").get("token") == token:
            (p / "owner.json").unlink()
            p.rmdir()


def out(c, *parts):
    if parts and Path(parts[0]).parts[0] == "baseline":
        return ROOT.joinpath("frozen", *Path(parts[0]).parts[1:], *parts[1:])
    return Path(c["revision_root"]).joinpath(*parts)


def generators(c):
    return ["zimage_replication", "sdxl"]


def configure(workspace):
    c = load(ROOT / "configs/comparison.json")
    c["revision_root"] = str(Path(workspace).resolve() / "comparison")
    Path(c["revision_root"]).mkdir(parents=True, exist_ok=True)
    return c


def get_legacy(c):
    from affect_corpus.config import load_config

    os.environ.update(
        AFC_CODE_ROOT=str(ROOT),
        AFC_PROJECT_ROOT=c["revision_root"],
        AFC_SCRATCH_ROOT=str(out(c, "scratch")),
    )
    config = load_config(ROOT / "configs/study.yaml")
    config.validator.requests_per_minute = c["runtime"]["rate_limit_rpm"]
    config.paths.cache_root = out(c, "cache")
    return config


def schedule(c):
    import pandas as pd

    return (
        pd.read_csv(out(c, "baseline/final_test.csv"))
        .sort_values("order_index")
        .reset_index(drop=True)
    )


def is_locked(c):
    snapshot = {
        "sdxl_revision": c["second_generator"]["revision"],
        "config": c,
        "inputs": {
            f.relative_to(ROOT).as_posix(): sha(f)
            for folder in (
                "configs",
                "frozen",
                "prompts",
                "comparison",
                "affect_corpus",
            )
            for f in sorted((ROOT / folder).rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts
        },
    }
    path = out(c, "study_lock.json")
    with directory_lock(path.with_suffix(".lock")):
        if path.exists() and load(path) != snapshot:
            raise RuntimeError(
                "The pipeline or frozen inputs changed. Choose a new workspace."
            )
        if not path.exists():
            dump(path, snapshot)
    return snapshot


def pipeline_environment():
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for package in (
        "torch",
        "diffusers",
        "transformers",
        "openai",
        "scikit-learn",
        "numpy",
        "scipy",
        "pandas",
        "compel",
        "Pillow",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "absent"
    return versions
