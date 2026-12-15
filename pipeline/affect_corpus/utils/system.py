from __future__ import annotations
import importlib.metadata, os, platform, shutil, socket, subprocess
from datetime import datetime, timezone
from pathlib import Path
from affect_corpus.config import AppConfig
from affect_corpus.utils.io import atomic_write_json

PACKAGES = [
    "affect-fullspace",
    "torch",
    "torchvision",
    "diffusers",
    "transformers",
    "accelerate",
    "openai",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "pillow",
]


def package_versions() -> dict[str, str]:
    result = {}
    for package in PACKAGES:
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = "not-installed"
    return result


def git_commit(code_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(code_root), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unavailable"


def system_metadata(config: AppConfig) -> dict[str, str]:
    result = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "slurm_job_id": os.getenv("SLURM_JOB_ID", "not-slurm"),
        "slurm_array_task_id": os.getenv("SLURM_ARRAY_TASK_ID", "not-array"),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES", "unset"),
        "git_commit": git_commit(config.paths.code_root),
    }
    try:
        import torch

        result["torch_cuda_available"] = str(torch.cuda.is_available())
        result["torch_cuda_version"] = str(torch.version.cuda)
        if torch.cuda.is_available():
            result["gpu_name"] = torch.cuda.get_device_name(0)
            result["gpu_capability"] = str(torch.cuda.get_device_capability(0))
    except ImportError:
        result["torch_cuda_available"] = "torch-not-installed"
    for name, path in [
        ("project_free_gb", config.paths.project_root),
        ("scratch_free_gb", config.paths.scratch_root),
    ]:
        try:
            result[name] = f"{shutil.disk_usage(path).free / 1024**3:.2f}"
        except OSError:
            result[name] = "unavailable"
    return result


def write_runtime_manifest(
    config: AppConfig,
    destination: str | Path,
    generator_revision: str | None = None,
    semantic_revision: str | None = None,
    secondary_revision: str | None = None,
) -> None:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_fingerprint": config.fingerprint(),
        "generator": {
            "model_id": config.generator.model_id,
            "requested_revision": config.generator.revision,
            "resolved_revision": generator_revision,
        },
        "semantic": {
            "model_id": config.semantic.model_id,
            "requested_revision": config.semantic.revision,
            "resolved_revision": semantic_revision,
        },
        "secondary": {
            "model_id": config.secondary.model_id,
            "requested_revision": config.secondary.revision,
            "resolved_revision": secondary_revision,
        },
        "validator_model": config.validator.model,
        "packages": package_versions(),
        "system": system_metadata(config),
    }
    atomic_write_json(destination, payload)
