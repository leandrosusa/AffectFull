from __future__ import annotations
import inspect, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError
from affect_corpus.config import AppConfig
from affect_corpus.data.prompts import extract_targets_from_prompt
from affect_corpus.utils.cache import ArtifactCache
from affect_corpus.utils.hash import sha256_file, stable_hash


@dataclass
class ImageArtifact:
    path: Path
    sha256: str
    seconds_incurred: float
    seconds_counterfactual: float
    cache_hit: bool
    resolved_revision: str | None


class BaseGenerator:
    resolved_revision: str | None = None

    def generate(self, prompt: str, negative_prompt: str, seed: int) -> ImageArtifact:
        raise NotImplementedError


class ZImageGenerator(BaseGenerator):
    def __init__(self, config: AppConfig):
        self.config = config
        self.settings = config.generator
        self.cache = ArtifactCache(config.paths.cache_root / "generated_images")
        self.pipe = None
        self.resolved_revision = self.settings.revision

    def _load(self):
        if self.pipe is not None:
            return
        import torch

        try:
            from diffusers import ZImagePipeline as Pipeline
        except ImportError:
            from diffusers import DiffusionPipeline as Pipeline
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }[self.settings.dtype]
        kwargs = {
            "torch_dtype": dtype,
            "low_cpu_mem_usage": self.settings.low_cpu_mem_usage,
        }
        if self.settings.revision:
            kwargs["revision"] = self.settings.revision
        self.pipe = Pipeline.from_pretrained(self.settings.model_id, **kwargs)
        if self.settings.enable_model_cpu_offload:
            self.pipe.enable_model_cpu_offload()
        else:
            self.pipe.to(self.settings.device)

    def _key(self, prompt, negative_prompt, seed):
        return stable_hash(
            {
                "backend": "z_image",
                "model": self.settings.model_id,
                "revision": self.settings.revision,
                "dtype": self.settings.dtype,
                "height": self.settings.height,
                "width": self.settings.width,
                "steps": self.settings.num_inference_steps,
                "guidance": self.settings.guidance_scale,
                "cfg_normalization": self.settings.cfg_normalization,
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "seed": int(seed),
            }
        )

    def generate(self, prompt, negative_prompt, seed):
        self._load()
        import torch

        key = self._key(prompt, negative_prompt, seed)

        def creator(destination: Path):
            generator = torch.Generator(device=self.settings.device).manual_seed(
                int(seed)
            )
            candidate = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "height": self.settings.height,
                "width": self.settings.width,
                "num_inference_steps": self.settings.num_inference_steps,
                "guidance_scale": self.settings.guidance_scale,
                "cfg_normalization": self.settings.cfg_normalization,
                "generator": generator,
            }
            sig = inspect.signature(self.pipe.__call__)
            kwargs = {k: v for k, v in candidate.items() if k in sig.parameters}
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            image = self.pipe(**kwargs).images[0].convert("RGB")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination, format="PNG", optimize=False)
            return {
                "seconds": elapsed,
                "sha256": sha256_file(destination),
                "seed": int(seed),
                "model_id": self.settings.model_id,
                "revision": self.settings.revision,
            }

        def validator(path: Path, metadata: dict) -> bool:
            try:
                with Image.open(path) as cached:
                    cached.verify()
                with Image.open(path) as cached:
                    cached.load()
                    if cached.mode not in {"RGB", "RGBA"}:
                        return False
                    if cached.size != (self.settings.width, self.settings.height):
                        return False
                actual_sha = sha256_file(path)
                return actual_sha == str(metadata.get("sha256", ""))
            except (OSError, UnidentifiedImageError, ValueError):
                return False

        path, meta, hit = self.cache.get_or_create(
            key, ".png", creator, validator=validator
        )
        # Recompute after acquisition so downstream cache keys always describe
        # the exact bytes that will be scored.
        actual_sha = sha256_file(path)
        return ImageArtifact(
            path,
            actual_sha,
            0.0 if hit else float(meta["seconds"]),
            float(meta["seconds"]),
            hit,
            meta.get("revision"),
        )


class MockGenerator(BaseGenerator):
    def __init__(self, config):
        self.settings = config.generator
        self.cache = ArtifactCache(config.paths.cache_root / "mock_images")
        self.resolved_revision = "mock"

    def generate(self, prompt, negative_prompt, seed):
        key = stable_hash(
            ["mock", prompt, seed, self.settings.height, self.settings.width]
        )

        def creator(destination):
            rng = np.random.default_rng(seed)
            v, a = extract_targets_from_prompt(prompt) or (4.0, 4.0)
            # Noise makes the smoke test exercise retry logic.
            v_eff = float(np.clip(v + rng.normal(0, 0.75), 1, 7))
            a_eff = float(np.clip(a + rng.normal(0, 0.75), 1, 7))
            red = 35 + (v_eff - 1) / 6 * 200
            blue = 35 + (a_eff - 1) / 6 * 200
            arr = np.zeros(
                (self.settings.height, self.settings.width, 3), dtype=np.uint8
            )
            arr[..., 0] = np.clip(red + rng.normal(0, 24, arr.shape[:2]), 0, 255)
            arr[..., 1] = np.clip(90 + rng.normal(0, 20, arr.shape[:2]), 0, 255)
            arr[..., 2] = np.clip(blue + rng.normal(0, 24, arr.shape[:2]), 0, 255)
            image = Image.fromarray(arr, "RGB")
            draw = ImageDraw.Draw(image)
            draw.ellipse((70, 70, 180, 180), outline=(255, 255, 255), width=5)
            destination.parent.mkdir(parents=True, exist_ok=True)
            image.save(destination)
            return {
                "seconds": 0.01,
                "sha256": sha256_file(destination),
                "revision": "mock",
            }

        def validator(path: Path, metadata: dict) -> bool:
            try:
                with Image.open(path) as cached:
                    cached.verify()
                return sha256_file(path) == str(metadata.get("sha256", ""))
            except (OSError, UnidentifiedImageError, ValueError):
                return False

        path, meta, hit = self.cache.get_or_create(
            key, ".png", creator, validator=validator
        )
        return ImageArtifact(
            path,
            sha256_file(path),
            0 if hit else float(meta["seconds"]),
            float(meta["seconds"]),
            hit,
            "mock",
        )


def build_generator(config):
    return (
        ZImageGenerator(config)
        if config.generator.backend == "z_image"
        else MockGenerator(config)
    )
