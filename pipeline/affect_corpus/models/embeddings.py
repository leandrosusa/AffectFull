from __future__ import annotations
import math
from dataclasses import dataclass, field
from pathlib import Path
import imagehash, numpy as np
from PIL import Image, ImageStat
from affect_corpus.config import AppConfig
from affect_corpus.data.prompts import PromptBank
from affect_corpus.types import SemanticAssessment, TechnicalAssessment
from affect_corpus.utils.cache import ArtifactCache
from affect_corpus.utils.hash import stable_hash


def _dtype(name):
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def normalize(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = np.linalg.norm(v)
    return v if n == 0 else v / n


def cosine(a, b):
    return float(np.dot(normalize(a), normalize(b)))


@dataclass
class CorpusMemory:
    target_quota_per_cell: int
    embeddings_by_cell: dict[str, list[np.ndarray]] = field(default_factory=dict)
    phashes_by_cell: dict[str, list[str]] = field(default_factory=dict)
    accepted_count_by_cell: dict[str, int] = field(default_factory=dict)

    def add(self, cell, embedding, phash):
        self.embeddings_by_cell.setdefault(cell, []).append(normalize(embedding))
        self.phashes_by_cell.setdefault(cell, []).append(phash)
        self.accepted_count_by_cell[cell] = self.accepted_count_by_cell.get(cell, 0) + 1

    def fill_deficit(self, cell):
        return float(
            np.clip(
                1
                - self.accepted_count_by_cell.get(cell, 0)
                / max(1, self.target_quota_per_cell),
                0,
                1,
            )
        )

    def all_embeddings(self):
        return [x for values in self.embeddings_by_cell.values() for x in values]

    def all_phashes(self):
        return [x for values in self.phashes_by_cell.values() for x in values]


class BaseSemanticEvaluator:
    resolved_revision: str | None = None

    def assess(self, *args, **kwargs):
        raise NotImplementedError


class SigLIP2Evaluator(BaseSemanticEvaluator):
    def __init__(self, config: AppConfig):
        self.config = config
        self.settings = config.semantic
        self.bank = PromptBank(config.experiment.prompt_bank)
        self.cache = ArtifactCache(config.paths.cache_root / "siglip2_embeddings")
        self.model = None
        self.processor = None
        self.template_embeddings = None
        self.category_embeddings = {}
        self.template_index = {
            x.template_id: i for i, x in enumerate(self.bank.templates)
        }
        self.resolved_revision = self.settings.revision

    def _features(self, kind, inputs):
        import torch

        with torch.inference_mode():
            method = getattr(self.model, f"get_{kind}_features", None)
            if method is not None:
                out = method(**inputs)
            else:
                output = self.model(**inputs)
                out = getattr(output, f"{kind}_embeds", None)
                if out is None:
                    out = getattr(output, "pooler_output", None)
                if out is None:
                    raise RuntimeError(f"Cannot extract {kind} features")
        if hasattr(out, "pooler_output"):
            out = out.pooler_output
        return out.float().cpu().numpy()

    def _load(self):
        if self.model is not None:
            return
        from transformers import AutoModel, AutoProcessor

        kwargs = {"torch_dtype": _dtype(self.settings.dtype)}
        if self.settings.revision:
            kwargs["revision"] = self.settings.revision
        self.processor = AutoProcessor.from_pretrained(
            self.settings.model_id, revision=self.settings.revision
        )
        self.model = (
            AutoModel.from_pretrained(self.settings.model_id, **kwargs)
            .eval()
            .to(self.settings.device)
        )
        texts = [f"This is a photograph of {x.scene}." for x in self.bank.templates]
        chunks = []
        for start in range(0, len(texts), 32):
            inputs = self.processor(
                text=texts[start : start + 32],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt",
            ).to(self.settings.device)
            arr = self._features("text", inputs)
            arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            chunks.append(arr)
        self.template_embeddings = np.vstack(chunks)
        for category in self.bank.categories:
            idx = [
                i for i, x in enumerate(self.bank.templates) if x.category == category
            ]
            self.category_embeddings[category] = normalize(
                self.template_embeddings[idx].mean(axis=0)
            )

    def _embedding(self, path, sha):
        self._load()
        key = stable_hash([sha, self.settings.model_id, self.settings.revision])

        def creator(destination):
            image = Image.open(path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(
                self.settings.device
            )
            vec = normalize(self._features("image", inputs)[0])
            destination.parent.mkdir(parents=True, exist_ok=True)
            np.save(destination, vec)
            return {"dimension": len(vec)}

        def validator(path: Path, metadata: dict) -> bool:
            try:
                value = np.load(path, allow_pickle=False)
                return (
                    value.ndim == 1
                    and len(value) == int(metadata.get("dimension", -1))
                    and np.isfinite(value).all()
                )
            except (OSError, ValueError, EOFError):
                return False

        p, _, hit = self.cache.get_or_create(key, ".npy", creator, validator=validator)
        return np.load(p, allow_pickle=False), p, hit

    def assess(self, image_path, image_sha256, template_id, category, cell_id, memory):
        self._load()
        path = Path(image_path)
        vec, emb_path, _ = self._embedding(path, image_sha256)
        sims = self.template_embeddings @ normalize(vec)
        own = float(sims[self.template_index[template_id]])
        z = float((own - sims.mean()) / (sims.std() + 1e-8))
        cat = {
            name: cosine(vec, proto) for name, proto in self.category_embeddings.items()
        }
        rank = sorted(cat, key=cat.get, reverse=True).index(category) + 1
        category_pass = rank <= self.settings.category_top_k
        semantic_pass = category_pass and z >= self.settings.min_template_z
        score = float(1 / (1 + math.exp(-z)))
        same = memory.embeddings_by_cell.get(cell_id, [])
        allv = memory.all_embeddings()
        max_same = max((cosine(vec, x) for x in same), default=None)
        max_global = max((cosine(vec, x) for x in allv), default=None)
        ref = max_same if max_same is not None else max_global
        if ref is None:
            novelty = 1.0
        else:
            denom = max(
                1e-8,
                self.settings.duplicate_cosine_threshold
                - self.settings.novelty_floor_cosine,
            )
            novelty = float(
                np.clip((self.settings.duplicate_cosine_threshold - ref) / denom, 0, 1)
            )
        image = Image.open(path).convert("RGB")
        pixel_std = float(np.mean(ImageStat.Stat(image).stddev))
        phash = str(imagehash.phash(image))
        ph_dup = any(
            imagehash.hex_to_hash(phash) - imagehash.hex_to_hash(x)
            <= self.settings.duplicate_phash_hamming
            for x in memory.all_phashes()
        )
        emb_dup = (
            max_global is not None
            and max_global >= self.settings.duplicate_cosine_threshold
        )
        reasons = []
        if pixel_std < self.settings.technical_min_std:
            reasons.append("low_pixel_variation")
        if ph_dup:
            reasons.append("perceptual_hash_duplicate")
        if emb_dup:
            reasons.append("embedding_near_duplicate")
        return (
            SemanticAssessment(
                score=score,
                intended_similarity=own,
                template_z=z,
                intended_category_rank=rank,
                category_top_k_pass=category_pass,
                semantic_pass=semantic_pass,
                novelty_score=novelty,
                max_similarity_same_cell=max_same,
                max_similarity_global=max_global,
                embedding_path=str(emb_path),
            ),
            TechnicalAssessment(
                valid_image=pixel_std >= self.settings.technical_min_std,
                pixel_std=pixel_std,
                perceptual_hash=phash,
                near_duplicate=ph_dup or emb_dup,
                reasons=reasons,
            ),
            vec,
        )


class MockSemanticEvaluator(BaseSemanticEvaluator):
    resolved_revision = "mock"

    def __init__(self, config):
        self.settings = config.semantic

    def assess(self, image_path, image_sha256, template_id, category, cell_id, memory):
        arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32)
        vec = normalize(
            [arr[..., 0].mean(), arr[..., 1].mean(), arr[..., 2].mean(), arr.std()]
        )
        maxg = max((cosine(vec, x) for x in memory.all_embeddings()), default=None)
        novelty = 1 if maxg is None else float(np.clip(1 - maxg, 0, 1))
        image = Image.open(image_path).convert("RGB")
        ph = str(imagehash.phash(image))
        return (
            SemanticAssessment(
                score=0.8,
                intended_similarity=0.8,
                template_z=1,
                intended_category_rank=1,
                category_top_k_pass=True,
                semantic_pass=True,
                novelty_score=max(0.2, novelty),
                max_similarity_global=maxg,
            ),
            TechnicalAssessment(
                valid_image=True,
                pixel_std=float(arr.std()),
                perceptual_hash=ph,
                near_duplicate=False,
                reasons=[],
            ),
            vec,
        )


def build_semantic_evaluator(config):
    return (
        SigLIP2Evaluator(config)
        if config.semantic.backend == "siglip2"
        else MockSemanticEvaluator(config)
    )
