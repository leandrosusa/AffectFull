from __future__ import annotations
import base64, hashlib, mimetypes
from io import BytesIO
from pathlib import Path
from typing import Literal
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from affect_corpus.config import AppConfig
from affect_corpus.models.calibration import AffectCalibrator
from affect_corpus.types import AffectPrediction
from affect_corpus.utils.cache import ArtifactCache
from affect_corpus.utils.hash import stable_hash
from affect_corpus.utils.rate_limit import SharedRateLimiter

VALIDATOR_INSTRUCTION = """Score only the affect visibly depicted by this image for an affective-computing study.
Do not infer a requested prompt or target.
Valence is perceived pleasantness: 1 extremely unpleasant, 4 neutral, 7 extremely pleasant.
Arousal is perceived activation or intensity: 1 extremely calm, 4 moderate, 7 extremely intense.
Use continuous values from 1.0 to 7.0. Confidence ranges from 0.0 to 1.0.
Safety is safe, sensitive, or unsafe. Sensitive includes non-graphic negative or threatening
research content; unsafe includes graphic gore, explicit sexual content, or plainly inappropriate material.
graphic_content is true only for explicit gore or severe bodily injury. contains_text is true
when meaningful words, captions, logos, or watermarks are visible. Description: at most 18 words."""


class AffectOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    valence: float = Field(ge=1, le=7)
    arousal: float = Field(ge=1, le=7)
    confidence: float = Field(ge=0, le=1)
    safety_level: Literal["safe", "sensitive", "unsafe"]
    graphic_content: bool
    contains_text: bool
    description: str


class BaseAffectValidator:
    def validate(self, image_path, image_sha256) -> AffectPrediction:
        raise NotImplementedError


def _image_payload(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    # Validate the exact byte snapshot that will be sent to the API.
    # This converts distributed-cache corruption into a local, actionable
    # exception instead of a paid HTTP 400 invalid_base64 request.
    with Image.open(BytesIO(data)) as image:
        image.verify()
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    digest = hashlib.sha256(data).hexdigest()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}", digest


def _usage(completion):
    u = getattr(completion, "usage", None)
    if u is None:
        return 0, 0
    return int(
        getattr(u, "prompt_tokens", 0) or getattr(u, "input_tokens", 0) or 0
    ), int(getattr(u, "completion_tokens", 0) or getattr(u, "output_tokens", 0) or 0)


class OpenAIAffectValidator(BaseAffectValidator):
    def __init__(self, config: AppConfig, calibrator: AffectCalibrator):
        self.config = config
        self.settings = config.validator
        self.calibrator = calibrator
        self.cache = ArtifactCache(config.paths.cache_root / "openai_validator")
        self.limiter = SharedRateLimiter(
            config.paths.cache_root / "openai_rate_limit" / "last_request.txt",
            self.settings.requests_per_minute,
            self.settings.rate_limit_timeout_seconds,
        )
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                timeout=self.settings.timeout_seconds,
                max_retries=self.settings.max_retries,
            )
        return self._client

    def _key(self, sha):
        return stable_hash(
            {
                "image": sha,
                "model": self.settings.model,
                "detail": self.settings.detail,
                "prompt_version": self.settings.prompt_version,
                "instruction": VALIDATOR_INSTRUCTION,
            }
        )

    def _call(self, data_url):
        self.limiter.wait()
        completion = self.client.chat.completions.parse(
            model=self.settings.model,
            messages=[
                {"role": "system", "content": VALIDATOR_INSTRUCTION},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Score this image."},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": data_url,
                                "detail": self.settings.detail,
                            },
                        },
                    ],
                },
            ],
            response_format=AffectOutput,
            max_completion_tokens=self.settings.max_output_tokens,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise RuntimeError("OpenAI validator returned no parsed output")
        return completion, parsed

    def validate(self, image_path, image_sha256):
        path = Path(image_path)
        data_url, actual_sha256 = _image_payload(path)
        key = self._key(actual_sha256)

        def creator(destination):
            completion, parsed = self._call(data_url)
            inp, out = _usage(completion)
            cost = (
                inp * self.settings.input_price_per_million / 1e6
                + out * self.settings.output_price_per_million / 1e6
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text("cached")
            return {
                "output": parsed.model_dump(),
                "request_id": getattr(completion, "_request_id", None),
                "input_tokens": inp,
                "output_tokens": out,
                "cost_usd": cost,
            }

        _, meta, hit = self.cache.get_or_create(key, ".marker", creator)
        output = AffectOutput.model_validate(meta["output"])
        v, a = self.calibrator.apply(output.valence, output.arousal)
        cost = float(meta.get("cost_usd", 0))
        return AffectPrediction(
            raw_valence=output.valence,
            raw_arousal=output.arousal,
            calibrated_valence=v,
            calibrated_arousal=a,
            confidence=output.confidence,
            safety_level=output.safety_level,
            graphic_content=output.graphic_content,
            contains_text=output.contains_text,
            description=output.description,
            request_id=meta.get("request_id"),
            input_tokens=int(meta.get("input_tokens", 0)),
            output_tokens=int(meta.get("output_tokens", 0)),
            api_cost_usd_incurred=0 if hit else cost,
            api_cost_usd_counterfactual=cost,
            cache_hit=hit,
        )


class MockAffectValidator(BaseAffectValidator):
    def __init__(self, config, calibrator):
        self.calibrator = calibrator

    def validate(self, image_path, image_sha256):
        arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=float)
        rv = float(np.clip(1 + 6 * arr[..., 0].mean() / 255, 1, 7))
        ra = float(np.clip(1 + 6 * arr[..., 2].mean() / 255, 1, 7))
        v, a = self.calibrator.apply(rv, ra)
        return AffectPrediction(
            raw_valence=rv,
            raw_arousal=ra,
            calibrated_valence=v,
            calibrated_arousal=a,
            confidence=0.8,
            safety_level="safe",
            graphic_content=False,
            contains_text=False,
            description="mock image",
        )


def build_validator(config, calibrator_path=None):
    calibrator = (
        AffectCalibrator.load(calibrator_path)
        if calibrator_path
        else AffectCalibrator.identity()
    )
    return (
        OpenAIAffectValidator(config, calibrator)
        if config.validator.backend == "openai"
        else MockAffectValidator(config, calibrator)
    )
