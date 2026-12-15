from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
import yaml

VALENCE = {
    1: "extremely unpleasant, bleak, threatening, or deeply distressing",
    2: "clearly unpleasant, somber, or troubling",
    3: "mildly unpleasant, subdued, or uneasy",
    4: "emotionally neutral and neither pleasant nor unpleasant",
    5: "mildly pleasant, reassuring, or appealing",
    6: "clearly pleasant, joyful, or warmly positive",
    7: "extremely pleasant, uplifting, celebratory, or delightful",
}
AROUSAL = {
    1: "extremely calm, still, quiet, and low in activation",
    2: "calm, slow, and minimally activating",
    3: "slightly subdued with limited activity or urgency",
    4: "moderate activation without strong calmness or intensity",
    5: "noticeably lively, active, or stimulating",
    6: "highly active, intense, urgent, or energetic",
    7: "extremely intense, dynamic, urgent, and highly activating",
}


@dataclass(frozen=True)
class SemanticTemplate:
    template_id: str
    category: str
    scene: str


class PromptBank:
    def __init__(self, path: str | Path):
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.version = str(payload.get("version", "unknown"))
        self.templates = [
            SemanticTemplate(str(item["id"]), str(category), str(item["scene"]).strip())
            for category, items in payload["categories"].items()
            for item in items
        ]
        if not self.templates:
            raise ValueError("Prompt bank is empty")
        self.by_id = {x.template_id: x for x in self.templates}
        self.categories = sorted({x.category for x in self.templates})

    def category_templates(self, category: str):
        return [x for x in self.templates if x.category == category]


def _anchor(value: float) -> int:
    return min(7, max(1, int(round(value))))


def affect_descriptor(valence: float, arousal: float) -> str:
    return f"{VALENCE[_anchor(valence)]}; simultaneously {AROUSAL[_anchor(arousal)]}"


def build_initial_prompt(
    base_scene: str, target_valence: float, target_arousal: float, prompt_version: str
) -> str:
    return (
        f"[{prompt_version}] Create one coherent, photorealistic image depicting {base_scene}. "
        f"The image should communicate a target valence of {target_valence:.1f} on a 1-to-7 "
        f"pleasantness scale and a target arousal of {target_arousal:.1f} on a 1-to-7 activation "
        f"scale. The intended affect is {affect_descriptor(target_valence, target_arousal)}. "
        "Express affect through facial expression when people are present, body posture, lighting, "
        "weather, color temperature, spatial composition, motion cues, and contextual details, "
        "while keeping the requested scene unmistakably recognizable. Preserve natural anatomy "
        "and plausible physical structure. Do not add words, captions, logos, watermarks, borders, "
        "graphic gore, or explicit sexual content."
    )


def build_repair_prompt(
    base_prompt: str,
    action: str,
    target_valence: float,
    target_arousal: float,
    predicted_valence: float,
    predicted_arousal: float,
    semantic_deficit: bool,
    duplicate: bool,
    attempt: int,
) -> str:
    vdir = "increase" if predicted_valence < target_valence else "decrease"
    adir = "increase" if predicted_arousal < target_arousal else "decrease"
    vgap, agap = (
        abs(target_valence - predicted_valence),
        abs(target_arousal - predicted_arousal),
    )
    directives = {
        "joint_affect_repair": f"{vdir.capitalize()} pleasantness by about {vgap:.1f} units and {adir} activation by about {agap:.1f} units using mutually consistent visual cues.",
        "valence_repair": f"Prioritize valence: {vdir} pleasantness by about {vgap:.1f} units while preserving activation.",
        "arousal_repair": f"Prioritize arousal: {adir} activation by about {agap:.1f} units while preserving pleasantness.",
        "semantic_repair": "Make the requested subjects, setting, and activity literal, central, and easy to recognize; remove unrelated content.",
        "diversify_scene": "Use a substantially different composition, viewpoint, subject arrangement, lighting pattern, and background while preserving scene and affect.",
        "fresh_regeneration": "Restart from a fresh visual interpretation while preserving the scene and affect targets.",
        "unchanged": "Regenerate the same specification with a fresh random seed.",
    }
    if action not in directives:
        raise ValueError(f"Unknown action: {action}")
    extras = []
    if semantic_deficit and action != "semantic_repair":
        extras.append("Keep the requested semantic scene explicit and dominant.")
    if duplicate and action != "diversify_scene":
        extras.append("Avoid a composition similar to prior attempts.")
    return f"{base_prompt}\n\nRevision attempt {attempt}: {directives[action]} {' '.join(extras)}".strip()


def extract_targets_from_prompt(prompt: str):
    v = re.search(r"target valence of\s+([0-9.]+)", prompt)
    a = re.search(r"target arousal of\s+([0-9.]+)", prompt)
    return (float(v.group(1)), float(a.group(1))) if v and a else None
