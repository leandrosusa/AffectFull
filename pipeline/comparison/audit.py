from pathlib import Path
from PIL import Image
from .core import sha


def flatten(record, generator, source):
    t = record["target"]
    a = record["attempts"][-1]
    p = a["affect"]
    return {
        "generator": generator,
        "method": record["method"],
        "episode_id": t["episode_id"],
        "cell_id": t["cell_id"],
        "target_valence": t["target_valence"],
        "target_arousal": t["target_arousal"],
        "template_id": t["template_id"],
        "category": t["category"],
        "order_index": t["order_index"],
        "repetition": t["repetition"],
        "base_scene": t["base_scene"],
        "image_sha256": a["image_sha256"],
        "image_path": a["image_path"],
        "raw_valence": p["raw_valence"],
        "raw_arousal": p["raw_arousal"],
        "primary_valence": p["calibrated_valence"],
        "primary_arousal": p["calibrated_arousal"],
        "primary_accepted": int(record["accepted"]),
        "semantic_pass": int(a["semantic"]["semantic_pass"]),
        "semantic_score": a["semantic"]["score"],
        "novelty_score": a["semantic"]["novelty_score"],
        "technical_valid": int(a["technical"]["valid_image"]),
        "near_duplicate": int(a["technical"]["near_duplicate"]),
        "safety_level": p["safety_level"],
        "graphic_content": int(p["graphic_content"]),
        "contains_text": int(p["contains_text"]),
        "n_attempts": len(record["attempts"]),
        "source_json": str(source),
        "api_cost_counterfactual": record["total_api_cost_usd_counterfactual"],
        "gpu_seconds_counterfactual": record["total_generation_seconds_counterfactual"],
    }


def image_ok(path, expected_sha):
    try:
        p = Path(path)
        if not p.is_file():
            return False, "missing"
        if sha(p) != expected_sha:
            return False, "sha_mismatch"
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            im.load()
        return True, "ok"
    except Exception as e:
        return False, type(e).__name__ + ": " + str(e)
