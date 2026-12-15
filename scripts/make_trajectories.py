#!/usr/bin/env python3
"""Reproduce the supplemental trajectory figure with optional local display crops.

Run python scripts/make_trajectories.py from the project root. The PDF uses
embedded fonts and full-resolution, lossless RGB crops. Optional PNG previews
require pypdfium2. Import the display crops with scripts/import_crops.py first.
"""

import argparse
import csv
import hashlib
from pathlib import Path

from PIL import Image
import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
NAME = "qualitative_trajectories"
GENERATORS = {"zimage_replication": "Z-Image", "sdxl": "SDXL"}
METHODS = {"unchanged_retry": "Unchanged retry", "optimized_bandit": "Selected LinUCB"}
ACTIONS = {
    "initial": "Initial",
    "unchanged": "Unchanged",
    "fresh_regeneration": "Regenerate",
    "arousal_repair": "Arousal repair",
    "semantic_repair": "Semantic repair",
}


def load_rows(name):
    with (ROOT / "data" / "tables" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def trajectories():
    endpoints = load_rows("qualitative_endpoint_metadata")
    attempts = load_rows("qualitative_attempt_metadata")
    rated = {r["image_sha256"] for r in load_rows("image_consensus")}
    cases = []
    for generator in GENERATORS:
        first_hash = None
        for method in METHODS:
            matches = [
                r
                for r in endpoints
                if r["generator"] == generator
                and r["method"] == method
                and r["primary_accepted"] == "False"
            ]
            if len(matches) != 1:
                raise ValueError("Expected one rejected trajectory for each generator and policy")
            end = matches[0]
            if (float(end["target_valence"]), float(end["target_arousal"])) != (3, 1):
                raise ValueError("Unexpected target")
            if int(end["n_attempts"]) != 4 or end["image_sha256"] in rated:
                raise ValueError("Expected four attempts and no human ratings for the endpoint")
            rows = sorted(
                [
                    a
                    for a in attempts
                    if a["generator"] == generator
                    and a["method"] == method
                    and a["episode_id"] == end["episode_id"]
                ],
                key=lambda a: int(a["attempt"]),
            )
            if [r["attempt"] for r in rows] != ["1", "2", "3", "4"]:
                raise ValueError("Incomplete trajectory")
            if first_hash is None:
                first_hash = rows[0]["source_image_sha256"]
            if rows[0]["source_image_sha256"] != first_hash:
                raise ValueError("First candidate is not shared across policies")
            if rows[-1]["source_image_sha256"] != end["image_sha256"]:
                raise ValueError("Terminal image mismatch")
            for key in ("primary_valence", "primary_arousal"):
                if abs(float(rows[-1][key]) - float(end[key])) > 1e-12:
                    raise ValueError("Terminal estimate mismatch")
            for row in rows:
                if row["candidate_accepted"] != "False" or row["episode_accepted"] != "False":
                    raise ValueError("Expected rejected candidates")
                path = (ROOT / row["crop_file"]).resolve()
                if path.parent != ROOT / "data" / "qualitative":
                    raise ValueError("Unexpected location for a crop")
                if path.stem != "crop_" + row["source_image_sha256"]:
                    raise ValueError("Source identifier does not match crop")
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["crop_file_sha256"]:
                    raise ValueError(f"Crop checksum mismatch for {path.name}")
                with Image.open(path) as im:
                    if im.size != (310, 310):
                        raise ValueError("Unexpected crop dimensions")
                    row["pixels"] = im.convert("RGB")
            cases.append((end, rows))
    return cases


def make_trajectories(preview=None):
    cases = trajectories()
    fonts = Path(reportlab.__file__).resolve().parent / "fonts"
    for name, file in (("Vera", "Vera.ttf"), ("VeraBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    output = ROOT / "outputs" / "figures" / (NAME + ".pdf")
    output.parent.mkdir(exist_ok=True)
    width, header, row_height = 468, 17, 87
    height = header + 4 * row_height + 1
    page = Canvas(str(output), pagesize=(width, height), invariant=1, pageCompression=1)
    page.setTitle("AffectFull – Four-attempt trajectories for target (3, 1)")
    page.setAuthor("Leandros Stefanopoulos and Aggelos K. Katsaggelos")
    ink, muted = "#172F3A", "#39515A"
    centers = [119 + i * 75 for i in range(4)]
    side = 62

    def label(x, top, value, size, max_width, bold=False, centered=False, color=ink):
        face = "VeraBold" if bold else "Vera"
        length = pdfmetrics.stringWidth(value, face, size)
        left = x - length / 2 if centered else x
        if length > max_width or left < 0 or left + length > width or not size < top < height - 1:
            raise ValueError(f"Label exceeds available space: {value}")
        page.setFont(face, size)
        page.setFillColor(HexColor(color))
        page.drawString(left, height - top, value)

    def rule(y, thick=False):
        page.setLineWidth(0.65 if thick else 0.35)
        page.setStrokeColor(HexColor(ink if thick else "#94A6AB"))
        page.line(1, height - y, width - 1, height - y)

    rule(0.6, True)
    label(3, 11.6, "Generator / policy", 7.6, 79, True)
    for j, x in enumerate(centers):
        label(x, 11.6, f"Attempt {j + 1}", 8, 70, True, True)
    label(387, 11.6, "Endpoint", 8, 78, True)
    rule(header)
    for i, (end, rows) in enumerate(cases):
        top = header + i * row_height
        gen, policy = GENERATORS[end["generator"]], METHODS[end["method"]]
        label(3, top + 31, f"({chr(97 + i)}) {gen}", 8.6, 79, True)
        label(3, top + 43, policy, 8, 79)
        label(3, top + 57, "Target (3, 1)", 7.6, 79, color=muted)
        for x, row in zip(centers, rows):
            page.drawImage(
                ImageReader(row["pixels"]),
                x - side / 2,
                height - top - side - 3,
                width=side,
                height=side,
            )
            label(x, top + 73, ACTIONS[row["action"]], 7.25, 72, True, True)
            pv, pa = float(row["primary_valence"]), float(row["primary_arousal"])
            label(x, top + 82, f"P = ({pv:.2f}, {pa:.2f})", 7.3, 72, centered=True)
        dv, da = float(end["secondary_valence"]), float(end["secondary_arousal"])
        label(387, top + 31, "Rejected", 8.2, 79, True)
        label(387, top + 43, f"D = ({dv:.2f}, {da:.2f})", 7.7, 79)
        label(387, top + 57, "No human ratings", 7.4, 79, color=muted)
        rule(top + row_height, i == 3)
    page.showPage()
    page.save()
    if preview is not None:
        import pypdfium2 as pdfium

        preview = Path(preview)
        preview.mkdir(parents=True, exist_ok=True)
        pdf = pdfium.PdfDocument(str(output))
        pdf[0].render(scale=200 / 72).to_pil().save(preview / (NAME + ".png"))
        pdf.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path)
    make_trajectories(parser.parse_args().preview_dir)
