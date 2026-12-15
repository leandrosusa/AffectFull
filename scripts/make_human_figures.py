#!/usr/bin/env python3
"""Rebuild the human alignment figure and, if present, the local image galleries.

Usage (from any directory):
    python scripts/make_human_figures.py
    python scripts/make_human_figures.py --preview-dir /path/to/inspection

Requires pandas, matplotlib, Pillow and reportlab. Previews also use pypdfium2.
Use scripts/import_crops.py to supply optional, checksum-verified 310x310
display crops for Figures 4 and 5. No participant-level ratings are used.
"""

from pathlib import Path
import argparse
import hashlib
import pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from make_trajectories import make_trajectories

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "outputs/figures"
NAMES = {"sdxl": "SDXL", "zimage_replication": "Z-Image"}
METHODS = {"unchanged_retry": "Unchanged retry", "optimized_bandit": "Dev-selected LinUCB"}
COLOURS = {"sdxl": "#17659f", "zimage_replication": "#b45323"}
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def as_bool(series):
    values = series.astype(str).str.strip().str.lower()
    if not values.isin(["true", "false", "1", "0"]).all():
        raise ValueError("Invalid Boolean flag in metadata")
    return values.isin(["true", "1"])


def save(fig, stem, preview):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / (stem + ".pdf"))
    if preview is not None:
        preview.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview / (stem + ".png"), dpi=200)
    plt.close(fig)


def alignment(consensus, preview):
    fig, ax = plt.subplots(2, 2, figsize=(7.16, 6.25), sharex=True, sharey=True)
    for i, g in enumerate(["sdxl", "zimage_replication"]):
        p = consensus[(consensus.generator == g) & (consensus.sample_component == "representative")]
        if len(p) != 98 or not p.n_complete_pairs.eq(20).all():
            raise ValueError(
                "Expected 98 representative images/generator with 20 complete pairs/image"
            )
        for j, dim in enumerate(["valence", "arousal"]):
            a = ax[i, j]
            a.plot([1, 7], [1, 7], ls="--", lw=0.8, color="#888888", zorder=1)
            a.scatter(
                p["human_" + dim],
                p["primary_" + dim],
                s=15,
                alpha=0.72,
                color=COLOURS[g],
                edgecolors="none",
                zorder=2,
            )
            a.set(
                xlim=(1, 7),
                ylim=(1, 7),
                xticks=[1, 2, 3, 4, 5, 6, 7],
                yticks=[1, 2, 3, 4, 5, 6, 7],
                aspect="equal",
            )
            a.set_title(f"({chr(97 + 2 * i + j)}) {NAMES[g]}: {dim}", loc="left", pad=6)
            a.set_xlabel("Human mean " + dim)
            a.set_ylabel("OASIS-affine primary score")
            a.text(
                0.03,
                0.94,
                "98 representative images",
                transform=a.transAxes,
                fontsize=7.1,
                va="top",
            )
            a.grid(alpha=0.15, lw=0.5)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.075, top=0.955, wspace=0.22, hspace=0.28)
    save(fig, "human_alignment", preview)


def read_cases(consensus):
    endpoints = pd.read_csv(ROOT / "data/tables/qualitative_endpoint_metadata.csv")
    attempts = pd.read_csv(ROOT / "data/tables/qualitative_attempt_metadata.csv")
    endpoints["primary_accepted"] = as_bool(endpoints.primary_accepted)
    attempts["episode_accepted"] = as_bool(attempts.episode_accepted)
    cases = {}
    for _, q in endpoints.iterrows():
        key = (q.generator, q.method, bool(q.primary_accepted))
        part = attempts[
            (attempts.generator == q.generator)
            & (attempts.method == q.method)
            & (attempts.episode_accepted == q.primary_accepted)
            & (attempts.episode_id == q.episode_id)
        ].sort_values("attempt")
        if len(part) != int(q.n_attempts) or part.attempt.tolist() != list(range(1, len(part) + 1)):
            raise ValueError("Trajectory attempt metadata is incomplete")
        crops = []
        for a in part.itertuples():
            p = (ROOT / a.crop_file).resolve()
            if not p.is_relative_to(ROOT):
                raise ValueError("Crop must be inside package")
            if hashlib.sha256(p.read_bytes()).hexdigest() != a.crop_file_sha256:
                raise ValueError(f"Crop changed: {a.crop_file}")
            im = Image.open(p).convert("RGB")
            if im.size != (310, 310):
                raise ValueError("Unexpected crop dimensions")
            crops.append(im)
        if part.iloc[-1].source_image_sha256 != q.image_sha256:
            raise ValueError("Terminal image identity mismatch")
        h = consensus[consensus.image_sha256 == q.image_sha256]
        if len(h) > 1:
            raise ValueError("Human sample has duplicate image identity")
        human = None if h.empty else h.iloc[0]
        if human is not None:
            if (
                abs(human.human_valence - q.human_valence) > 1e-10
                or abs(human.human_arousal - q.human_arousal) > 1e-10
            ):
                raise ValueError("Human label does not match image-level aggregate")
        cases[key] = {"endpoint": q, "attempts": part, "images": crops, "human": human}
    if len(cases) != 8:
        raise ValueError("Expected 8 supplied trajectory cases")
    return cases


def endpoint_gallery(cases, preview):
    W, H = 7.16, 4.35
    fig = plt.figure(figsize=(W, H))
    panels = [
        ("zimage_replication", "optimized_bandit", True),
        ("sdxl", "optimized_bandit", True),
        ("zimage_replication", "unchanged_retry", False),
        ("sdxl", "unchanged_retry", False),
        ("zimage_replication", "optimized_bandit", False),
        ("sdxl", "optimized_bandit", False),
    ]
    for k, key in enumerate(panels):
        row, col = divmod(k, 2)
        d = cases[key]
        q = d["endpoint"]
        g, m, accepted = key
        x = 0.10 + col * 3.58
        y = H - 0.38 - row * 1.41
        fig.text(
            x / W,
            y / H,
            f"({chr(97 + k)}) {NAMES[g]} — " + ("accepted" if accepted else "rejected"),
            fontsize=8.5,
            fontweight="bold",
            va="bottom",
        )
        a = fig.add_axes([x / W, (y - 1.11) / H, 1.0 / W, 1.0 / H])
        a.imshow(d["images"][-1], interpolation="none")
        a.axis("off")
        label = "Shared first candidate" if g == "sdxl" and accepted else METHODS[m]
        text = (
            f"{label}\nTarget: ({q.target_valence:.0f}, {q.target_arousal:.0f})\n"
            f"Primary: ({q.primary_valence:.2f}, {q.primary_arousal:.2f})\n"
            f"Secondary: ({q.secondary_valence:.2f}, {q.secondary_arousal:.2f})\n"
        )
        if d["human"] is not None:
            h = d["human"]
            text += f"Human: ({h.human_valence:.2f}, {h.human_arousal:.2f}), n = {int(h.n_complete_pairs)}"
        else:
            text += "Human: not sampled"
        fig.text((x + 1.12) / W, (y - 0.13) / H, text, fontsize=7.25, linespacing=1.42, va="top")
    save(fig, "qualitative_endpoints", preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()
    consensus = pd.read_csv(ROOT / "data/tables/image_consensus.csv")
    alignment(consensus, args.preview_dir)
    if not (ROOT / "data" / "qualitative").is_dir():
        print("Built human_alignment.pdf. Optional display crops absent. Skipping Figs. 4 and 5.")
        return
    cases = read_cases(consensus)
    endpoint_gallery(cases, args.preview_dir)
    make_trajectories(args.preview_dir)
    print("Rebuilt human_alignment.pdf, qualitative_endpoints.pdf, qualitative_trajectories.pdf")


if __name__ == "__main__":
    main()
