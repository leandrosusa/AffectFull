"""Verify the publication CSV package against this repository without extracting it."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PIPELINE = ROOT / "pipeline"


def text(raw):
    return raw.decode("utf-8-sig").replace("\r\n", "\n").rstrip("\n")


def records(raw):
    return list(csv.DictReader(io.StringIO(text(raw))))


def calibration_rows():
    fits = json.loads((DATA / "oasis_calibration_maps.json").read_text(encoding="utf-8"))
    rows = []
    for axis in ("valence", "arousal"):
        fit = fits[axis]
        rows.append((axis, "original_affine", fit["intercept"], fit["slope"], None, None, None))
        for i, (x, y) in enumerate(zip(fit["iso_x"], fit["iso_y"], strict=True), start=1):
            rows.append((axis, "oasis_isotonic", None, None, i, x, y))
    return rows


def verify(archive):
    def fetch(relative):
        info = archive.getinfo("data/" + relative)
        if info.file_size > 64 * 1024 * 1024:
            raise ValueError(f"Unexpected size for {relative}")
        return archive.read(info)

    inputs = [p for p in DATA.glob("*.csv")] + list((DATA / "tables").glob("*.csv"))
    for name in ("lambda_search_summary.csv", "lambda_confirmation_summary.csv"):
        inputs.append(PIPELINE / "development" / name)
    for path in inputs:
        name = (
            path.relative_to(DATA).as_posix()
            if path.is_relative_to(DATA)
            else "design/" + path.name
        )
        if text(fetch(name)) != text(path.read_bytes()):
            raise ValueError(f"CSV content differs for {name}")

    if text(fetch("attempts.csv")) != text(
        gzip.decompress((DATA / "attempts.csv.gz").read_bytes())
    ):
        raise ValueError("The published attempts differ from the logged attempts")

    seeds = records(fetch("design/episode_seeds.csv"))
    frozen = records((PIPELINE / "frozen/final_test.csv").read_bytes())
    if sorted((r["episode_id"], r["schedule_seed"]) for r in seeds) != sorted(
        (r["episode_id"], r["seed"]) for r in frozen
    ):
        raise ValueError("Schedule seed mismatch")
    columns = ["intercept", "slope", "knot_index", "raw_input", "fitted_output"]
    rows = [
        (r["dimension"], r["calibrator"], *(float(r[k]) if r[k] else None for k in columns))
        for r in records(fetch("oasis_calibration_maps.csv"))
    ]
    if sorted(rows) != sorted(calibration_rows()):
        raise ValueError("OASIS calibration parameters differ")
    print(f"Verified {len(inputs) + 3} publication CSVs against repository inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the publication data ZIP")
    args = parser.parse_args()
    with ZipFile(args.archive) as source:
        verify(source)


if __name__ == "__main__":
    main()
