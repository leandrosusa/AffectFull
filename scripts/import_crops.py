"""Import only checksum-matched figure crops from an authorized paper source ZIP."""

import argparse
import csv
import hashlib
from pathlib import Path
import re
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with (ROOT / "data/tables/qualitative_attempt_metadata.csv").open(
        encoding="utf-8-sig", newline=""
    ) as src:
        required = {r["crop_file"]: r["crop_file_sha256"] for r in csv.DictReader(src)}
    if len(required) != 20:
        raise ValueError("Expected 20 distinct figure crops")
    crops = {}
    with zipfile.ZipFile(args.archive) as source:
        for name, digest in required.items():
            if not re.fullmatch(r"data/qualitative/crop_[a-f0-9]{64}\.png", name):
                raise ValueError(f"Unexpected image name: {name}")
            entry = source.getinfo(name)
            if entry.file_size > 1_000_000:
                raise ValueError(f"Unexpected size: {name}")
            data = source.read(entry)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected crop checksum: {name}")
            crops[Path(name).name] = data
    target = ROOT / "data/qualitative"
    target.mkdir(exist_ok=True)
    for name, content in crops.items():
        dest = target / name
        if dest.exists() and dest.read_bytes() != content:
            raise FileExistsError(f"An unrelated file already exists at {dest}")
        if not dest.exists():
            dest.write_bytes(content)
    print(
        "Verified 20 display crops. Run python scripts/make_human_figures.py to build Figures 3–5."
    )


if __name__ == "__main__":
    main()
