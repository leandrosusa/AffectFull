"""Run the offline AffectFull reproduction suite. No external services are used."""

from pathlib import Path
import argparse
import hashlib
import os
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
TABLES = {
    "automated.tex": "fcc428343c800b7a886bb5579164e4072363f6295140d21e9e5643e531f3f8de",
    "calibration.tex": "183b60b86a22653744689950383edd985f01e3160428f93dba42220fe1ccb00b",
    "human_summary.tex": "ff0b4c16c632b88a5d527a771d441006cefc5c84466879c81aebcff884d1b6a4",
    "single.tex": "91d24dd37bdfeff4569c582c4e3bf4bb1c054f0bdd1ae08dcb65039cb92ea334",
    "sensitivity.tex": "db483dfc0a703e1389d89830fe60c99c5e3a39847b04ab4e3e7c1fa3b5100ef0",
    "confusion.tex": "0d11313ecc2cb0d44a18d4d4a3f9171fc946d82f9d1a59385c953cd53a575ab4",
}


def run(script, *args):
    print(f"\n> {script} {' '.join(args)}", flush=True)
    subprocess.run(
        [sys.executable, "-B", str(ROOT / script), *args],
        cwd=ROOT,
        check=True,
        env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"},
    )


def check_inputs():
    entries = (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    for entry in entries:
        digest, name = entry.split("  ", 1)
        p = ROOT / name
        raw = p.read_bytes()
        if p.suffix not in {".npz", ".gz"}:
            raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Input differs from the release: {name}")
    print(f"Verified {len(entries)} input file checksums.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-plots", action="store_true", help="Skip figures and typeset table inputs"
    )
    args = parser.parse_args()
    check_inputs()
    run("tests/test_rules.py")
    run("ratings/test_bootstrap.py")
    run("pipeline/run.py", "--work", "outputs/check", "check")
    run("pipeline/replay.py")
    run("scripts/verify_actions.py")
    run("scripts/verify_automated.py")
    run("scripts/verify_sampling.py")
    run("ratings/verify.py")
    run("scripts/posthoc.py")
    if not args.no_plots:
        run("scripts/make_tables_support.py")
        run("scripts/make_human_figures.py")
        for table, expected in TABLES.items():
            body = (ROOT / "outputs/tables" / table).read_text(encoding="utf-8").strip()
            if hashlib.sha256(body.encode()).hexdigest() != expected:
                raise ValueError(f"Mismatch with the manuscript table: {table}")
        print("Six LaTeX tables verified against the main manuscript and supplement.")
    print("\nOffline checks passed. See outputs/ for regenerated files.")


if __name__ == "__main__":
    main()
