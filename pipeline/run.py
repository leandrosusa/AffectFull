"""Run optional GPU experiments or validate the frozen evaluation setup offline."""

import argparse
import os
from pathlib import Path

from comparison.core import ROOT, METHODS, configure, get_legacy, schedule


def check(settings):
    import pandas as pd
    from affect_corpus.data.schedule import build_phase_schedule
    from comparison.generation import policy_for
    from frozen_ridge import predict
    import numpy as np

    cfg = get_legacy(settings)
    observed = schedule(settings)
    if len(observed) != 490 or settings["methods"] != METHODS:
        raise ValueError("Unexpected evaluation size or method list")
    pd.testing.assert_frame_equal(build_phase_schedule(cfg, "final_test"), observed)
    for method in METHODS:
        policy_for(settings, method, cfg)
    model = ROOT / "frozen/dinov2_ridge.npz"
    with np.load(model, allow_pickle=False) as p:
        np.testing.assert_allclose(predict(model, p["mean"]), p["intercept"], atol=1e-5)
    print("Validated the 490-episode schedule, five policies, and ridge dimensions.")


def develop(stage, workspace):
    from affect_corpus.config import load_config
    from affect_corpus.data.oasis import prepare_oasis_manifest
    from affect_corpus.data.schedule import write_all_schedules
    from affect_corpus.experiments import lambda_search as search
    from affect_corpus.experiments import oasis, final

    d = workspace.resolve() / "development"
    os.environ.update(
        AFC_CODE_ROOT=str(ROOT),
        AFC_PROJECT_ROOT=str(d),
        AFC_SCRATCH_ROOT=str(d / "scratch"),
    )
    cfg = load_config(ROOT / "configs/study.yaml")
    cfg.ensure_directories()
    if stage == "schedule":
        write_all_schedules(cfg)
        search.make_lambda_manifest(cfg)
    elif stage == "prepare":
        prepare_oasis_manifest(cfg)
    elif stage == "calibrate":
        for shard in range(cfg.oasis.openai_shards):
            oasis.score_oasis_shard(cfg, shard)
        oasis.fit_oasis_calibration(cfg)
        oasis.fit_oasis_secondary(cfg)
    elif stage == "search":
        for index in range(len(search.manifest(cfg))):
            search.run_lambda_candidate(cfg, index)
        top = search.select_confirmation_candidates(cfg)
        for index in range(len(top)):
            search.run_confirmation(cfg, index)
        print(search.finalize_lambda(cfg))
    elif stage == "train":
        for index in range(len(final.TRAINABLE)):
            final.train_final_policy(cfg, index)
    elif stage == "evaluate":
        for index in range(len(cfg.experiment.methods)):
            final.run_main_method(cfg, index)
        for index in range(len(cfg.experiment.ablations)):
            final.run_ablation(cfg, index)
        final.secondary_generated(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work", type=Path, default=ROOT / "work", help="Output folder"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable generation, downloads, and/or billable API calls",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Validate the design on CPU")
    commands.add_parser("collect", help="Join all completed generator runs")
    commands.add_parser(
        "secondary", help="Run the frozen secondary model on completed runs"
    )
    for mode in ("pilot", "generate"):
        sub = commands.add_parser(
            mode, help="Run one cell" if mode == "pilot" else "Run 490 episodes"
        )
        sub.add_argument("generator", choices=["sdxl", "zimage_replication"])
        sub.add_argument("method", choices=METHODS)
    dev = commands.add_parser(
        "develop", help="Recompute a development or single-generator stage"
    )
    dev.add_argument(
        "stage",
        choices=["schedule", "prepare", "calibrate", "search", "train", "evaluate"],
    )
    args = parser.parse_args()
    live = args.command in {"pilot", "generate", "secondary"} or (
        args.command == "develop" and args.stage not in {"schedule", "prepare"}
    )
    if live and not args.live:
        parser.error(
            "Use --live before the command to acknowledge compute and potential API costs."
        )
    if live and args.command != "secondary" and not os.getenv("OPENAI_API_KEY"):
        parser.error(
            "Set the OPENAI_API_KEY environment variable outside the repository."
        )
    if args.command == "develop":
        develop(args.stage, args.work)
        return
    settings = configure(args.work)
    if args.command == "check":
        check(settings)
        return
    from comparison.generation import run, collect, secondary

    if args.command in {"pilot", "generate"}:
        run(
            settings,
            args.generator,
            METHODS.index(args.method),
            pilot=args.command == "pilot",
        )
    elif args.command == "collect":
        collect(settings)
    else:
        secondary(settings)


if __name__ == "__main__":
    main()
