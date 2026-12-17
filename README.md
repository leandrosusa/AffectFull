# AffectFull

**Evaluating Closed-Loop Affect Control for Generative Visual Communication**

Leandros Stefanopoulos and Aggelos K. Katsaggelos · Northwestern University

Can an image generator depict a scene with a requested level of pleasantness and activation? AffectFull separates three questions. Can the judge assign a score near the target? Does revising the prompt help at a fixed attempt budget? Do observers perceive the requested affect?

This work has been submitted to the IEEE for possible publication. Copyright may be transferred without notice, after which this version may no longer be accessible.

<img src="docs/protocol.svg" width="100%" alt="Two image generators and five policies produce 4,900 endpoint records. A blinded study of 300 images compares 196 representative images and 104 diagnostic examples.">

## Reproduce the results

Use a clean Python 3.12 environment. The following commands run from the repository root. Once the dependencies are installed, the analysis runs offline on a CPU without API credentials, model downloads, or individual survey responses.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The program verifies the input checksums, runs eight unit tests, rebuilds both learned policies from recorded training updates and checks the reported results. It writes analysis tables, LaTeX inputs and quantitative figures under `outputs/`. Use `python reproduce.py --no-plots` to skip rendering. A mismatch stops the run and identifies the failing check.

| Question | Command | What it checks |
| --- | --- | --- |
| Which reward was selected? | `python pipeline/replay.py` | 21 weight combinations, five confirmations and 1,360 training updates |
| Which prompts did the policies choose? | `python scripts/verify_actions.py` | Prompt text, seeds and all 10,913 retry decisions |
| Which images passed the primary rule? | `python scripts/verify_automated.py` | The six checks, affective errors, rewards, stopping, paired tests and sensitivity analyses |
| How did the evaluator affect results? | `python scripts/posthoc.py` | Human hits by eligible target region, post-initial attempt counts, and DINOv2 rescoring of every saved endpoint |
| Which images were rated? | `python scripts/verify_sampling.py` | The 196 representative and 104 diagnostic records and the template split |
| What did observers perceive? | `python ratings/verify.py` | Target hits, distance, agreement and held-out calibration from image summaries |

## Reading the results

Each generator faced 490 episodes per policy. The two four-attempt policies below reached the same acceptance count on each generator. They differed on 14 SDXL episodes and 12 Z-Image episodes.

| Generator | One shot | Unchanged retry | Selected LinUCB | Human mean hits |
| --- | ---: | ---: | ---: | ---: |
| SDXL | 25/490 | 42/490 | 42/490 | 11/98 |
| Z-Image | 34/490 | 44/490 | 44/490 | 3/98 |

Automated acceptance requires absolute valence and arousal errors of at most 0.75 each and six additional checks. A human mean hit uses the two rating means alone. The human column pools the five policies in the representative sample. The 104 diagnostic images were deliberately selected for separate analyses.

The fitted OASIS affine map can reach the tolerance regions of at most 16 of the 49 targets. Offline sensitivity analyses rescore the recorded endpoints while holding the six checks fixed. A different stopping rule during generation could change the images and the accepted set.

### Three post hoc analyses

Use `python scripts/posthoc.py` for the additional analyses alone. They use the recorded endpoints and human image means. Results are descriptive. All counts below use a tolerance of 0.75 per axis.

- **Evaluator choice.** For selected LinUCB, replacing primary affect estimates with DINOv2 predictions while holding the six checks fixed yielded 20 vs. 42 acceptances on SDXL and 22 vs. 44 on Z-Image, out of 490 each. The two rules accepted 18 common endpoints on each generator.
- **Retry records.** Of 10,913 post-initial attempts, 7,920 (72.6%) targeted the 33 cells excluded by the affine calibration range. The count includes reused candidates, so it cannot be converted directly to GPU savings.
- **Perceived affect.** All 14 representative human mean hits were among the 64 images requested in the 16 eligible cells. There were no hits among the 132 images requested in excluded cells. Seven human hits passed the complete automated rule. Of the seven misses, five failed the automated affect criterion and two failed another check. The original controller influenced which images were rated.

The program compares computed values to [human_support.csv](data/tables/human_support.csv), [logged_attempts.csv](data/tables/logged_attempts.csv) and [rescored_endpoints.csv](data/tables/rescored_endpoints.csv) and writes verified tables to `outputs/analysis/`. See the [data guide](data/README.md) for units and denominators.

## Explore the project

- [Data guide and worked example](data/README.md) explains the record keys, fields, and a two-attempt episode.
- [Generation and policy development](pipeline/README.md) covers the 80 templates, model settings, fitted parameters and optional live workflow. Live generation requires CUDA, external services and potentially substantial API charges.
- [Human-rating analyses](ratings/README.md) describes the aggregate results and the paired bootstrap for authorized data.
- [Study design](docs/protocol.svg) is the editable vector source for Figure 1. The default run regenerates Figures 2 and 3 and checks the LaTeX inputs for Tables II–IV and VI–VIII against the paper and its four-page supplement.

## Scope of the release

The analysis uses recorded scores, actions, hashes and image-level rating summaries. It does not redistribute the 300 stimulus images, participant-level responses, OASIS images, credentials, or foundation model weights. Individual ratings are needed to repeat the participant-level resampling. The included bootstrap tests use fictional observations.

The companion CSV archive is optional. This repository already includes the inputs for offline reproduction. To check a copy of the publication data package, run `python scripts/verify_publication.py /path/to/data.zip`. The program reads the ZIP without extracting or modifying it.

Regenerating Figures 4 and 5 requires twenty checksum-matched display crops. The manuscript TeX project contains only the compiled graphics. Authors with a separate authorized archive containing the original `data/qualitative/crop_*.png` files can run the optional commands below.

```bash
python scripts/import_crops.py /path/to/crop_archive.zip
python scripts/make_human_figures.py
```

## Citation and reuse

Please cite the accompanying AffectFull manuscript and identify the release or commit used in your analysis. See [CITATION.cff](CITATION.cff) for author information and [NOTICE.md](NOTICE.md) for the scope of the original software license.
