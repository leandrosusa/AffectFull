# Human-rating analyses

Run the following from the repository root with Python, NumPy and pandas.

```sh
python ratings/verify.py
python ratings/test_bootstrap.py
```

These commands run offline and do not write results to disk. The first uses 300 image summaries. The second runs unit tests on a small fictional panel with incomplete overlap between raters and images.

## What the public tables support

The checks in [verify.py](verify.py) use [image_consensus.csv](../data/tables/image_consensus.csv), the [OASIS score maps](../data/oasis_calibration_maps.json) and the corresponding reference tables under `data/tables` and in [calibration_metrics.csv](../data/calibration_metrics.csv). A mismatch raises an exception. Numeric comparisons use an absolute tolerance of 1e-9.

- A human mean hit requires both absolute errors to be at most the specified tolerance. At 0.75 the representative sample has 11 hits for SDXL and 3 for Z-Image, each out of 98. All 96 boundary-target images miss at least one target. [posthoc.py](../scripts/posthoc.py) further checks all 132 images requested in the 33 excluded cells, including 36 images at interior targets.
- For each representative image, the normalized distance is the Euclidean distance between its two mean ratings and its target, divided by six. The SDXL minus Z-Image differences are 0.051406 in mean distance and 0.081633 in hit rate, or 8.16 percentage points.
- The script checks whether the supplied marginal intervals fall within the two target bands. The intervals are calculated separately for each dimension.
- The operational decision table compares the recorded automated decision at 0.75 with human mean hits under four tolerances. The affect-only table varies the tolerance for both the judge and the human means, excluding the six additional checks.
- Interval-scaled Krippendorff's alpha can be recovered from image-level counts, means and unbiased standard deviations. The calculation combines within-image and between-image sums of squares.
- The script refits affine and isotonic calibrations on the 112 representative development images pooled across generators. It checks all six evaluators on the 84 representative and 35 diagnostic test images, keeping the two samples separate. No scene template occurs in both partitions. The diagnostic sample intentionally overrepresents particular outcomes.

The individual ratings and their grouping by participant are absent from this release. The published per-image intervals and the two paired bootstrap intervals cannot be independently regenerated from the aggregate tables.

## Optional analysis of independently supplied ratings

[bootstrap.py](bootstrap.py) implements the paired generator analysis with a participant and target-cell bootstrap. Use it only with an authorized, de-identified file kept outside the repository. Provide eligible, complete rating pairs after applying the study's inclusion and quality criteria. Exclude direct identifiers and recruitment-platform identifiers.

```sh
python ratings/bootstrap.py /path/to/ratings.csv --manifest /path/to/manifest.csv
```

| File | Required columns | Unit |
| --- | --- | --- |
| Ratings | `rater_id`, `blind_id`, `valence`, `arousal` | One row per observed participant and image. Use a consistent arbitrary participant code across both generators. Both ratings must be integers from 1 to 7. |
| Manifest | `blind_id`, `generator`, `sample_component`, `pair_id`, `cell_id`, `target_valence`, `target_arousal` | One row per image. The default manifest uses only these columns from the supplied image summary. |

For a compatible design, label representative images `representative`. Within each matched pair, use one `sdxl` and one `zimage_replication` image with the same target. Use an equal number of matched pairs per cell. Include all eligible observers in the ratings file. The analysis retains their shared participant pool and computes contrasts on representative images only. The function recomputes human means from the supplied ratings.

The default settings are 1,000 draws and seed 20261218. Each draw uses multinomial weights for entire participants, shared across generators, and samples target cells with replacement while retaining every pair in each selected cell. Results on standard output include the two point estimates and percentile intervals. The exact random draws depend on the ordering of participant codes and NumPy version.

As in the study implementation, an image with no positive rater weight in a draw has an undefined distance and fails the hit comparison. Undefined distances are omitted when averaging pairs within a cell and cells within the draw. A draw with no valid distance raises an error. For sparse panels, assess this convention before interpreting results.

The tests compare the paired estimates and interval bounds against the original implementation run on the same fictional data. They also check identical generator outcomes, duplicate observations and unmatched pairs.
