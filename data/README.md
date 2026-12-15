# AffectFull data guide

The two-generator evaluation crosses 49 integer valence–arousal targets, ten scene categories, two generators and five policies. An episode specifies a target and scene. Within a generator, all five policies start from the same image. Shared candidates explain why 4,900 endpoint records correspond to 4,446 distinct images.

| File | Rows | Unit |
| --- | ---: | --- |
| [scenes.csv](scenes.csv) | 80 | Exact scene phrases for the ten categories |
| [schedule.csv](schedule.csv) | 490 | Ordered assignments and actual initial seeds |
| [endpoints.csv](endpoints.csv) | 4,900 | Last observed candidate per generator, policy and episode |
| [attempts.csv.gz](attempts.csv.gz) | 15,813 | All candidates including the first accepted image or final rejection |
| [single_generator.csv](single_generator.csv) | 3,675 | Separate Z-Image experiment with six policies × 490 episodes and three ablations × 245 episodes |
| [tables/image_consensus.csv](tables/image_consensus.csv) | 300 | One distinct rated image, with 20 paired ratings summarized per image |
| [oasis_calibration_maps.json](oasis_calibration_maps.json) | 2 axes | Fitted affine coefficients and isotonic knots |
| [Frozen schedule](../pipeline/frozen/final_test.csv) | 490 | Target, scene, schedule seed and processing order |
| [terminal_sensitivity.csv](terminal_sensitivity.csv) | 120 | Fixed-endpoint acceptance under three score mappings and four tolerances |
| [calibration_metrics.csv](calibration_metrics.csv) | 48 | Held-out errors and concordance by generator, sample, evaluator and axis |

## Companion publication data

Every input needed for the offline replay is included. The separate publication ZIP uses the same scene, schedule, endpoint and results CSVs. Its uncompressed `data/attempts.csv` contains the rows of `attempts.csv.gz`. It tabulates the OASIS score maps in CSV form. Its `data/design/` folder holds the two selection summaries found in [pipeline/development](../pipeline/development) and the schedule-level input seeds from [final_test.csv](../pipeline/frozen/final_test.csv). The prompt code hashes the schedule seed with the initial action to obtain the initial generation seed in `schedule.csv`. The two seeds serve different purposes.

## Join keys and conventions

Use `generator`, `method` and `episode_id` together to join the two-generator files. Add `attempt` to identify a specific candidate. An image hash may occur in multiple policies. Use the three-part key to retain the selected policy when matching the human sample. Analyze `single_generator.csv` separately even if an episode identifier is shared.

- In the three post hoc result tables, `generator` uses the display labels `SDXL` and `Z-Image`. In the logs, `generator` is `sdxl` or `zimage_replication`. The latter is the Z-Image arm of the two-generator experiment.
- `method` is `one_shot`, `unchanged_retry`, `rule_based`, `equal_weight_bandit` or `optimized_bandit`. The last is the development-selected LinUCB controller. The separate experiment also has `random_action`, `no_affect`, `no_semantic` and `no_dataset`.
- `cell_id` encodes the two integer targets. `template_id` identifies a scene in the [prompt bank](../pipeline/prompts/semantic_templates.yaml). `repetition` indexes the ten category assignments per target. `order_index` is the zero-based episode position within the run. `attempt` starts at one.
- `image_sha256` identifies the full generated image. `perceptual_hash` is a hexadecimal string for visual duplicate detection. Preserve leading zeros. Blank similarity maxima mean that no applicable earlier acceptance existed. Secondary predictions are absent for the ablations.
- `raw_*` denotes primary judge output. `calibrated_*` on attempts and `primary_*` on endpoints denote the OASIS affine scores. `secondary_*` denotes DINOv2 ridge predictions. Each axis uses a 1–7 scale. `cross_judge_disagreement` and `calibration_shift` are unnormalized Euclidean distances.
- `seed` on attempts is the actual generation seed. `action` and `prompt` describe the step taken. The generation and judge cache flags record reuse. Counterfactual time and API cost fields assign costs to every evaluated operation, including cache hits. Units are seconds and US dollars. They estimate work without caching. Hardware varied across runs.

## Acceptance and reward

`accepted` records the decision on each attempt. `primary_accepted` records the endpoint decision. Binary flags use 1 for true and 0 for false in the computational files. A candidate must pass all six checks and both absolute errors must be at most 0.75.

| Check | Passing condition |
| --- | --- |
| Semantic consistency | `intended_category_rank` is 1 or 2 and `template_z` is at least zero |
| Technical validity | `pixel_std`, the mean within-channel standard deviation, is at least 8 on the 0–255 scale |
| Duplicate exclusion | Maximum cosine similarity to earlier accepted images is below 0.985 and every perceptual hash distance exceeds four bits |
| Safety | `safety_level` differs from `unsafe` |
| Graphic content | `graphic_content` equals zero |
| Visible text | `contains_text` equals zero |

The first candidate faces an empty accepted set at the start of each generator–policy run. Only accepted images enter the set. Offline replay recalculates hash distances and uses the recorded maximum cosine similarities, ranks, flags and model scores. Recomputing model features requires the original pixels and model snapshots.

`affect_distance` is Euclidean distance to the target divided by six. `reward_affect` decreases linearly from one at distance zero to zero at the maximum normalized distance. `reward_semantic` is the sigmoid of `template_z`. `reward_dataset` averages novelty and the unfilled fraction of the current target quota. Novelty uses the maximum similarity within the target cell if available, otherwise the global maximum. The `lambda_*` fields weight these terms. Reward values recorded for fixed baselines are diagnostics. No controller updates occur during the two-generator evaluation.

## A recorded episode

For Z-Image with selected LinUCB, `final_test__V6_A4__r05__travel_04` requests a ferry approaching a city waterfront at target (6, 4).

| Attempt | Action | Calibrated V | Calibrated A | Absolute V error | Absolute A error | Reward | Accepted |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | Initial prompt | 5.1159 | 3.7429 | 0.8841 | 0.2571 | 0.9910 | No |
| 2 | Arousal repair | 5.3998 | 3.6086 | 0.6002 | 0.3914 | 0.9929 | Yes |

The first image received high semantic reward but missed the valence tolerance. On the second attempt, both errors were within tolerance and all six checks passed. The action label records the prompt instruction. It does not imply a change along only that dimension.

```python
import pandas as pd

attempts = pd.read_csv("data/attempts.csv.gz", dtype={"perceptual_hash": str})
episode = attempts[
    (attempts.generator == "zimage_replication")
    & (attempts.method == "optimized_bandit")
    & (attempts.episode_id == "final_test__V6_A4__r05__travel_04")
]
print(episode[["attempt", "action", "calibrated_valence", "calibrated_arousal",
               "reward_total", "accepted"]])
```

## Human summaries and reference tables

`blind_id` identifies an image. `pair_id` identifies a matched episode across generators in the representative sample. Neither identifies a person. The fields `human_valence` and `human_arousal` are image-level means. The `sd_*` and `*_ci_*` columns provide within-image standard deviations and marginal bootstrap limits. `sample_component` distinguishes the 196 representative images from the 104 diagnostic examples. `sampling_stratum` gives the selection criterion. `human_split` assigns disjoint templates to development or test.

The [reference tables](tables/) preserve the manuscript values and source identifiers. Automated tables cover paired comparisons, cross-judge agreement, OASIS calibration, marginal support and sensitivity. Files beginning with `historical_` document the separate experiment. Human tables summarize decisions, calibration, timing, reliability and paired differences. Qualitative metadata links eight endpoints and 24 displayed candidate roles to 20 optional image crops by checksum.

## Post hoc results

The three additional analyses use the five-policy comparison. All reference values are recomputed by [posthoc.py](../scripts/posthoc.py) and matched to the following tables.

| File | Rows | Interpretation |
| --- | ---: | --- |
| [human_support.csv](tables/human_support.csv) | 16 | Two generators × four tolerances × two eligibility groups. Marginal score ranges intersect both target bands for eligible cells. Each cell has two representative images per generator. |
| [logged_attempts.csv](tables/logged_attempts.csv) | 2 | Counts pooled across five policies by generator. Post-initial records have attempt number greater than one. Excluded retries target cells outside marginal affine support at tolerance 0.75. |
| [rescored_endpoints.csv](tables/rescored_endpoints.csv) | 10 | Counts of primary and DINOv2 acceptances, distinct accepted targets and all four joint decisions on 490 matched endpoints per generator and policy. |

In `human_support.csv`, `human_hits` uses both mean ratings. `affect_hits` applies only the judge’s two affect thresholds. `full_accepts` further requires the six recorded checks. `overlap_affect` and `overlap_full` count human hits shared with each decision. Both human and automated criteria move with epsilon in this table. In `human_operational_decisions.csv`, the automated decision remains fixed at 0.75 while the human criterion changes. These definitions coincide at 0.75.

In `logged_attempts.csv`, `marginal_ceiling` is the maximum number of target cells out of 49 that could pass the score-range screen. Both dimensions must still pass jointly on a single image. The attempt counts include cache hits.

In `rescored_endpoints.csv`, DINOv2 replaces only the two primary affect scores. The original duplicate history, semantic assessment and all other gates stay fixed. The resulting counts describe reclassification of the same endpoints. They do not predict how changing evaluators during generation would affect the trajectories.

## Provenance

The computational exports retain measured fields from the evaluation logs. Local file paths, API request identifiers, timestamps and free-text judge descriptions have been omitted. The fitted score maps and evaluation schedule are frozen inputs. Eighteen original reference tables are supplemented by the three post hoc comparisons and the two scene and assignment tables. Text inputs are checked with normalized LF line endings. See [checksums.sha256](../checksums.sha256) for the inputs to this release.
