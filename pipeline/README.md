# Generation and policy development

Run the commands below from the `pipeline` directory. The offline replay takes seconds on a CPU. The optional experiments use CUDA, external model downloads and a paid vision API.

## Verify the published controllers offline

```bash
python -m pip install numpy
python replay.py
```

The script ranks 21 development candidates, checks the five confirmation candidates, and applies the one-standard-error rule. It then rebuilds both final LinUCB policies from their recorded contexts and component rewards. Each policy starts with identity matrices and zero reward vectors. The script checks every selected action and weighted reward, then compares every arm's learned parameters to the frozen arrays.

Expected results include reward candidate **L005** with weights **(0, 1, 0)** and **680 updates across 245 episodes** for each of the selected and equal-weight policies. The first generation attempt has no preceding action, so it contributes no update. Episodes with an immediate acceptance have an empty updates list.

| Folder | Contents |
| --- | --- |
| `development/` | Validation and confirmation summaries, plus one JSON record per training episode for each final bandit. Each update records the ten input features, action, three reward terms, and total reward. |
| `frozen/` | Evaluation schedule, affine coefficients, selected weights, two controller states, and numeric DINOv2 ridge parameters. |
| `prompts/` | Eight scene templates per category across ten categories. |
| `configs/` | Model revisions, generation parameters, thresholds, reward search, seeds and runtime limits. |
| `affect_corpus/` | Core study code for prompts, checks, rewards, calibration, training and the single-generator experiment. Original MIT terms are in `affect_corpus/LICENSE`. |
| `comparison/` | Two-generator evaluation with the fitted controllers, including the SDXL long-prompt padding implementation. |

The feature order appears in `affect_corpus/control/policies.py`. The acceptance rule is implemented by `_decision` in `affect_corpus/control/episode.py`. The original action identifier `fresh_regeneration` means regeneration. The code uses `optimized_bandit` for the development-selected policy and `zimage_replication` for Z-Image in the two-generator comparison.

## Set up the optional experiments

Use a separate Python 3.11 environment on a Linux CUDA host. Install PyTorch and torchvision for the machine's CUDA version first. The recorded runs used PyTorch 2.5.1 and A100 or H100 GPUs. Allow capacity for model downloads, caches and thousands of full-resolution images. Confirm the model access conditions before running.

```bash
python -m pip install -r requirements.txt
python run.py check
```

The check rebuilds the final schedule from the prompt bank and seed, loads all five policies, and checks the ridge feature dimensions. It needs no GPU or API key. Model and package availability may change. The full GPU workflow requires access to the named snapshots, including the primary judge in `configs/study.yaml`. A different judge changes the experimental condition.

Set `OPENAI_API_KEY` through the process environment or a secret manager. Keep credentials and work directories outside version control. The `--live` switch enables costly operations. Generation sends candidate images to the configured external evaluator. Review the intended costs and permitted uses before starting. The validation limit in `configs/comparison.json` applies per comparison worker and does not cap total spending or development runs.

## Run the two-generator comparison

The following example pilots one central target for each generator, then evaluates all policies on each generator. A completed pilot is required before that generator's formal run. To try the workflow on a small scale, run only the first pilot.

```bash
python run.py --live pilot sdxl one_shot
python run.py --live pilot zimage_replication one_shot
for generator in sdxl zimage_replication; do
  for policy in one_shot unchanged_retry rule_based equal_weight_bandit optimized_bandit; do
    python run.py --live generate "$generator" "$policy" || exit 1
  done
done
python run.py collect
python run.py --live secondary
```

Results go under `work/comparison/` by default. To choose another location, supply `--work /path/to/experiment` immediately after `run.py` on every command. Each generate command processes 490 ordered episodes, loading the fixed evaluation schedule and controllers. If a time or call budget interrupts a run, inspect the logs and resume the same command with the same workspace. Start a new workspace for changes to settings or source. `collect` writes `analysis/combined_endpoints.csv` after all ten runs finish. `secondary` recomputes this table with the DINOv2 outputs.

The portable workflow replaces cluster-specific launch scripts with a local command, retains per-candidate checkpoints, and records the settings and hashes of comparison inputs. The supplied ridge model stores the fitted scaler mean and scale, coefficient matrix and intercept as numeric arrays. `frozen_ridge.py` applies these to normalized DINOv2 CLS features and clips predictions to [1, 7]. No serialized Python objects are needed for the frozen comparison. New model executions may vary with hardware, libraries, or external services. Use the archived records for direct comparisons with the paper.

## Optional development and single-generator study

These stages are independent of the frozen comparison. To repeat calibration, separately obtain OASIS and place the 900 images in `work/development/data/oasis/images/`. Provide `work/development/data/oasis/oasis_metadata.csv` with the original row order and columns `filename`, `valence` and `arousal`. Check the source terms and authorization for sending the images to the external evaluator before running calibration.

```bash
python run.py develop schedule
python run.py develop prepare
python run.py --live develop calibrate
python run.py --live develop search
python run.py --live develop train
python run.py --live develop evaluate
```

The calibration stage estimates the primary affine map and secondary regressor. Search trains and validates all 21 weight triples and confirms five. Training fits both final policies and three reward ablations. Evaluation runs six Z-Image policies and the ablations. This path uses a locally fitted secondary model in the development workspace. Load only outputs from your own trusted runs. Development outputs do not replace the supplied frozen inputs. The single-generator study and the two-generator comparison use separate evaluation records.
