# Model and report — reproduction guide

**Shanza Nusrat | University of Central Florida | November 2026**

## Grading entry point

From a clone with working Podman, Just and internet access, run `just`. This invokes `make submission` inside the CPU container. The Makefile runs acquisition, HRTEM audit, SQLite construction, tensor export, tensor checks, training and Typst compilation in that order. No manually generated live metrics or PDF are required. The default is three epochs unless TEM_EPOCHS is set. Use `TEM_EPOCHS=10 just` to change training duration, or `just full` for 100 CPU epochs. Changing valid training data and rerunning `just` rebuilds tensors, trains and regenerates the live results and figures; the end-to-end change-propagation test passed.

## Live outputs

| Path | Contents |
|---|---|
| `Data/Database/microscopy.db` | Unified database (1128 records for the original datasets) |
| `data/inputs/train.safetensors` | 366 development images, masks and fold assignments |
| `data/inputs/eval.safetensors` | 99 held-out images and masks |
| `data/inputs/manifest.json` | Split and sample provenance |
| `artifacts/hrtem_audit.json` | HRTEM readability audit |
| `artifacts/results.json` | Run metadata, loss history, threshold and test metrics |
| `artifacts/loss.png` | Training/validation loss |
| `artifacts/predictions.png` | Illustrative held-out predictions |
| `artifacts/best_model.pt` | Live checkpoint |
| `report.pdf` | Live report |

`just check` validates existing tensors (build the image first). `just report` recompiles existing live outputs without training. Both recipes assume their inputs exist. Live evaluation includes U-Net, all-background negative control, Otsu comparator and ground-truth identity positive control. The latter checks metric implementation, not model performance. The report reads live JSON and figures; the HRTEM section remains archived.

## Archived research edition

```sh
just reproduce
```

Produces `report-archived.pdf` using preserved research artifacts, not new inference. The archived EMPS run used 100 CUDA epochs, best epoch 97, threshold 0.50, Dice 0.7433 and IoU 0.6299. The example live three-epoch CPU run achieved 0.5771 and 0.4822; these are illustrative, not required exact reproduction targets. Archived positive identity control was not recorded. The two report modes have compiled successfully in isolated tests.

Both modes require the following archived inputs to be included in the submission:

- `experiments/gpu_100_epochs_checkpoint/artifacts/`: `results.json`, `loss.png`; retain `best_model.pt` for research provenance. The qualitative prediction figure is regenerated locally.
- `experiments/hrtem_combined_evaluation/analysis/statistical_summary.json`.
- `experiments/hrtem_combined_evaluation/analysis/hrtem_figures/`: all 12 PNG figures and `uncertainty.json` (retain SVGs and plotting script as well).
- `experiments/hrtem_final_evaluation/analysis/final_report_segmentations/`: `07_Au_comparison.png`, `09_Au_comparison.png`, `12_Au_comparison.png`, `14_Au_comparison.png`, `20_Ag_comparison.png`, `31_CdSe_comparison.png`.

Retain combined results, manifest, source provenance, original/supplementary evaluation artifacts, pilot configurations and results, frozen runners and analysis scripts. The combined analysis merges previously computed 344 and 54 image evaluations; it is not a new inference run. The default recipe does not regenerate archived HRTEM results. The frozen runner and supplementary runner are separate research workflows, not invoked by `just reproduce`.

## Integrity verification

On macOS (Linux: use `sha256sum` instead):

```sh
shasum -a 256 \
  experiments/gpu_100_epochs_checkpoint/artifacts/best_model.pt \
  experiments/hrtem_combined_evaluation/combined_results_cpu.json \
  experiments/hrtem_combined_evaluation/combined_manifest.json
```

Expected hashes in order:

```text
9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d
27c95e088385293d0ccde9aac2b049bf0a253a0d4cb890728d11d191fbc1bc61
ec92c0ae7f495e318f3dfaf865fcccdc969d9d7aec524849c37a221c335dcb76
```

All three matched during the project integrity check. These hashes identify archived artifacts, not expected hashes for newly trained models.

## Training-data change propagation verification

The default pipeline was tested in an isolated APFS copy of the
repository. One fitting image (EMPS:00655d9628, fold 2) was
intensity-inverted without changing its ground-truth mask.

Running `just` regenerated the database, tensors, trained model,
evaluation metrics, figures and PDF in approximately 3 minutes
50 seconds.

Numerical verification confirmed:

- Exactly one fitting image and 65,536 resized tensor pixels changed.
- All 74 validation images and 99 held-out test images were unchanged.
- All segmentation masks, split assignments, group IDs and folds
  were unchanged.
- All 22 model parameter tensors changed numerically.
- Results JSON, checkpoint, loss figure, prediction figure and PDF
  had different SHA-256 fingerprints.
- All seven protected original control artifacts retained their
  fingerprints.
- The archived GPU checkpoint, combined HRTEM results and combined
  HRTEM manifest remained unchanged in both repositories.

| Metric | Original data | Modified data |
|---|---:|---:|
| Mean test Dice | 0.577098 | 0.553733 |
| Mean test IoU | 0.482241 | 0.457313 |
| Selected threshold | 0.42 | 0.44 |

This is a functional reproducibility test, not an experiment
establishing the general effect of intensity inversion on
segmentation performance. Exact deterministic reproducibility
across hardware environments was not established.

The modified dataset was not included in the submission.

## Validation and troubleshooting

- Run `just --list` and `podman info` before starting. If the macOS Podman machine is stopped, start it.
- If downloads fail, inspect the error and rerun after resolving connectivity or storage issues. Do not silently omit missing HRTEM pairs.
- If report compilation fails, inspect the missing path or Typst diagnostic. Both modes need archived inputs even when live training succeeds.
- Check `artifacts/results.json`, loss/prediction PNGs and nonempty `report.pdf` after the live run. Check the PDF's selected epoch, device and metrics against JSON.
- Before submission verify all required archive inputs are tracked, no raw data or live outputs are staged, and a fresh clone runs `just` successfully. Do not rely on case-insensitive macOS paths for Linux portability.

The complete default pipeline and training-data change propagation test passed on Apple Silicon using Podman. Independent clean-clone verification passed using cached raw datasets and container layers. CPU/GPU results need not be bit-identical. See [README.md](README.md) for scientific results and limitations.

## Independent clean-clone verification

The scientific pipeline at commit `078e3cd` was cloned into an
independent local Git repository and executed using `just` on
Apple Silicon with Podman.

Raw datasets were populated using APFS copy-on-write copies.
Existing container build layers were reused.

The pipeline completed successfully and regenerated the SQLite
database, Safetensors, trained checkpoint, evaluation metrics,
figures and scientific PDF.

The original and cloned repositories had identical commit
identities and clean Git working trees after execution.

Exact numerical equality was confirmed for nine JSON fields:

- Random seed
- Number of epochs
- Best epoch
- Fitting record count
- Validation record count
- Held-out test record count
- Prediction threshold
- Complete training and validation loss history
- Held-out test metrics

The reproduced three-epoch CPU model achieved a mean held-out
Dice of 0.577098 and mean IoU of 0.482241.

This verifies numerical reproducibility in the tested environment.
It does not establish cross-platform bitwise reproducibility
or independently verify a complete fresh dataset download.

See [Dataset Attribution](DATASET_ATTRIBUTION.md) for
third-party dataset sources and rights considerations.

## Archived qualitative prediction reconstruction

The original 100-epoch GPU checkpoint and numerical results
are preserved unchanged.

The command `just reproduce` prepares and validates the
evaluation tensors, reconstructs the qualitative EMPS
prediction figure using CPU inference, and compiles
`report-archived.pdf` without model retraining.

The reconstructed figure is written to
`artifacts/archive_predictions.png` and excluded from Git.

The integrated archive reproduction test completed in
83.85 seconds on Apple Silicon using cached datasets
and container layers.

Repeated CPU inference reproduced the following metrics:

| Image ID | Dice | IoU |
|---|---:|---:|
| EMPS:0384c4e782 | 0.269583 | 0.155791 |
| EMPS:04dbda93f9 | 0.787985 | 0.650145 |

The reconstructed figure is visually consistent with
the original GPU figure. Bitwise equality is not claimed.

The historical archived training script contains a legacy
hardcoded 30-epoch report conclusion. It is retained
unchanged for provenance and is not used to generate the
final scientific report.
