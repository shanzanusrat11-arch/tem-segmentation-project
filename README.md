# Cross-dataset nanoparticle segmentation in electron microscopy

**Shanza Nusrat — Generative Design in Materials Science, University of Central Florida (November 2026)**

A reproducible microscopy data pipeline and compact U-Net binary segmentation study comparing whole-image resizing with overlapping patch inference on external HRTEM images. The project evaluates pixel masks, not validated particle counts or size distributions.

## Quick start

Install Git, Just and Podman. On macOS, initialize a Podman machine if none exists (`podman machine init`) and start it if stopped (`podman machine start`). Check `podman info` and `just --version`. Linux users need a working Podman installation, not necessarily a virtual machine. Internet access and substantial free disk space are required. The complete raw datasets occupy approximately 29 GB in the tested environment; additional space is needed for the container, downloads and generated outputs. CPU execution is supported; no GPU is required.

```sh
git clone https://github.com/shanzanusrat11-arch/tem-segmentation-project.git
cd tem-segmentation-project
just
```

The intended submission entry point is `just`: it builds the container, downloads datasets, audits HRTEM, builds SQLite, exports and validates EMPS tensors, trains a fresh model (three epochs by default), evaluates it and compiles `report.pdf`. The first run may take substantially longer than subsequent runs. Run sequentially from the repository root. The complete default pipeline, both report modes and training-data change propagation have been tested successfully on Apple Silicon. The independent clean-clone test passed using cached raw datasets and container layers on Apple Silicon. The repository must contain the archived report inputs listed below before submission.

## Commands

| Command | Purpose |
|---|---|
| `just --list` | List available recipes |
| `just build` | Build CPU container |
| `just` | Full live pipeline; defaults to three epochs if TEM_EPOCHS is unset |
| `TEM_EPOCHS=10 just` | Full live pipeline with ten epochs |
| `just full` | Full live pipeline with 100 epochs on CPU; potentially slow |
| `just pipeline` | Download, audit, build database and export tensors only |
| `just check` | Validate existing tensors and database; requires built image |
| `just hrtem` | Download and audit all 407 HRTEM pairs |
| `just report` | Compile existing live outputs to report.pdf; no training |
| `just reproduce` | Compile archived results to report-archived.pdf; no training or HRTEM inference |

`just full` does not recreate the historical CUDA checkpoint exactly. Both report modes include archived HRTEM findings, clearly distinguished from the selected EMPS run. See [MODEL_REPORT_README.md](MODEL_REPORT_README.md) for output paths and verification.

## Datasets

| Dataset | Records | Role |
|---|---:|---|
| [EMPS](https://github.com/by256/emps) | 465 | 292 fitting, 74 validation, 99 held-out test |
| [HRTEM](https://doi.org/10.7941/D1SP93) | 407 | 9 pilot, 398 non-pilot evaluation |
| [Co3O4](https://zenodo.org/records/14927582) | 256 | ETL only |
| Total | 1128 | Unified SQLite metadata |

EMPS contains TEM and SEM images and instance masks; instance IDs are collapsed to binary foreground. HRTEM contains DM3 images and PNG masks (40 Ag, 356 Au, 11 CdSe); source folder hierarchy is retained. Sources: [download portal](https://portal.nersc.gov/project/m3795/hrtem-generalization/) and [source code](https://github.com/ScottLabUCB/HRTEM-Generalization). Co3O4 contains HDF5 image and label arrays. No Co3O4 model performance is claimed. Consult the original repositories for data licenses and attribution.

## Pipeline and repository layout

```text
Justfile -> Containerfile -> Makefile -> scripts/download_*.py
 -> scripts/check_hrtem.py -> scripts/create_database.py
 -> src/tensors.py -> src/check_tensors.py -> src/train_report.py
 -> artifacts/results.json + figures -> report.typ -> report.pdf
```

- `Data/Raw/`: downloaded data (not tracked).
- `Data/Metadata/`: source metadata.
- `Data/Database/microscopy.db`: generated SQLite database with unified `images` table, including paths, dimensions, formats, label type, material and available acquisition metadata.
- `scripts/`: acquisition, audit and database creation; lowercase names are intentional.
- `data/inputs/`: generated train/eval safetensors and manifest.
- `src/`: tensor generation, validation and training.
- `artifacts/`: generated live outputs.
- `experiments/`: preserved research results, checkpoints, inference code, provenance and figures.
- `report.typ`: live/archive Typst report source.

The database builder uses managed connections and atomic replacement; repeated builds produced identical database bytes in validation. A deliberate failure preserved the existing database. All 407 HRTEM pairs were recovered and audited. The cause of the earlier incomplete download was not established.

EMPS images are resized to 256 x 256 by bilinear interpolation, masks by nearest neighbor. Arrays are uint8 with shape N x 1 x 256 x 256; images are normalized by 255 during training. The supplied split is retained when derived filename families and exact grayscale pixel duplicates do not cross splits; otherwise a seeded group split is used. Five folds are assigned within development data (seed 42); fold zero is validation, not a five-model cross-validation experiment. Derived groups are not proof of acquisition independence. Tensor content was reproduced exactly, although serialized file hashes differed.

## Model and results

Compact U-Net: two encoder stages (8, 16 channels), 32-channel bottleneck, average pooling, nearest-neighbor upsampling, skip concatenation, two padded 3 x 3 convolutions with ReLU per block, final 1 x 1 logits. Adam (learning rate 0.001), batch size 8, BCE plus soft Dice loss. Select checkpoint by validation loss and threshold by validation Dice. No augmentation in the archived experiment.

| EMPS test method (99 images) | Mean Dice | Mean IoU |
|---|---:|---:|
| All-background control | 0 | 0 |
| Otsu (bright foreground) | 0.2979 | 0.2338 |
| Archived 30-epoch U-Net | 0.6173 | 0.4746 |
| Archived 100-epoch CUDA U-Net | 0.7433 | 0.6299 |
| Example live 3-epoch CPU run | 0.5771 | 0.4822 |

Live ground-truth identity control gives 1/1; it is an oracle metric check, not a deployable predictor. It was not recorded in the archived run. Epoch/device effects are confounded; the 30/100-epoch comparison is descriptive.

### External HRTEM evaluation

Frozen 100-epoch checkpoint; nine labeled pilot images (three per material) selected 256-pixel patches, stride 128, Hann-weighted probability stitching and threshold 0.5. The remaining 398 images (353 Au, 37 Ag, 8 CdSe) were evaluated without weight updates. Full-image and patch masks were compared on a common 256 x 256 grid; native patch metrics were also recorded.

| Mean Dice aggregation | Full image | Patch (common grid) |
|---|---:|---:|
| Image-weighted | 0.1795 | 0.0892 |
| Material-balanced | 0.0711 | 0.1431 |
| Folder-group-balanced | 0.1684 | 0.1072 |

Native patch mean Dice: 0.0889. Patches improved 255/398 images, full image improved 138, and five tied. Mean reference foreground was 4.75%, compared with 0.66% full-image and 42.88% patch predictions. Mean inference time was 0.0302 s versus 10.7843 s per image on the tested CPU. The paired image-weighted difference (patch minus full) was -0.0903, with 95% folder-bootstrap interval [-0.2854, 0.0563]; group-balanced difference -0.0612, interval [-0.2290, 0.0706]. Both intervals cross zero; superiority and equivalence are not established. Eleven folder groups are proxies for independence. Pilot labels informed configuration selection; this is frozen-weight transfer, not wholly label-free pipeline selection.

## Reproducibility and limitations

The CPU container pins direct Python dependencies and Typst 0.13.1; transitive dependencies and base image digest are not fully locked. Apple Silicon end-to-end pipeline, training-data change propagation and independent clean-clone tests passed. Fresh dataset downloads, uncached container installation and x86-64 execution remain to be independently verified. Dataset availability, disk space and runtime depend on the environment. Raw data and generated live outputs are excluded from Git; archived report dependencies must be retained. Do not confuse successful archived compilation with rerunning the scientific experiments. The external study reveals substantial domain shift and aggregation-sensitive conclusions; future work should investigate scale-aware preprocessing, domain adaptation, stronger baselines and instance-level validation.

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

## References

- Ronneberger et al., U-Net (2015), https://doi.org/10.1007/978-3-319-24574-4_28
- Yildirim and Cole, Bayesian Particle Instance Segmentation (2021), https://doi.org/10.1021/acs.jcim.0c01455
- Sytwu et al., HRTEM generalization (2024), https://doi.org/10.1093/micmic/ozae001
- Dataset sources linked above; full bibliography in `report.typ`.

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
