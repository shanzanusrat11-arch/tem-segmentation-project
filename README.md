# Cross-dataset nanoparticle segmentation in electron microscopy

**Shanza Nusrat — Generative Design in Materials Science, University of Central Florida (December 2026)**

A reproducible microscopy data pipeline and comparative machine-learning study of nanoparticle segmentation across EMPS, HRTEM and Co3O4 datasets. The research investigates cross-dataset generalization, overlapping patch inference, domain adaptation and multi-domain fine-tuning. The project evaluates binary pixel masks, not validated particle counts or size distributions.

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
| [Co3O4](https://zenodo.org/records/14927582) | 256 | Multi-domain training, validation and testing |
| Total | 1128 | Unified SQLite metadata |

EMPS contains TEM and SEM images and instance masks; instance IDs are collapsed to binary foreground. HRTEM contains DM3 images and PNG masks (40 Ag, 356 Au, 11 CdSe); source folder hierarchy is retained. Sources: [download portal](https://portal.nersc.gov/project/m3795/hrtem-generalization/) and [source code](https://github.com/ScottLabUCB/HRTEM-Generalization). Co3O4 contains HDF5 image and label arrays. Co3O4 segmentation is evaluated in the multi-domain experiment. Consult the original repositories for data licenses and attribution.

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

## Phase I: Original U-Net model and results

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


## Phase II: Multi-domain segmentation

### Research objective

Determine whether exposure to diverse microscopy datasets
improves segmentation generalization relative to an original
EMPS-trained model and an EMPS-only fine-tuning control.

### Dataset partitioning

| Dataset | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| EMPS | 292 | 74 | 99 | 465 |
| HRTEM | 277 | 68 | 62 | 407 |
| Co3O4 | 128 | 64 | 64 | 256 |
| Total | 697 | 206 | 225 | 1128 |

HRTEM source folders are kept together during partitioning.
Co3O4 patches are grouped into four inferred parent-image
groups to reduce spatial leakage. These groups are proxies
for independence, not confirmed independent acquisitions.

### Experimental models

| Model | Description |
|---|---|
| A | Original EMPS-trained U-Net |
| B | EMPS-only fine-tuned U-Net |
| C | Multi-domain fine-tuned U-Net |

Models B and C start from the same archived Model A checkpoint.

Both use Adam with learning rate 0.0001, BCE plus soft Dice
loss, seed 42, batch size 12 and 128 optimization updates
per epoch. Training was extended to 100 epochs.

Model C uses balanced sampling across the three datasets.
Model B provides an EMPS-only optimization control.

The comparison matches optimization updates, not individual
EMPS sample exposures.

Checkpoints are selected using validation macro Dice.

### Held-out evaluation

All four models are evaluated on the same 225 test records
using 256 x 256 patches, stride 128, Hann-weighted probability
stitching and a fixed segmentation threshold of 0.5.

| Model | Macro Dice | Macro IoU |
|---|---:|---:|
| All-background control | 0.0000 | 0.0000 |
| Otsu thresholding | 0.1978 | 0.1338 |
| A | 0.4210 | 0.3197 |
| B | 0.4563 | 0.3524 |
| C | 0.5497 | 0.4395 |
| D | 0.9176 | 0.8631 |
| Ground-truth identity | 1.0000 | 1.0000 |

Macro scores give equal weight to the three datasets after
calculating record-level mean scores within each dataset.

Model C improves macro Dice by 30.56% and macro IoU by
37.45% relative to Model A.

Relative to Model B, Model C improves macro Dice by 20.46%
and macro IoU by 24.69%.

These are archived observed results, not automatically
updated README values or claims of statistical significance.

The ground-truth identity control is a metric sanity check,
not an independent predictive model.

### Dataset-specific Dice

| Dataset | Model A | Model B | Model C | Model D |
|---|---:|---:|---:|---:|
| EMPS | 0.7433 | 0.7658 | 0.7476 | 0.8664 |
| HRTEM | 0.1066 | 0.1417 | 0.2115 | 0.9325 |
| Co3O4 | 0.4131 | 0.4615 | 0.6899 | 0.9539 |

Multi-domain training improves the observed cross-domain
performance but does not outperform EMPS-only fine-tuning
on every dataset.

### Statistical analysis

The analysis includes:

- Image-level Dice, IoU, precision and recall.
- Pooled confusion matrices.
- Foreground prediction bias.
- Paired model comparisons.
- Group-balanced performance sensitivity.
- EMPS paired group-bootstrap intervals using 20,000
  resamples and seed 42.
- Training convergence and inference runtime.
- Qualitative segmentation and pixel-level error maps.

HRTEM contains only two held-out folder groups, while
Co3O4 contains one inferred held-out parent group.
Consequently, reliable independent-group confidence
intervals are not claimed for these datasets.

The experiments use a single training seed. Previously
examined datasets are not equivalent to a new blinded
external laboratory test set.

## Modular software architecture

| Module | Responsibility |
|---|---|
| src/unet_model.py | U-Net architecture |
| src/losses.py | BCE plus soft Dice objective |
| src/segmentation_metrics.py | Segmentation metrics |
| src/segmentation_inference.py | Probability prediction |
| src/train_report.py | Live training orchestration |
| src/multidomain_data.py | Multi-domain data loading |
| src/multidomain_sampler.py | Balanced patch sampling |
| src/emps_control_sampler.py | EMPS-only control sampling |
| src/multidomain_validation.py | Validation evaluation |
| src/train_multidomain.py | Multi-domain optimization |
| src/multidomain_resume.py | Training-state management |
| src/extend_training_epochs.py | Training continuation |
| src/evaluate_multidomain.py | Held-out evaluation |
| analysis/build_report_data.py | Unified report data |
| report_sections/dynamic_results.typ | Dynamic Typst tables |

The extracted U-Net modules were tested for exact numerical
equivalence to the original architecture, loss, metrics
and inference functions using identical inputs and weights.

The original 29,617-parameter architecture and archived
checkpoint compatibility were preserved.

Legacy architecture definitions remain available for the
historical AST-based evaluation workflow.

## Dynamic scientific report

The updated report workflow is:

```text
Archived experimental JSON results
    -> analysis/build_report_data.py
    -> artifacts/report_data.json
    -> report_sections/dynamic_results.typ
    -> report.typ
    -> report.pdf
```

The report generator calculates model rankings, relative
performance changes and a data-dependent conclusion.

Undefined precision and recall are preserved as missing
values rather than replaced with misleading zeros.

An isolated synthetic responsiveness test confirmed that
changing input metrics changes the reported model ranking,
performance direction and conclusion without editing the
Typst rendering module.

The authentic experimental JSON files remained unchanged.

Synthetic test results are software verification fixtures,
not scientific findings, and are excluded from submission.

### Multi-domain research artifacts

The directory `experiments/multidomain_finetuning/`
contains the dataset manifest, sampling configuration,
preprocessing configuration, training histories,
selected checkpoints, evaluation results, statistical
analysis and 20 additional scientific figures.

The default CPU workflow regenerates live EMPS results
and combines them with preserved multi-domain research
artifacts. It does not retrain all historical GPU models.

## DINOv2 research extension

A frozen pretrained DINOv2 ViT-S/14 encoder with a
trainable convolutional segmentation decoder was trained as Model D.

The encoder has 22,056,576 frozen parameters and the
decoder has 539,873 trainable parameters.

The additional model uses the same multi-domain
partitioning and validation-based checkpoint selection.

Model D completed 100 epochs; epoch 85 was selected by validation macro Dice (0.9101). Held-out macro Dice and IoU were 0.9176 and 0.8631. Relative to C, Dice increased by 66.94% and IoU by 96.39%. Dice improved on 198 of 225 records. The EMPS paired Dice difference was +0.1188 (exploratory 95% bootstrap interval 0.0798 to 0.1618). Both HRTEM groups improved; Co3O4 has only one test parent group. Architecture and capacity differ, so pretraining alone cannot be credited with the improvement.

The archived DINOv2 artifacts are under `experiments/dinov2_segmentation/`. The original encoder source commit is `7764ea0f912e53c92e82eb78a2a1631e92725fc8`; upstream licenses are retained. GPU training and evaluation use `gpu_dinov2_training.slurm` and `gpu_dinov2_evaluation.slurm` on Newton. These jobs require the GPU environment and prepared datasets; they are not rerun by the default CPU workflow. All four checkpoints and pretrained weights were verified after transfer. All 225 test identities and recorded confusion metrics were cross-checked, and nine saved DINOv2 examples were verified at native resolution. The analysis now covers all six paired comparisons and 63 saved masks across nine examples.


## Reproducibility and limitations

The CPU container pins direct Python dependencies and Typst 0.13.1; transitive dependencies and base image digest are not fully locked. Historical Apple Silicon end-to-end pipeline, training-data change propagation and independent clean-clone tests passed before the multi-domain extension. The updated workflow requires a new end-to-end verification. Fresh dataset downloads, uncached container installation and x86-64 execution remain to be independently verified. Dataset availability, disk space and runtime depend on the environment. Raw data and generated live outputs are excluded from Git; archived report dependencies must be retained. Do not confuse successful archived compilation with rerunning the scientific experiments. The external study reveals substantial domain shift and aggregation-sensitive conclusions; future work should investigate scale-aware preprocessing, domain adaptation, stronger baselines and instance-level validation.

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

## Final integrated workflow verification

The final revision integrates Phase I and Phase II statistical
analysis, figure generation, and dynamic Typst reporting into
the default `just` workflow.

### Dynamic reporting

- `analysis/build_phase1_report_data.py` generates
  `artifacts/phase1_report_data.json` from archived CPU and GPU
  results, pilot experiments, HRTEM evaluation statistics,
  uncertainty estimates, and runtime measurements.
- `analysis/build_report_data.py` generates
  `artifacts/report_data.json` from Phase II evaluation,
  training, and statistical analysis artifacts.
- `report.typ` consumes these machine-readable results to
  generate numerical tables, performance comparisons,
  data-dependent interpretations, and the conclusion.
- The original 30-epoch CPU results are preserved in
  `experiments/cpu_30_epochs_checkpoint/artifacts/results.json`.
  This directory contains historical metrics, not model weights.

### Verified execution

The updated workflow was tested on December 7, 2026,
using Apple Silicon and Podman with cached datasets.

| Command | Runtime | Exit status |
|---|---:|---:|
| `just` | 4 min 02.70 sec | 0 |
| `just reproduce` | 1 min 49.21 sec | 0 |

Both commands regenerated the statistical analysis, figures,
dynamic reporting JSON files, and their respective PDF reports.

All 24 archived model checkpoint and pretrained weight files
passed SHA-256 integrity checks before and after reproduction.

A synthetic reporting-layer test also verified successful
Typst compilation with modified reporting JSON inputs.
The authentic JSON was subsequently restored and its original
SHA-256 checksum verified. Synthetic results are not included
in the scientific submission.

### Reproducibility scope

The default workflow performs live CPU-based EMPS training
and regenerates Phase I and Phase II analysis from archived
evaluation artifacts. It does not retrain every historical
GPU model or rerun all historical inference experiments.

Historical GPU training and evaluation scripts, model
checkpoints, configurations, and evaluation artifacts are
provided separately.

The archived reproduction workflow reconstructs the archived
EMPS prediction examples and regenerates the research report.

Fresh uncached dataset retrieval, complete historical GPU
retraining, and cross-platform reproducibility were not
verified during this final test.

Regenerated figures may differ at the byte level because of
rendering metadata and plotting environment differences.


## Reproducible Final Presentation

The final in-person presentation is implemented using
Typst 0.13.1 with a modular presentation theme.

### Generate the presentation

```bash
just presentation
```

This command regenerates the reporting JSON files and
compiles the presentation using existing scientific figures.

To regenerate the scientific analysis and figures first:

```bash
just analyze
just presentation
```

### Presentation files

- `presentation/slides.typ`: scientific presentation source.
- `presentation/theme.typ`: reusable presentation theme.
- `presentation/slides.pdf`: compiled final presentation.

### Reproducibility

- Containerized computational environment using Podman.
- Dynamically loaded experimental metrics.
- Dynamically generated numerical conclusions.
- Scientific figures derived from experimental analysis.
- Modular Python and Typst implementation.
- No additional model training required when the necessary
  analysis outputs are available.

The presentation build and dynamic numerical updates were
verified in the existing containerized environment.
