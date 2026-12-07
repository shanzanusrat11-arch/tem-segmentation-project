
#import "report_sections/dynamic_results.typ": *
#let md = json("artifacts/report_data.json")
#let p1 = json("artifacts/phase1_report_data.json")

#set page(paper: "a4", margin: (x: 19mm, y: 19mm), numbering: "1")
#set text(size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.75em)
#set heading(numbering: "1.")
#set table(inset: 5pt, stroke: 0.4pt + luma(190))
#show figure.caption: set text(size: 9pt)
#set figure(gap: 7pt)
#let archive = sys.inputs.at("mode", default: "live") == "archive"
#let gpu = "experiments/gpu_100_epochs_checkpoint/artifacts/"
#let base = if archive { gpu } else { "artifacts/" }
#let r = json(base + "results.json")
#let g = json(gpu + "results.json")
#let analysis = "experiments/hrtem_combined_evaluation/analysis/"
#let figs = analysis + "hrtem_figures/"
#let s = p1.hrtem
#let u = p1.uncertainty
#let q = "experiments/hrtem_final_evaluation/analysis/final_report_segmentations/"
#let f(x) = str(calc.round(x, digits: 4))
#let m = s.overall.methods

#let preferred(full, patch) = {
  if full > patch {
    "full-image inference"
  } else if patch > full {
    "patch inference"
  } else {
    "neither method (tie)"
  }
}

#let bias(predicted, reference) = {
  if predicted > reference {
    "overprediction"
  } else if predicted < reference {
    "underprediction"
  } else {
    "equal mean foreground coverage"
  }
}
#let avg(method, metric) = f(m.at(method).metrics.at(metric).mean)
#let plot(name, cap, w: 68%) = figure(image(figs + name + ".png", width: w), caption: cap)
#let label-method(k) = (unet: "U-Net", negative_all_background: "All-background control", classical_otsu_comparator: "Otsu thresholding", positive_ground_truth_identity: "Ground-truth identity (oracle)").at(k, default: k.replace("_", " "))
#align(center)[
  #v(3mm)
  #text(20pt, weight: "bold")[Cross-Dataset Generalization and #linebreak() Multi-Domain Learning for Nanoparticle #linebreak() Segmentation in Transmission Electron Microscopy]
  #v(5mm)
  #text(15pt)[A Comparative Study of Inference Strategies and Multi-Domain Training]
  #v(4mm)
  #text(14pt, weight: "bold")[Shanza Nusrat]
  #linebreak()
  Ph.D. student, Materials Science and Engineering
  #linebreak()
  #text(12pt)[Generative Design in Materials Science]
  #linebreak()
  University of Central Florida
  #v(5mm)
  December 2026
  #v(3mm)
  #text(fill: rgb("38566d"), weight: "bold")[#(if archive [Archived research edition] else [Live pipeline edition])]
]
#v(4mm)
#heading(numbering: none, level: 1)[Abstract]

Automated nanoparticle segmentation in transmission electron
microscopy (TEM) supports quantitative materials characterization,
but changes in imaging conditions and materials can limit model
generalization. This study investigates cross-dataset transfer
and multi-domain learning using EMPS, HRTEM and Co₃O₄ datasets.
Phase I evaluates a compact U-Net trained on EMPS using
full-image and overlapping patch-based inference on 398
non-pilot HRTEM images. Phase II compares the original U-Net,
an EMPS-only fine-tuning control, a multi-domain fine-tuned
U-Net and a frozen pretrained DINOv2 encoder with a trainable CNN decoder using group-aware training, validation and test partitions.
The comparative evaluation contains #md.test_records held-out
records across three microscopy domains.
On the common grid, whole-image and overlapping patch inference achieved mean Dice of #avg("full_image", "dice") and #avg("patch_common", "dice"), respectively. Across the three domains, the highest observed held-out macro Dice was #fmt(md.ranking.macro_dice.score), achieved by Model #((md.ranking.macro_dice.models).join(", ")). Independent laboratory validation remains necessary.
The computational workflow integrates modular Python components,
machine-readable experimental results and a dynamically generated
Typst report.

*Keywords:* TEM, nanoparticles, semantic segmentation, U-Net, DINOv2, domain shift, patch inference, reproducibility.
#v(5mm)
= Introduction and motivation
TEM provides information about nanoparticle morphology, spatial distribution and microstructure. Quantitative analysis often requires delineating particles from the supporting film and other background features. Manual annotation is labor-intensive, while intensity thresholding may be unreliable when particle contrast varies with imaging conditions, thickness or material. A binary segmentation model predicts foreground membership at each pixel and can provide an intermediate representation for later particle analysis. This work evaluates masks rather than claiming validated particle counts, size distributions or physical measurements.

A central challenge is transfer across datasets. High-resolution images can contain lattice fringes, heterogeneous backgrounds and particles spanning very different fractions of the field of view. Resizing an entire image to a fixed network input may remove fine detail. Patch inference preserves local sampling but removes global context and changes the distribution of structures seen by the network. These competing effects motivate a controlled comparison using identical trained weights and a common evaluation grid.
= Background and research objectives
Otsu thresholding selects an intensity threshold by maximizing between-class variance [1]. It provides a simple non-learned comparator but does not guarantee correct particle polarity or separation in textured images. Fully convolutional segmentation networks instead learn spatial features from annotated examples. U-Net combines a contracting encoder with an expanding decoder and skip connections, supporting localization as well as contextual representation [2]. Adam provides adaptive gradient-based optimization [3]. Dice overlap is useful for sparse foreground tasks, where pixel accuracy alone can be misleading [4].

Yildirim and Cole [5] introduced EMPS alongside a Bayesian particle-instance segmentation approach. Their work connects segmentation to quantitative particle measurements and uses predictive uncertainty to screen false positives. The present binary-mask task is narrower: it does not recover individual particle identities or reproduce their instance-level benchmark.

Sytwu and colleagues [8] examined generalization across HRTEM acquisition and sample parameters. Their findings identify preprocessing, magnification and electron dosage as important influences on transfer. Their dataset includes variation in particle size, material and substrate [6]. Here, the question is different: whether an EMPS-trained model can transfer without weight updates, and whether preserving local sampling through overlapping windows helps. The source study's preprocessing is not reproduced in this project.

The cobalt oxide dataset [7] provides an additional example of microscopy data organized for quantitative analysis, and is used for multi-domain training and evaluation in Phase II. The contrast between instance analysis, acquisition-aware training and the present frozen binary model motivates evaluating both false-positive and false-negative behavior rather than relying on a single overlap score.

The project asks whether a compact U-Net can outperform simple controls on EMPS, whether its learned representation transfers to HRTEM, whether patch inference improves transfer, and how the conclusion depends on material, acquisition group, foreground bias and averaging convention. The research is a supervised segmentation and inference study, not a generative image synthesis experiment. The Phase I comparison is paired because both inference methods process the same HRTEM images. Phase II asks whether balanced multi-domain fine-tuning improves held-out overlap relative to continued EMPS-only optimization. The hypothesis is that exposure to diverse contrast and morphology distributions improves transfer, without assuming improvement in every domain.
= Datasets and data engineering
#table(columns: (1.2fr, 0.7fr, 2.5fr), table.header([Dataset], [Records], [Role]), [EMPS [5]], [465], [366 development; 99 held-out test], [HRTEM [6]], [407], [9 pilot; 398 non-pilot evaluation], [Co₃O₄ [7]], [256], [Phase II multi-domain training and evaluation], [Total], [1128], [Unified microscopy metadata])
EMPS contains electron microscopy images (including TEM and SEM) and instance segmentation maps [5]. Instance identifiers are collapsed to binary foreground, so the task does not distinguish touching particles. HRTEM provides DM3 images, PNG binary masks and metadata including material, nominal size, support, instrument, dosage and pixel scale where available. Co₃O₄ is stored in HDF5 arrays. It was initially integrated for ETL coverage and subsequently included in Phase II training, validation and held-out evaluation.

== Extraction, transformation and loading
The Python download scripts retrieve the source datasets. The SQLite database records image identifiers, source dataset, paths, dimensions, formats, label types, materials and available acquisition metadata. The refactored database builder uses managed connections and a temporary output database before replacement. Independent reconstructions produced identical database bytes; a deliberate input failure preserved the existing database. The database contains 1128 records after recovery of 54 previously missing HRTEM images. The cause of the earlier incomplete download was not established.

#align(center)[#block(fill: luma(242), inset: 10pt, radius: 3pt)[Justfile → Containerfile → Makefile → download and audit → SQLite → tensors → training → results and figures → Typst → PDF]]

== Preprocessing and split safeguards
EMPS images are converted to grayscale and resized to 256 × 256 with bilinear interpolation. Instance masks are binarized and resized by nearest-neighbor interpolation. Images and masks are stored as uint8 arrays with shape N × 1 × 256 × 256; images are divided by 255 for training. The supplied EMPS train/test split was retained after checking for exact grayscale pixel duplicates and derived filename-family overlap. Five group-aware folds were assigned within the development set using seed 42. Fold zero supplies 74 validation images and the remaining folds supply 292 fitting images. These are not five independently trained cross-validation models. Filename families are heuristic proxies, not documented acquisition groups. Regenerated tensor arrays, folds and manifest were identical in content, although serialized tensor hashes differed.
= Model and training methodology
== Compact U-Net architecture
The compact U-Net contains 29,617 trainable parameters. Each block contains two padded 3 × 3 convolutions with ReLU activation. Average pooling reduces spatial dimensions by two; nearest-neighbor upsampling and concatenation with encoder features restore spatial detail. A final 1 × 1 convolution produces one logit per pixel. Sigmoid converts logits into foreground probabilities.
#let node(body, color) = block(width: 100%, fill: color, radius: 4pt, inset: 6pt, stroke: 0.5pt + luma(170), align(center, body))
#figure(grid(columns: (1fr, 0.65fr, 1fr), gutter: 4pt, align: center + horizon,
  node([Input: 256 × 256 × 1], rgb("eaf0f5")), [], node([Output: 256 × 256 × 1 logits], rgb("e9f3eb")),
  [↓], [], [↑ 1 × 1 conv],
  node([Encoder 1\ 256 × 256 × 8], rgb("eaf0f5")), [skip →], node([Decoder 1\ 256 × 256 × 8], rgb("e9f3eb")),
  [↓ average pool], [], [↑ upsample + concat],
  node([Encoder 2\ 128 × 128 × 16], rgb("eaf0f5")), [skip →], node([Decoder 2\ 128 × 128 × 16], rgb("e9f3eb")),
  [↓ average pool], [], [↑ upsample + concat],
  [], node([Bottleneck\ 64 × 64 × 32], rgb("f5eee3")), [],
), caption: [Compact U-Net architecture. Each encoder, bottleneck and decoder block uses two padded 3 × 3 convolutions with ReLU. Skip features are concatenated with nearest-neighbor upsampled features; sigmoid converts the output logits to probabilities. Dimensions are height × width × channels.])


== Optimization and model selection
The objective combines binary cross-entropy with soft Dice loss. For a target mask $y$ and sigmoid probability $p$, the loss is
$ L = L_"BCE" + 1 - "mean"((2 sum_i p_i y_i + 1)/(sum_i p_i + sum_i y_i + 1)). $
The mean in the Dice term is over images in a batch. Smoothing of one stabilizes the soft overlap calculation. Adam uses learning rate 0.001 and batch size 8. No augmentation is used in the archived experiment. The checkpoint is selected by minimum validation loss; the probability threshold is chosen by maximum validation Dice over 0.30 to 0.60 in increments of 0.02, with ties favoring proximity to 0.50. The test set is not used for within-run checkpoint or threshold selection. The earlier 30-epoch and later 100-epoch experiments share the same test set, so their comparison is not an independent confirmation of a training-duration effect.

The archived GPU run used 100 epochs and selected epoch #g.best_epoch with threshold #g.prediction_threshold. The current report's selected run uses #r.epochs epochs on #r.device, with #r.fit_records fitting, #r.validation_records validation and #r.held_out_test_records test records. Its selected epoch is #r.best_epoch and threshold is #r.prediction_threshold.
= Evaluation metrics and controls
Let TP, FP and FN denote true-positive, false-positive and false-negative pixel counts. The primary metrics are
$ "Dice" = (2 "TP")/(2 "TP" + "FP" + "FN"), quad "IoU" = "TP"/("TP" + "FP" + "FN"). $
$ "Precision" = "TP"/("TP" + "FP"), quad "Recall" = "TP"/("TP" + "FN"). $
Metrics are computed per image and averaged, rather than pooling all pixels across images. EMPS overlap metrics assign one when both masks are empty. In the HRTEM held-out comparison, reference masks are nonempty; precision is undefined for empty predictions and excluded from its mean. Empty prediction counts are reported separately. The all-background predictor is a negative control. Fixed bright-foreground Otsu is a classical comparator, not an assured positive control. The ground-truth identity oracle in the live pipeline checks the metric implementation by comparing each reference with itself; it is not a practical predictor. The original archived run did not record this oracle result.
= Phase I: EMPS segmentation results
== Archived optimization comparison
#table(columns: (2fr, 1fr, 1fr), table.header([Run], [Dice], [IoU]), [#p1.cpu_training.epochs epochs, CPU], [#f(p1.cpu.unet.dice)], [#f(p1.cpu.unet.iou)], [100 epochs, GPU], [#f(g.test_metrics.unet.dice)], [#f(g.test_metrics.unet.iou)], [Otsu], [#f(p1.gpu.classical_otsu_comparator.dice)], [#f(p1.gpu.classical_otsu_comparator.iou)])
The 100-epoch archived model has a relative Dice change of approximately #(calc.round(p1.derived.gpu_cpu_dice_improvement_percent, digits: 1))% compared with the earlier 30-epoch run and achieves about #(calc.round(p1.derived.gpu_otsu_dice_ratio, digits: 2)) times the Otsu Dice. This is a descriptive comparison, not a controlled ablation: device and training duration differ. The optimized model still exhibits boundary and interior errors and may merge neighboring particles. These results motivate the more demanding external evaluation.
= Phase I: HRTEM transfer methodology
All Phase I HRTEM transfer results use the frozen 100-epoch GPU checkpoint (epoch 97, threshold 0.50). No HRTEM images were used to update model weights. Each DM3 image is read as a finite two-dimensional array, globally min-max normalized and quantized to uint8. The corresponding PNG mask is binary. The two inference strategies use the same normalized source image and network.

*Full-image inference:* resize the complete image to 256 × 256 using bilinear interpolation, predict probabilities, and threshold at 0.50. Resize the reference mask by nearest-neighbor interpolation to the same grid.

*Patch inference:* extract 256 × 256 windows with stride 128 (50% overlap), including the final boundary window. For images smaller than a window, edge padding is used. Predict probabilities in batches of eight. Blend overlapping predictions with a separable Hann window floored at 0.001, dividing the accumulated weighted probabilities by the accumulated weights. Threshold only after stitching and crop any padding. Native-grid scores compare the resulting mask with the original reference; common-grid scores resize the binary prediction and reference to 256 × 256 by nearest-neighbor interpolation. The common grid enables a paired comparison but may obscure fine-scale errors.

== Pilot configuration selection
Nine images (three each of Au, Ag and CdSe) were used to compare inference configurations. The 512-pixel configurations resize patches to the model input and upsample probabilities back to the extraction grid. Multiscale inference averages the two stitched probability maps before thresholding. The table reports archived common-grid pilot Dice; the highest mean determined the universal configuration used for non-pilot evaluation.
#table(
  columns: (2.5fr, 1fr, 1fr, 1fr, 1fr),
  table.header([Configuration], [Au], [Ag], [CdSe], [Mean]),
  ..p1.pilot.map(row => (
    row.configuration,
    f(row.by_material.Au.dice),
    f(row.by_material.Ag.dice),
    f(row.by_material.CdSe.dice),
    if row.dice == p1.best_pilot.dice {
      strong(f(row.dice))
    } else {
      f(row.dice)
    },
  )).flatten(),
)
The selected 256-pixel overlapping configuration is not optimal for every pilot material. Pilot labels informed inference selection, so the experiment is weight-frozen transfer rather than completely untuned zero-shot evaluation. No material-specific routing was used.

== Non-pilot evaluation population
The final population comprises #s.held_out_images images: #s.material_counts.Au Au, #s.material_counts.Ag Ag and #s.material_counts.CdSe CdSe. Of these, 65 belong to folder groups represented in the pilot and 333 belong to other groups (all Au). There are #p1.derived.groups_total folder-based acquisition proxies. The original 344-image evaluation was supplemented with 54 recovered Au images; the combined analysis preserves both source results. Pilot images are excluded. The grouping does not establish independent physical specimens.
= Phase I: HRTEM transfer results
#table(columns: (2fr, 1fr, 1fr, 1fr), table.header([Metric], [Full common], [Patch common], [Patch native]), [Mean Dice], [#avg("full_image", "dice")], [#avg("patch_common", "dice")], [#avg("patch_native", "dice")], [Mean IoU], [#avg("full_image", "iou")], [#avg("patch_common", "iou")], [#avg("patch_native", "iou")], [Median Dice], [#f(m.full_image.metrics.dice.median)], [#f(m.patch_common.metrics.dice.median)], [#f(m.patch_native.metrics.dice.median)], [Mean precision], [#avg("full_image", "precision")], [#avg("patch_common", "precision")], [#avg("patch_native", "precision")], [Mean recall], [#avg("full_image", "recall")], [#avg("patch_common", "recall")], [#avg("patch_native", "recall")], [Empty predictions], [#m.full_image.empty_predictions], [#m.patch_common.empty_predictions], [#m.patch_native.empty_predictions])
#plot("01_overall", [Image-weighted mean Dice, IoU and recall for all #s.held_out_images non-pilot images on the common grid.])
The common-grid mean Dice values are #avg("full_image", "dice") and #avg("patch_common", "dice") for full-image and patch inference, respectively. The median and recall values in the table provide complementary measures of performance. The absolute difference between native and common-grid
patch mean Dice is
#f(calc.abs(
  m.patch_native.metrics.dice.mean -
  m.patch_common.metrics.dice.mean
)).
This does not establish equivalence at individual-pixel or particle
level. The archived EMPS model provides an in-domain reference
Dice of #f(g.test_metrics.unet.dice).
#plot("04_paired_dice", [Paired common-grid Dice for each image. The diagonal represents equal performance.])
Patch inference wins on #s.overall.paired_dice.patch_wins images, full-image inference wins on #s.overall.paired_dice.full_wins and #s.overall.paired_dice.ties are tied. The median paired difference is #f(s.overall.paired_dice.patch_minus_full.median), while its mean is #f(s.overall.paired_dice.patch_minus_full.mean). These statistics distinguish the typical paired difference from the image-weighted average effect.
== Material and acquisition dependence
#table(columns: (1fr, 1fr, 1fr, 1fr), table.header([Material], [Images], [Full Dice], [Patch Dice]), ..("Au", "Ag", "CdSe").map(k => (k, str(s.material_counts.at(k)), f(s.by_material.at(k).methods.full_image.metrics.dice.mean), f(s.by_material.at(k).methods.patch_common.metrics.dice.mean))).flatten())
Au accounts for #(calc.round(p1.derived.au_percentage, digits: 1))% of the evaluation images. The method with higher mean Dice for Au is
#preferred(
  s.by_material.Au.methods.full_image.metrics.dice.mean,
  s.by_material.Au.methods.patch_common.metrics.dice.mean
); for Ag, it is
#preferred(
  s.by_material.Ag.methods.full_image.metrics.dice.mean,
  s.by_material.Ag.methods.patch_common.metrics.dice.mean
); and for CdSe, it is
#preferred(
  s.by_material.CdSe.methods.full_image.metrics.dice.mean,
  s.by_material.CdSe.methods.patch_common.metrics.dice.mean
). CdSe has #s.material_counts.CdSe non-pilot images, all from a pilot-represented group. The results cannot isolate material chemistry from support, contrast, size or acquisition conditions.
#plot("05_group_heatmap", [Mean Dice by folder-based acquisition group. Group heterogeneity is substantial.], w: 100%)
Patch inference has higher mean Dice in #p1.derived.groups_patch_better of #p1.derived.groups_total groups. Two Au groups with nominal 10 and 20 nm particles show especially large full-image advantages. Nominal size is confounded with acquisition group and is not a measured particle-level segmentation outcome.
== Aggregation and uncertainty
#block(breakable: false)[#table(columns: (2fr, 1fr, 1fr), table.header([Averaging convention], [Full Dice], [Patch Dice]), [Equal image weights], [#avg("full_image", "dice")], [#avg("patch_common", "dice")], [Equal material weights], [#f(s.material_macro_average.full_image.dice.mean)], [#f(s.material_macro_average.patch_common.dice.mean)], [Equal folder-group weights], [#f(s.acquisition_group_macro_average.full_image.dice.mean)], [#f(s.acquisition_group_macro_average.patch_common.dice.mean)])]
#plot("10_averaging", [Ranking depends on whether images, materials or acquisition groups receive equal weight.])
Under image-weighted averaging, the preferred method is
#preferred(
  m.full_image.metrics.dice.mean,
  m.patch_common.metrics.dice.mean
). Under material-balanced averaging, it is
#preferred(
  s.material_macro_average.full_image.dice.mean,
  s.material_macro_average.patch_common.dice.mean
), whereas under group-balanced averaging it is
#preferred(
  s.acquisition_group_macro_average.full_image.dice.mean,
  s.acquisition_group_macro_average.patch_common.dice.mean
). Material-balanced averaging assigns equal weight to each material
regardless of its sample count. None of these estimands is universally preferable; the intended deployment distribution should determine the weighting.

A paired cluster bootstrap resamples the #p1.derived.groups_total folder groups with replacement, retaining all images in each sampled group. There are #u.replicates replicates with seed #u.seed. Image-weighted differences use all sampled images, whereas group-balanced differences average sampled group means. The percentile intervals below quantify uncertainty conditional on this grouping scheme.
#table(columns: (2fr, 1fr, 1.5fr), table.header([Patch minus full Dice], [Estimate], [95% interval]), [Image-weighted], [#f(u.image_weighted_difference)], [#f(u.image_weighted_interval.at(0)) to #f(u.image_weighted_interval.at(1))], [Group-balanced], [#f(u.group_balanced_difference)], [#f(u.group_balanced_interval.at(0)) to #f(u.group_balanced_interval.at(1))])
#(if (
  u.image_weighted_interval.at(0) <= 0 and
  u.image_weighted_interval.at(1) >= 0 and
  u.group_balanced_interval.at(0) <= 0 and
  u.group_balanced_interval.at(1) >= 0
) [
  Both intervals include zero. The data do not establish
  superiority or equivalence.
] else [
  The intervals should be interpreted separately under
  their respective weighting conventions and grouping assumptions.
]) Leaving out each group in turn produces image-weighted
differences ranging from #f(p1.derived.logo_min) to
#f(p1.derived.logo_max).
#(if p1.derived.logo_max < 0 or p1.derived.logo_min > 0 [
  The direction is robust to single-group removal, but this
  does not establish statistical significance.
] else [
  The direction is not uniformly robust to single-group removal.
]) With #p1.derived.groups_total proxy groups, the bootstrap has limited inferential scope.
== Foreground prediction bias and computational cost
#plot("11_foreground_bias", [Mean reference and predicted foreground fractions on the common grid.])
Reference foreground occupies about
#(calc.round(100 * m.full_image.metrics.true_foreground_fraction.mean, digits: 2))%
of common-grid pixels on average. Full-image prediction occupies about
#(calc.round(100 * m.full_image.metrics.predicted_foreground_fraction.mean, digits: 2))%,
whereas patch prediction occupies
#(calc.round(100 * m.patch_common.metrics.predicted_foreground_fraction.mean, digits: 2))%. The mean foreground coverage indicates
#bias(
  m.full_image.metrics.predicted_foreground_fraction.mean,
  m.full_image.metrics.true_foreground_fraction.mean
) for full-image inference and
#bias(
  m.patch_common.metrics.predicted_foreground_fraction.mean,
  m.patch_common.metrics.true_foreground_fraction.mean
) for patch inference. Full-image mean precision is #avg("full_image", "precision") conditional on nonempty predictions, and #m.full_image.empty_predictions images have no predicted foreground. Patch inference produces #m.patch_common.empty_predictions empty predictions on the common grid. This trade-off explains why higher recall does not guarantee higher Dice.

The combined CPU evaluation processed
#p1.derived.total_patches patches.
Recorded mean inference times were approximately
#(calc.round(p1.runtime.full_image_seconds.mean, digits: 3))
seconds for full-image and
#(calc.round(p1.runtime.patch_seconds.mean, digits: 2))
seconds for patch inference per image, a patch-to-full-image
runtime ratio of approximately
#(calc.round(p1.derived.patch_runtime_ratio, digits: 0))
in this environment. These are implementation-specific timings, not hardware-independent benchmarks.
= Qualitative analysis
Six diagnostic examples were selected from 32 available comparisons to illustrate distinct failure and success modes. Two contrasting Au examples are shown here; four additional examples appear in the appendix. They are intentionally selected and are not a statistically representative sample.
#figure(image(q + "07_Au_comparison.png", width: 72%), caption: [Au: strong full-image localization; patch inference provides a contrasting local-scale prediction.])


#figure(image(q + "14_Au_comparison.png", width: 72%), caption: [Au: patch inference improves overlap relative to whole-image resizing.])


= Phase II: Multi-domain learning

== Research objective

Phase I evaluates transfer without weight updates. Phase II
investigates whether exposure to multiple microscopy domains
improves segmentation relative to continued training on EMPS
alone. The comparison distinguishes the effects of additional
optimization from those of training-data diversity, while
recognizing that domain-specific sample exposures differ.

== Dataset partitioning

#block(breakable: false)[
#table(
  columns: (1.4fr, 1fr, 1fr, 1fr),
  table.header(
    [Dataset], [Training], [Validation], [Test],
  ),
  [EMPS], [292], [74], [#md.domain_counts.EMPS],
  [HRTEM], [277], [68], [#md.domain_counts.HRTEM],
  [Co₃O₄], [128], [64], [#md.domain_counts.Co3O4],
  [Total], [697], [206], [#md.test_records],
)
]

HRTEM folder groups and inferred Co₃O₄ parent-image groups
are assigned to separate partitions. EMPS retains its original
development and test separation. Exact pixel fingerprint
auditing found no duplicate records across the combined
inventory. This does not establish the absence of near-duplicate
images or complete acquisition independence.

The HRTEM test partition contains two folder groups, while
the Co₃O₄ test partition contains one inferred parent group.
Consequently, the number of records exceeds the number of
independent experimental groups.

== Compared architectures and training strategies

*Model A:* Original EMPS-trained compact U-Net, with frozen
weights during the comparative evaluation.

*Model B:* The same original U-Net checkpoint, fine-tuned
using EMPS training records only.

*Model C:* The same original U-Net checkpoint, fine-tuned
using balanced samples from EMPS, HRTEM and Co₃O₄.

*Model D:* Pretrained DINOv2 ViT-S/14 [9] with a frozen encoder and trainable convolutional decoder. Grayscale patches are replicated into three channels, padded from 256 to 266 pixels and normalized using ImageNet statistics. The 19 × 19 grid of 384-dimensional patch tokens is decoded by convolutional blocks and bilinear upsampling, then cropped to the original patch size. The encoder has #str(md.dinov2.config.parameter_counts.frozen) frozen parameters and the decoder has #str(md.dinov2.config.parameter_counts.trainable) trainable parameters.

Models B, C and D use Adam with learning rate 0.0001, batch
size 12, 128 optimization batches per epoch and the combined
binary cross-entropy and soft Dice objective. Training includes
random flips and right-angle rotations. Multi-domain batches
contain four patches from each domain. HRTEM sampling balances
foreground-containing and empty patches.

The best checkpoint is selected using validation macro Dice.
The probability threshold is fixed at 0.5.

#table(
  columns: (1fr, 1fr, 1fr, 1fr),
  table.header(
    [Model], [Completed epochs],
    [Selected epoch], [Validation Dice],
  ),
  [B],
  str(md.training.B.completed_epochs),
  str(md.training.B.best_epoch),
  fmt(md.training.B.best_macro_dice),
  [C],
  str(md.training.C.completed_epochs),
  str(md.training.C.best_epoch),
  fmt(md.training.C.best_macro_dice),
  [D],
  str(md.training.D.completed_epochs),
  str(md.training.D.best_epoch),
  fmt(md.training.D.best_macro_dice),
)

== Held-out evaluation methodology

All models are evaluated using the same held-out records
and overlapping 256-pixel windows with stride 128.
Hann-weighted probability stitching uses a minimum
weight of 0.001. Predictions are thresholded after stitching.

Metrics are averaged over records within each dataset.
The macro average assigns equal weight to the three
dataset means, rather than pooling pixels or weighting
datasets by their number of records.

Validation uses non-overlapping windows, whereas the
held-out evaluation uses overlapping inference.
Validation and test scores are therefore not directly
interchangeable.

== Overall held-out performance

#block(breakable: false)[#performance-table(md)]

== Dataset-specific performance

#block(breakable: false)[#domain-table(md)]

== Relative performance changes

#improvement-table(md)

== Baseline and sanity controls

#table(
  columns: (2fr, 1fr, 1fr),
  table.header([Method], [Macro Dice], [Macro IoU]),
  ..("background", "otsu", "identity").map(id => {
    let method = md.methods.at(id)
    (
      method.label,
      fmt(method.macro_dice),
      fmt(method.macro_iou),
    )
  }).flatten(),
)

The all-background predictor is a negative control.
Otsu thresholding provides a classical non-learned
comparison. The ground-truth identity control verifies
metric behavior and is excluded from model rankings.

== Precision, recall and foreground prediction

#block(breakable: false)[
#table(
  columns: (0.7fr, 1fr, 1fr, 1fr, 1fr, 1fr),
  table.header(
    [Model], [Dataset], [Precision], [Recall],
    [True FG], [Pred. FG],
  ),
  ..md.model_order.map(id => {
    md.domains.map(domain => {
      let d = md.methods.at(id).domains.at(domain)
      (
        id, domain,
        fmt(d.precision),
        fmt(d.recall),
        fmt(d.true_foreground),
        fmt(d.predicted_foreground),
      )
    }).flatten()
  }).flatten(),
)
]

Foreground fractions quantify the proportion of pixels
assigned to particles. Precision is undefined for empty
predictions and is excluded from the corresponding
mean. Undefined aggregate values are displayed as N/A.

== Multi-domain quantitative figures

#let mdfigs = "experiments/multidomain_finetuning/analysis/figures/"

#let mdplot(name, cap, w: 95%) = figure(
  image(mdfigs + name + ".png", width: w),
  caption: cap,
)

#mdplot("fig01_domain_performance",
  [Dataset-specific Dice and IoU for Models A, B, C and D.])

#mdplot("fig02_macro_performance",
  [Macro performance of learned models and baseline controls.])


#mdplot("fig04_paired_dice",
  [Paired image-level Dice differences between models.])


#mdplot("fig06_confusion_matrices",
  [Row-normalized pooled pixel confusion matrices.])

#mdplot("fig07_foreground_bias",
  [Reference and predicted foreground fractions.])

#mdplot("fig08_learning_curves",
  [Training loss and validation macro Dice.])


== Statistical uncertainty

Paired comparisons evaluate the same test records
using fixed checkpoints. EMPS uncertainty is estimated
using a paired group bootstrap with
#md.uncertainty.bootstrap_resamples resamples.

#block(breakable: false)[
#table(columns: (1fr, 1fr, 1.5fr),
  table.header([Comparison], [Dice difference], [95% interval]),
  ..md.comparisons.keys().map(k => {
    let d = md.uncertainty.comparisons.at(k).dice.domains.EMPS
    (k.replace("_vs_", " − "), fmt(d.record_weighted_difference), [#fmt(d.bootstrap.ci95_lower) to #fmt(d.bootstrap.ci95_upper)])
  }).flatten(),
)
]
The EMPS intervals describe paired differences conditional on the fixed checkpoints. An interval spanning zero does not establish equivalence; an interval excluding zero provides exploratory directional evidence, subject to the grouping assumptions and the absence of multiplicity adjustment.

#mdplot("fig10_bootstrap_intervals",
  [Exploratory EMPS paired bootstrap confidence intervals.])

#mdplot("fig11_group_sensitivity",
  [HRTEM group sensitivity and alternative macro weighting.])

Only two HRTEM test groups and one Co₃O₄ test parent
group are available. Group-level sensitivity and
descriptive comparisons are therefore reported instead
of treating individual records as independent
experimental replicates.

The intervals quantify uncertainty conditional on the
trained checkpoints. They do not capture variability
across random training seeds.

== Computational performance

#mdplot("fig12_runtime",
  [Inference runtime and training duration comparisons.])


== Qualitative segmentation results


#mdplot("fig15_hrtem_segmentation",
  [Preselected HRTEM predictions and reference masks. Display subsampled from 4096 × 4096 to 1024 × 1024; scores use the native grid.])



#mdplot("fig18_hrtem_error_maps",
  [HRTEM pixel-level segmentation error maps, subsampled for display; metrics use native resolution.])


#mdplot("fig20_cross_domain_overview",
  [Cross-domain comparison of segmentation predictions.])

Examples were selected using fixed positions in the
sorted test-record lists rather than selecting only
the best-performing predictions. Images may be resized
for display; quantitative metrics use the evaluation grid.

== Interpretation of multi-domain learning

The domain-specific results above distinguish the benefits of continued optimization from those of exposure to diverse training records. The comparison controls the number of optimization updates, not the number of exposures to each domain.

For HRTEM, the reference foreground fraction is #fmt(md.methods.C.domains.HRTEM.true_foreground), compared with predicted fractions of #fmt(md.methods.A.domains.HRTEM.predicted_foreground), #fmt(md.methods.B.domains.HRTEM.predicted_foreground) and #fmt(md.methods.C.domains.HRTEM.predicted_foreground) for A, B and C, respectively; Model D predicts #fmt(md.methods.D.domains.HRTEM.predicted_foreground). Excess foreground can reflect confusion between particles and support texture; this mechanism is plausible but was not isolated experimentally. Training losses across different sampling distributions are not directly comparable.

#let relative-dice(new, old, domain) = {
  let a = md.methods.at(old).domains.at(domain).dice
  let b = md.methods.at(new).domains.at(domain).dice
  if a == 0 { [N/A] } else { signed-percent(100 * (b - a) / a) }
}
Relative Dice changes for C versus A are #relative-dice("C", "A", "HRTEM") on HRTEM and #relative-dice("C", "A", "Co3O4") on Co₃O₄. On EMPS, the change for C versus B is #relative-dice("C", "B", "EMPS"). Relative changes should be read alongside absolute overlap because a low baseline can magnify percentage changes. The comparison tests adaptation to held-out records from represented domains, not transfer to an entirely unseen domain.

Model D versus C changes macro Dice by #signed-percent(md.comparisons.D_vs_C.macro_dice.relative_percent) and macro IoU by #signed-percent(md.comparisons.D_vs_C.macro_iou.relative_percent). The comparison combines differences in architecture, capacity and pretraining; it is not a controlled ablation of pretraining alone.

The validation trajectories also provide information beyond final training loss. Selection by validation macro Dice permits different optimal epochs for the two sampling strategies. A later selected checkpoint does not establish convergence or prove that more training would improve generalization. Differences in training distributions preclude direct interpretation of loss magnitude as a measure of comparative model quality.

The results should be interpreted in the context of
differences in image contrast, foreground fraction,
particle morphology and acquisition conditions.
Multi-domain learning does not necessarily improve
every domain simultaneously.

= Discussion
#if r.epochs == 3 and r.device == "cpu" [
  The three-epoch CPU demonstration model showed extensive foreground overprediction in the original live run. This illustrates the limitations of short-duration training. The live model is intended to demonstrate automated pipeline execution, whereas the archived 100-epoch model represents the extended research experiment.
]

The results indicate that retaining local image resolution is not sufficient to ensure successful transfer. Whole-image resizing can suppress fine detail but may also suppress high-frequency background texture and preserve broader spatial context. Patches may expose lattice fringes and support texture at scales unfamiliar to the model, leading to false positives. These are plausible explanations consistent with the observed biases, not experimentally isolated mechanisms. The contrast distribution, apparent particle size and receptive field may all contribute.

The apparent contradiction between the win count and the mean is resolved by considering effect magnitude and group composition. A method can improve many difficult images slightly while losing substantially on a smaller set of easier images. Reporting a single average without paired differences or material-specific results would conceal this behavior. The uncertainty analysis further shows why descriptive ranking should not be interpreted as a general statistical superiority claim.

For materials characterization, over-segmentation can inflate estimated projected particle area, whereas under-segmentation can omit particles. However, neither particle count nor size-distribution error was measured here. The current model is not validated for quantitative HRTEM metrology without further adaptation and task-specific assessment.
= Limitations and future work
The compact architecture, fixed preprocessing, single seed and limited training comparison restrict conclusions about optimal network design. The EMPS grouping heuristic does not prove acquisition independence. HRTEM pilot labels informed inference configuration; the pilot is small and material-balanced, whereas the non-pilot population is dominated by Au. The unseen-group subset contains only Au, so material and group novelty cannot be disentangled. Folder groups are proxies for acquisition dependence, not verified independent specimens. Phase I did not involve HRTEM fine-tuning. Phase II incorporates HRTEM and Co₃O₄ training records. No calibration study, particle-instance metric or independent laboratory replication was performed. Common-grid resizing can obscure native-scale detail. Fixed-polarity Otsu is a limited classical baseline. The bootstrap is exploratory given the small number of groups.

Some Phase II HRTEM test records were examined during Phase I. The test partition is held out from Phase II weight updates but is not a completely untouched external benchmark. The Co₃O₄ dataset title describes deep-learning-predicted segmentation [7]; its reference masks should not be assumed to be independently manually annotated without further provenance verification.

Future work should evaluate contrast-aware normalization, polarity-adaptive thresholding, augmentation across resolution and contrast, and multiscale networks that retain global context. Domain adaptation should use a separate development set and genuinely independent acquisition-level testing. Repeated seeds and controlled training-duration comparisons would improve uncertainty assessment. Instance segmentation and calibrated pixel scales should be evaluated against particle-level counts and size distributions before deployment. A larger, balanced external dataset would help separate material effects from acquisition effects.

= Reproducibility and dynamic report generation

The active training controller imports independent
architecture, loss, metric and inference modules.
Controlled numerical tests verified identical model
outputs, loss values, metrics and inference probabilities
before and after extraction.

The report data generator reads archived evaluation
and statistical JSON files, cross-checks macro metrics,
calculates model rankings and generates conclusions
from the observed performance.

A separate synthetic software test changed the model
ranking and conclusion without modifying the Typst
rendering module. SHA-256 verification confirmed that
the authentic research inputs remained unchanged.
Synthetic test values are not experimental results.



The repository uses Python 3.11.18, CPU PyTorch 2.15.0, NumPy 2.4.6, Pandas 3.1.1, Pillow 13.0.0, Matplotlib 3.11.2, Safetensors 0.8.0, h5py 3.16.0, scikit-image 0.26.0, ncempy 1.17 and Typst 0.13.1 in the tested CPU container. GPU training was conducted separately. The live pipeline regenerates EMPS results and figures; archived HRTEM results are not recomputed by report compilation. The original and supplementary inference outputs, manifests, configuration and source provenance are retained separately.

#table(columns: (1.2fr, 2.5fr), table.header([Command], [Purpose]), [`just`], [Data preparation, live training and report], [`just full`], [Extended training], [`just report`], [Compile current live results], [`just reproduce`], [Compile archived research report], [`just check`], [Tensor validation], [`just analyze`], [Regenerate archived-result analysis and figures])

#align(left)[Verified SHA-256 fingerprints of archived artifacts:]
#text(size: 8pt)[
GPU checkpoint: `9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d`

Combined results: `27c95e088385293d0ccde9aac2b049bf0a253a0d4cb890728d11d191fbc1bc61`

Combined manifest: `ec92c0ae7f495e318f3dfaf865fcccdc969d9d7aec524849c37a221c335dcb76`
]


= Conclusion

The frozen U-Net transfer experiments demonstrate
the importance of evaluating segmentation under
domain shift, foreground imbalance and different
aggregation conventions.

#dynamic-conclusion(md)

The modular computational workflow separates
model architecture, optimization objectives,
evaluation metrics and inference. Machine-readable
results support automatic generation of numerical
tables and scientific conclusions.

= References
[1] Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9, 62–66. #link("https://doi.org/10.1109/TSMC.1979.4310076")[doi:10.1109/TSMC.1979.4310076].

[2] Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI, 234–241. #link("https://doi.org/10.1007/978-3-319-24574-4_28")[doi:10.1007/978-3-319-24574-4_28].

[3] Kingma, D. P., and Ba, J. (2015). Adam: A method for stochastic optimization. ICLR. #link("https://arxiv.org/abs/1412.6980")[arXiv:1412.6980].

[4] Dice, L. R. (1945). Measures of the amount of ecologic association between species. Ecology, 26, 297–302. #link("https://doi.org/10.2307/1932409")[doi:10.2307/1932409].

[5] Yildirim, B., and Cole, J. M. (2021). Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification. Journal of Chemical Information and Modeling, 61, 1136–1149. #link("https://doi.org/10.1021/acs.jcim.0c01455")[doi:10.1021/acs.jcim.0c01455]. EMPS source repository: #link("https://github.com/by256/emps")[github.com/by256/emps].

[6] Sytwu, K., Rangel DaCosta, L., and Scott, M. (2023). Segmented high-resolution transmission electron microscopy images of nanoparticles. Dryad. #link("https://doi.org/10.7941/D1SP93")[doi:10.7941/D1SP93]; #link("https://github.com/ScottLabUCB/HRTEM-Generalization")[source repository].

[7] Cho, M. G., and Scott, M. (2025). Transmission electron microscopy images and deep learning-predicted segmentation for statistical analysis of cobalt oxide nanoparticles. Zenodo. #link("https://doi.org/10.5281/zenodo.14927582")[doi:10.5281/zenodo.14927582]. #link("https://zenodo.org/records/14927582")[Dataset record].

[8] Sytwu, K., Rangel DaCosta, L., and Scott, M. (2024). Generalization Across Experimental Parameters in Neural Network Analysis of High-Resolution Transmission Electron Microscopy Datasets. Microscopy and Microanalysis, 30. #link("https://doi.org/10.1093/micmic/ozae001")[doi:10.1093/micmic/ozae001].

[9] Oquab, M., et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. Transactions on Machine Learning Research. #link("https://arxiv.org/abs/2304.07193")[arXiv:2304.07193].

= Appendix: additional results and reproducibility
== Selected pipeline run: demonstration and reproduction
#(if archive [This section displays the archived GPU experiment.] else [This section displays newly generated live results. The archived HRTEM experiment below is not attributed to this model.])
#table(columns: (2.4fr, 1fr, 1fr), table.header([Method], [Mean Dice], [Mean IoU]), ..r.test_metrics.pairs().map(pair => (label-method(pair.at(0)), f(pair.at(1).dice), f(pair.at(1).iou))).flatten())
The selected model achieved mean Dice #f(r.test_metrics.unet.dice) and mean IoU #f(r.test_metrics.unet.iou). These values and the following figures are read from the selected run's outputs at compilation time.
#figure(image(base + "loss.png", width: 85%), caption: [Training and validation loss for the selected EMPS run.])
#figure(image(if archive { "artifacts/archive_predictions.png" } else { "artifacts/predictions.png" }, width: 100%), caption: [Two held-out EMPS examples comparing image, reference, learned prediction and classical comparator. These examples are illustrative, not a representative sample. #(if archive [The archived model predictions are reconstructed locally using the frozen checkpoint and CPU inference.])])


== Supplementary figures
#figure(image(q + "09_Au_comparison.png", width: 72%), caption: [Au: diagnostic example showing a substantial full-image Dice advantage over patch inference for clustered nanoparticles. This example illustrates a failure mode rather than population-average performance.])
#figure(image(q + "12_Au_comparison.png", width: 72%), caption: [Au: both strategies fail to recover the reference mask adequately.])
#figure(image(q + "20_Ag_comparison.png", width: 72%), caption: [Ag: patch inference detects foreground but also labels substantial background.])
#figure(image(q + "31_CdSe_comparison.png", width: 72%), caption: [CdSe: partial particle localization with patch inference; incomplete recovery remains.])
#plot("03_dice_distribution", [Distribution of per-image Dice. The mean and median describe different aspects of a strongly heterogeneous distribution.])
#plot("02_material_dice", [Material-specific common-grid Dice. Sample counts differ substantially across materials.])
#plot("07_precision_recall", [Mean precision and recall. Precision excludes empty predictions: #m.full_image.metrics.precision.n full-image and #m.patch_common.metrics.precision.n common-grid patch images contribute.])
#plot("08_failures", [Empty predictions and zero-overlap failures.])
#plot("09_pilot_heldout", [Pilot and non-pilot performance. Pilot selection did not guarantee improvement on the larger evaluation population.])
#mdplot("fig03_dice_distributions",
  [Distribution of image-level Dice scores.])
#mdplot("fig05_precision_recall",
  [Dataset-specific precision and recall.])
#mdplot("fig09_domain_learning_curves",
  [Dataset-specific validation Dice during training.])
#mdplot("fig13_epoch_extension",
  [Effect of extending U-Net fine-tuning (B and C) from 30 to 100 epochs.])
#mdplot("fig14_emps_segmentation",
  [Preselected EMPS predictions and reference masks.])
#mdplot("fig16_co3o4_segmentation",
  [Preselected Co₃O₄ predictions and reference masks.])
#mdplot("fig17_emps_error_maps",
  [EMPS pixel-level segmentation error maps.])
#mdplot("fig19_co3o4_error_maps",
  [Co₃O₄ pixel-level segmentation error maps.])

#plot("02_material_iou", [Material-specific common-grid IoU.])
#plot("06_nominal_size", [Performance by nominal particle size. Nominal metadata and acquisition conditions are confounded.])

