#set page(paper: "a4", margin: (x: 23mm, y: 22mm), numbering: "1")
#set text(size: 10.5pt, lang: "en")
#set par(justify: true, leading: 0.65em)
#set heading(numbering: "1.")
#set table(inset: 4pt, stroke: 0.4pt + luma(190))
#let archive = sys.inputs.at("mode", default: "live") == "archive"
#let gpu = "experiments/gpu_100_epochs_checkpoint/artifacts/"
#let base = if archive { gpu } else { "artifacts/" }
#let r = json(base + "results.json")
#let g = json(gpu + "results.json")
#let analysis = "experiments/hrtem_combined_evaluation/analysis/"
#let figs = analysis + "hrtem_figures/"
#let s = json(analysis + "statistical_summary.json")
#let u = json(figs + "uncertainty.json")
#let q = "experiments/hrtem_final_evaluation/analysis/final_report_segmentations/"
#let f(x) = str(calc.round(x, digits: 4))
#let m = s.overall.methods
#let avg(method, metric) = f(m.at(method).metrics.at(metric).mean)
#let plot(name, cap, w: 78%) = figure(image(figs + name + ".png", width: w), caption: cap)
#let label-method(k) = (unet: "U-Net", negative_all_background: "All-background control", classical_otsu_comparator: "Otsu thresholding", positive_ground_truth_identity: "Ground-truth identity (oracle)").at(k, default: k.replace("_", " "))
#align(center)[
  #v(9mm)
  #text(22pt, weight: "bold")[Cross-Dataset Generalization of U-Net for Nanoparticle Segmentation in Transmission Electron Microscopy]
  #v(5mm)
  #text(15pt)[A Comparative Study of Full-Image and Patch-Based Inference]
  #v(7mm)
  #text(14pt, weight: "bold")[Shanza Nusrat]
  #linebreak()
  Ph.D. student, Materials Science and Engineering
  #linebreak()
  #text(12pt)[Generative Design in Materials Science]
  #linebreak()
  University of Central Florida
  #v(5mm)
  November 2026
  #v(6mm)
  #text(fill: rgb("38566d"), weight: "bold")[#(if archive [Archived research edition] else [Live pipeline edition])]
]
#v(8mm)
#heading(numbering: none, level: 1)[Abstract]
Automated segmentation of nanoparticles in transmission electron microscopy (TEM) can support quantitative materials characterization, but models trained on one image distribution may fail on another. This study develops a reproducible binary segmentation pipeline using a compact U-Net trained on the Electron Microscopy Particle Segmentation (EMPS) dataset. The archived 100-epoch model achieved mean Dice #f(g.test_metrics.unet.dice) and intersection over union (IoU) #f(g.test_metrics.unet.iou) on 99 EMPS test images. The selected report run (#r.epochs epochs, #r.device) achieved Dice #f(r.test_metrics.unet.dice) and IoU #f(r.test_metrics.unet.iou) on #r.held_out_test_records test images. A nine-image high-resolution TEM (HRTEM) pilot selected overlapping 256-pixel patches with Hann-weighted probability stitching. The frozen model was subsequently evaluated on 398 non-pilot images without weight updates. On a common 256 × 256 grid, full-image and patch inference achieved mean Dice #avg("full_image", "dice") and #avg("patch_common", "dice"), respectively. Patch inference improved #s.overall.paired_dice.patch_wins images, but the image-weighted mean favored full-image inference. Equal weighting of materials reversed this ranking. A folder-group bootstrap interval for the paired mean difference included zero. The results reveal substantial transfer limitations, opposing foreground prediction biases and sensitivity to the aggregation convention. The pipeline separates reproducible live training from archived cross-dataset experiments.

*Keywords:* TEM, nanoparticles, semantic segmentation, U-Net, domain shift, patch inference, reproducibility.
#pagebreak()
#outline(depth: 2)
#pagebreak()
= Introduction and motivation
TEM provides information about nanoparticle morphology, spatial distribution and microstructure. Quantitative analysis often requires delineating particles from the supporting film and other background features. Manual annotation is labor-intensive, while intensity thresholding may be unreliable when particle contrast varies with imaging conditions, thickness or material. A binary segmentation model predicts foreground membership at each pixel and can provide an intermediate representation for later particle analysis. This work evaluates masks rather than claiming validated particle counts, size distributions or physical measurements.

A central challenge is transfer across datasets. High-resolution images can contain lattice fringes, heterogeneous backgrounds and particles spanning very different fractions of the field of view. Resizing an entire image to a fixed network input may remove fine detail. Patch inference preserves local sampling but removes global context and changes the distribution of structures seen by the network. These competing effects motivate a controlled comparison using identical trained weights and a common evaluation grid.
= Background and research objectives
Otsu thresholding selects an intensity threshold by maximizing between-class variance [1]. It provides a simple non-learned comparator but does not guarantee correct particle polarity or separation in textured images. Fully convolutional segmentation networks instead learn spatial features from annotated examples. U-Net combines a contracting encoder with an expanding decoder and skip connections, supporting localization as well as contextual representation [2]. Adam provides adaptive gradient-based optimization [3]. Dice overlap is useful for sparse foreground tasks, where pixel accuracy alone can be misleading [4].

Yildirim and Cole [5] introduced EMPS alongside a Bayesian particle-instance segmentation approach. Their work connects segmentation to quantitative particle measurements and uses predictive uncertainty to screen false positives. The present binary-mask task is narrower: it does not recover individual particle identities or reproduce their instance-level benchmark.

Sytwu and colleagues [8] examined generalization across HRTEM acquisition and sample parameters. Their findings identify preprocessing, magnification and electron dosage as important influences on transfer. Their dataset includes variation in particle size, material and substrate [6]. Here, the question is different: whether an EMPS-trained model can transfer without weight updates, and whether preserving local sampling through overlapping windows helps. The source study's preprocessing is not reproduced in this project.

The cobalt oxide dataset [7] provides an additional example of microscopy data organized for quantitative analysis, but is included here only for data engineering. The contrast between instance analysis, acquisition-aware training and the present frozen binary model motivates evaluating both false-positive and false-negative behavior rather than relying on a single overlap score.

The project asks whether a compact U-Net can outperform simple controls on EMPS, whether its learned representation transfers to HRTEM, whether patch inference improves transfer, and how the conclusion depends on material, acquisition group, foreground bias and averaging convention. The research is a supervised segmentation and inference study, not a generative image synthesis experiment. The primary comparison is paired because both inference methods process the same HRTEM images.
= Datasets and data engineering
#table(columns: (1.2fr, 0.7fr, 2.5fr), table.header([Dataset], [Records], [Role]), [EMPS [5]], [465], [366 development; 99 held-out test], [HRTEM [6]], [407], [9 pilot; 398 non-pilot evaluation], [Co₃O₄ [7]], [256], [Integrated into database; not used for model fitting], [Total], [1128], [Unified microscopy metadata])
EMPS contains electron microscopy images (including TEM and SEM) and instance segmentation maps [5]. Instance identifiers are collapsed to binary foreground, so the task does not distinguish touching particles. HRTEM provides DM3 images, PNG binary masks and metadata including material, nominal size, support, instrument, dosage and pixel scale where available. Co₃O₄ is stored in HDF5 arrays and included for ETL coverage only. No segmentation score is claimed for Co₃O₄.

== Extraction, transformation and loading
The Python download scripts retrieve the source datasets. The SQLite database records image identifiers, source dataset, paths, dimensions, formats, label types, materials and available acquisition metadata. The refactored database builder uses managed connections and a temporary output database before replacement. Independent reconstructions produced identical database bytes; a deliberate input failure preserved the existing database. The database contains 1128 records after recovery of 54 previously missing HRTEM images. The cause of the earlier incomplete download was not established.

#align(center)[#block(fill: luma(242), inset: 10pt, radius: 3pt)[Justfile → Containerfile → Makefile → download and audit → SQLite → tensors → training → results and figures → Typst → PDF]]

== Preprocessing and split safeguards
EMPS images are converted to grayscale and resized to 256 × 256 with bilinear interpolation. Instance masks are binarized and resized by nearest-neighbor interpolation. Images and masks are stored as uint8 arrays with shape N × 1 × 256 × 256; images are divided by 255 for training. The supplied EMPS train/test split was retained after checking for exact grayscale pixel duplicates and derived filename-family overlap. Five group-aware folds were assigned within the development set using seed 42. Fold zero supplies 74 validation images and the remaining folds supply 292 fitting images. These are not five independently trained cross-validation models. Filename families are heuristic proxies, not documented acquisition groups. Regenerated tensor arrays, folds and manifest were identical in content, although serialized tensor hashes differed.
= Model and training methodology
== Compact U-Net architecture
Each block contains two padded 3 × 3 convolutions with ReLU activation. Average pooling reduces spatial dimensions by two; nearest-neighbor upsampling and concatenation with encoder features restore spatial detail. A final 1 × 1 convolution produces one logit per pixel. Sigmoid converts logits into foreground probabilities.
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
= EMPS segmentation results
#(if archive [This section displays the archived GPU experiment.] else [This section displays newly generated live results. The archived HRTEM experiment below is not attributed to this model.])
#table(columns: (2.4fr, 1fr, 1fr), table.header([Method], [Mean Dice], [Mean IoU]), ..r.test_metrics.pairs().map(pair => (label-method(pair.at(0)), f(pair.at(1).dice), f(pair.at(1).iou))).flatten())
The selected model achieved mean Dice #f(r.test_metrics.unet.dice) and mean IoU #f(r.test_metrics.unet.iou). These values and the following figures are read from the selected run's outputs at compilation time.
#figure(image(base + "loss.png", width: 85%), caption: [Training and validation loss for the selected EMPS run.])
#figure(image(if archive { "artifacts/archive_predictions.png" } else { "artifacts/predictions.png" }, width: 100%), caption: [Two held-out EMPS examples comparing image, reference, learned prediction and classical comparator. These examples are illustrative, not a representative sample. #(if archive [The archived model predictions are reconstructed locally using the frozen checkpoint and CPU inference.])])

== Archived optimization comparison
#table(columns: (2fr, 1fr, 1fr), table.header([Run], [Dice], [IoU]), [30 epochs, CPU], [0.6173], [0.4746], [100 epochs, GPU], [#f(g.test_metrics.unet.dice)], [#f(g.test_metrics.unet.iou)], [Otsu], [0.2979], [0.2338])
The 100-epoch archived model improves Dice by approximately 20.4% relative to the earlier 30-epoch run and achieves about 2.5 times the Otsu Dice. This is a descriptive comparison, not a controlled ablation: device and training duration differ. The optimized model still exhibits boundary and interior errors and may merge neighboring particles. These results motivate the more demanding external evaluation.
= HRTEM transfer methodology
All HRTEM results in the remainder of this report use the frozen 100-epoch GPU checkpoint (epoch 97, threshold 0.50). No HRTEM images were used to update model weights. Each DM3 image is read as a finite two-dimensional array, globally min-max normalized and quantized to uint8. The corresponding PNG mask is binary. The two inference strategies use the same normalized source image and network.

*Full-image inference:* resize the complete image to 256 × 256 using bilinear interpolation, predict probabilities, and threshold at 0.50. Resize the reference mask by nearest-neighbor interpolation to the same grid.

*Patch inference:* extract 256 × 256 windows with stride 128 (50% overlap), including the final boundary window. For images smaller than a window, edge padding is used. Predict probabilities in batches of eight. Blend overlapping predictions with a separable Hann window floored at 0.001, dividing the accumulated weighted probabilities by the accumulated weights. Threshold only after stitching and crop any padding. Native-grid scores compare the resulting mask with the original reference; common-grid scores resize the binary prediction and reference to 256 × 256 by nearest-neighbor interpolation. The common grid enables a paired comparison but may obscure fine-scale errors.

== Pilot configuration selection
Nine images (three each of Au, Ag and CdSe) were used to compare inference configurations. The 512-pixel configurations resize patches to the model input and upsample probabilities back to the extraction grid. Multiscale inference averages the two stitched probability maps before thresholding. The table reports archived common-grid pilot Dice; the highest mean determined the universal configuration used for non-pilot evaluation.
#table(columns: (2.5fr, 1fr, 1fr, 1fr, 1fr), table.header([Configuration], [Au], [Ag], [CdSe], [Mean]), [Full image], [0.0111], [0.1132], [0.0000], [0.0414], [256, no overlap], [0.0154], [0.4496], [0.3022], [0.2557], [512, no overlap], [0.2690], [0.2468], [0.0000], [0.1719], [256, 50% overlap], [0.0150], [0.4853], [0.3460], [*0.2821*], [512, 50% overlap], [0.2837], [0.2773], [0.0000], [0.1870], [Multiscale overlap], [0.1143], [0.3892], [0.0001], [0.1679])
The selected 256-pixel overlapping configuration is not optimal for every pilot material. Pilot labels informed inference selection, so the experiment is weight-frozen transfer rather than completely untuned zero-shot evaluation. No material-specific routing was used.

== Non-pilot evaluation population
The final population comprises #s.held_out_images images: #s.material_counts.Au Au, #s.material_counts.Ag Ag and #s.material_counts.CdSe CdSe. Of these, 65 belong to folder groups represented in the pilot and 333 belong to other groups (all Au). There are 11 folder-based acquisition proxies. The original 344-image evaluation was supplemented with 54 recovered Au images; the combined analysis preserves both source results. Pilot images are excluded. The grouping does not establish independent physical specimens.
= HRTEM results
#table(columns: (2fr, 1fr, 1fr, 1fr), table.header([Metric], [Full common], [Patch common], [Patch native]), [Mean Dice], [#avg("full_image", "dice")], [#avg("patch_common", "dice")], [#avg("patch_native", "dice")], [Mean IoU], [#avg("full_image", "iou")], [#avg("patch_common", "iou")], [#avg("patch_native", "iou")], [Median Dice], [#f(m.full_image.metrics.dice.median)], [#f(m.patch_common.metrics.dice.median)], [#f(m.patch_native.metrics.dice.median)], [Mean precision], [#avg("full_image", "precision")], [#avg("patch_common", "precision")], [#avg("patch_native", "precision")], [Mean recall], [#avg("full_image", "recall")], [#avg("patch_common", "recall")], [#avg("patch_native", "recall")], [Empty predictions], [#m.full_image.empty_predictions], [#m.patch_common.empty_predictions], [#m.patch_native.empty_predictions])
#plot("01_overall", [Image-weighted mean Dice, IoU and recall for all 398 non-pilot images on the common grid. Higher patch recall accompanies lower overlap scores.])
Full-image inference has the higher mean Dice and IoU, while patch inference has the higher median Dice and recall. Native and common-grid patch means are close, but this does not imply equivalence at individual-pixel or particle level. Both approaches perform substantially worse than the archived EMPS model on its own test distribution.
#plot("03_dice_distribution", [Distribution of per-image Dice. The mean and median describe different aspects of a strongly heterogeneous distribution.])
#plot("04_paired_dice", [Paired common-grid Dice for each image. The diagonal represents equal performance.])
Patch inference wins on #s.overall.paired_dice.patch_wins images, full-image inference wins on #s.overall.paired_dice.full_wins and #s.overall.paired_dice.ties are tied. The median paired difference is positive (0.0143), while its mean is negative. Large full-image advantages in a subset of images outweigh more frequent smaller patch gains.
== Material and acquisition dependence
#table(columns: (1fr, 1fr, 1fr, 1fr), table.header([Material], [Images], [Full Dice], [Patch Dice]), ..("Au", "Ag", "CdSe").map(k => (k, str(s.material_counts.at(k)), f(s.by_material.at(k).methods.full_image.metrics.dice.mean), f(s.by_material.at(k).methods.patch_common.metrics.dice.mean))).flatten())
#plot("02_material_dice", [Material-specific common-grid Dice. Sample counts differ substantially across materials.])
Au accounts for 88.7% of the evaluation images. Full-image inference performs better on average for Au, while patch inference improves the Ag and CdSe means. CdSe has only eight non-pilot images, all from a pilot-represented group. The results cannot isolate material chemistry from support, contrast, size or acquisition conditions.
#plot("05_group_heatmap", [Mean Dice by folder-based acquisition group. Group heterogeneity is substantial.], w: 100%)
Patch inference has higher mean Dice in eight of eleven groups. Two Au groups with nominal 10 and 20 nm particles show especially large full-image advantages. Nominal size is confounded with acquisition group and is not a measured particle-level segmentation outcome.
== Aggregation and uncertainty
#table(columns: (2fr, 1fr, 1fr), table.header([Averaging convention], [Full Dice], [Patch Dice]), [Equal image weights], [#avg("full_image", "dice")], [#avg("patch_common", "dice")], [Equal material weights], [#f(s.material_macro_average.full_image.dice.mean)], [#f(s.material_macro_average.patch_common.dice.mean)], [Equal folder-group weights], [#f(s.acquisition_group_macro_average.full_image.dice.mean)], [#f(s.acquisition_group_macro_average.patch_common.dice.mean)])
#plot("10_averaging", [Ranking depends on whether images, materials or acquisition groups receive equal weight.])
The material-balanced ranking reverses because the small Ag and CdSe subsets receive the same weight as Au. Group-balanced averaging instead retains a full-image advantage. None of these estimands is universally preferable; the intended deployment distribution should determine the weighting.

A paired cluster bootstrap resamples the 11 folder groups with replacement, retaining all images in each sampled group. There are #u.replicates replicates with seed #u.seed. Image-weighted differences use all sampled images, whereas group-balanced differences average sampled group means. The percentile intervals below quantify uncertainty conditional on this grouping scheme.
#table(columns: (2fr, 1fr, 1.5fr), table.header([Patch minus full Dice], [Estimate], [95% interval]), [Image-weighted], [#f(u.image_weighted_difference)], [#f(u.image_weighted_interval.at(0)) to #f(u.image_weighted_interval.at(1))], [Group-balanced], [#f(u.group_balanced_difference)], [#f(u.group_balanced_interval.at(0)) to #f(u.group_balanced_interval.at(1))])
Both intervals include zero. The data do not establish superiority or equivalence. Leaving out each group in turn produces negative image-weighted differences (approximately −0.1260 to −0.0226). This supports directional robustness to single-group removal but does not establish statistical significance. With only eleven proxy groups, the bootstrap has limited inferential scope.
== Foreground prediction bias and computational cost
#plot("07_precision_recall", [Mean precision and recall. Precision excludes empty predictions: 226 full-image and 395 common-grid patch images contribute.])
#plot("08_failures", [Empty predictions and zero-overlap failures.])
#plot("11_foreground_bias", [Mean reference and predicted foreground fractions on the common grid.])
Reference foreground occupies about 4.75% of common-grid pixels on average. Full-image prediction occupies about 0.66%, whereas patch prediction occupies 42.88%. Full-image inference therefore tends toward underprediction and patch inference toward overprediction. Full-image precision is high conditional on nonempty predictions, but 172 images have no predicted foreground. Patch inference reduces empty predictions to three on the common grid but introduces extensive false positives. This trade-off explains why higher recall does not guarantee higher Dice.

The combined CPU evaluation processed 367758 patches. Recorded mean inference times were approximately 0.030 seconds for full-image and 10.78 seconds for patch inference per image, about 356 times higher for patch inference in this environment. These are implementation-specific timings, not hardware-independent benchmarks.
#plot("09_pilot_heldout", [Pilot and non-pilot performance. Pilot selection did not guarantee improvement on the larger evaluation population.])
= Qualitative analysis
Six diagnostic examples were selected from 32 available comparisons to illustrate distinct failure and success modes. They are intentionally selected and are not a statistically representative sample.
#figure(image(q + "07_Au_comparison.png", width: 82%), caption: [Au: strong full-image localization; patch inference provides a contrasting local-scale prediction.])
#figure(image(q + "09_Au_comparison.png", width: 82%), caption: [Au: diagnostic example showing a substantial full-image Dice advantage over patch inference for clustered nanoparticles. This example illustrates a failure mode rather than population-average performance.])
#figure(image(q + "12_Au_comparison.png", width: 82%), caption: [Au: both strategies fail to recover the reference mask adequately.])
#figure(image(q + "14_Au_comparison.png", width: 82%), caption: [Au: patch inference improves overlap relative to whole-image resizing.])
#figure(image(q + "20_Ag_comparison.png", width: 82%), caption: [Ag: patch inference detects foreground but also labels substantial background.])
#figure(image(q + "31_CdSe_comparison.png", width: 82%), caption: [CdSe: partial particle localization with patch inference; incomplete recovery remains.])
= Discussion
#if r.epochs == 3 and r.device == "cpu" [
  The three-epoch CPU demonstration model showed extensive foreground overprediction in the original live run. This illustrates the limitations of short-duration training. The live model is intended to demonstrate automated pipeline execution, whereas the archived 100-epoch model represents the extended research experiment.
]

The results indicate that retaining local image resolution is not sufficient to ensure successful transfer. Whole-image resizing can suppress fine detail but may also suppress high-frequency background texture and preserve broader spatial context. Patches may expose lattice fringes and support texture at scales unfamiliar to the model, leading to false positives. These are plausible explanations consistent with the observed biases, not experimentally isolated mechanisms. The contrast distribution, apparent particle size and receptive field may all contribute.

The apparent contradiction between the win count and the mean is resolved by considering effect magnitude and group composition. A method can improve many difficult images slightly while losing substantially on a smaller set of easier images. Reporting a single average without paired differences or material-specific results would conceal this behavior. The uncertainty analysis further shows why descriptive ranking should not be interpreted as a general statistical superiority claim.

For materials characterization, over-segmentation can inflate estimated projected particle area, whereas under-segmentation can omit particles. However, neither particle count nor size-distribution error was measured here. The current model is not validated for quantitative HRTEM metrology without further adaptation and task-specific assessment.
= Limitations and future work
The compact architecture, fixed preprocessing, single seed and limited training comparison restrict conclusions about optimal network design. The EMPS grouping heuristic does not prove acquisition independence. HRTEM pilot labels informed inference configuration; the pilot is small and material-balanced, whereas the non-pilot population is dominated by Au. The unseen-group subset contains only Au, so material and group novelty cannot be disentangled. Folder groups are proxies for acquisition dependence, not verified independent specimens. No HRTEM fine-tuning, calibration study, particle-instance metric or independent external replication was performed. Common-grid resizing can obscure native-scale detail. Fixed-polarity Otsu is a limited classical baseline. The bootstrap is exploratory given the small number of groups.

Future work should evaluate contrast-aware normalization, polarity-adaptive thresholding, augmentation across resolution and contrast, and multiscale networks that retain global context. Domain adaptation should use a separate development set and genuinely independent acquisition-level testing. Repeated seeds and controlled training-duration comparisons would improve uncertainty assessment. Instance segmentation and calibrated pixel scales should be evaluated against particle-level counts and size distributions before deployment. A larger, balanced external dataset would help separate material effects from acquisition effects.
= Conclusion
The selected EMPS run achieved mean Dice #f(r.test_metrics.unet.dice) and mean IoU #f(r.test_metrics.unet.iou). The archived optimized model achieved Dice #f(g.test_metrics.unet.dice) on EMPS but transferred poorly to HRTEM. On 398 non-pilot images, full-image inference had the higher image-weighted mean Dice, while patch inference improved most individual images and had the higher material-balanced mean. Opposing foreground biases and heterogeneous acquisition groups explain the descriptive trade-off; the paired bootstrap intervals do not establish superiority. The project demonstrates the importance of evaluating segmentation under domain shift with multiple aggregation conventions, explicit controls and reproducible provenance.
= References
[1] Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics, 9, 62–66. #link("https://doi.org/10.1109/TSMC.1979.4310076")[doi:10.1109/TSMC.1979.4310076].

[2] Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI, 234–241. #link("https://doi.org/10.1007/978-3-319-24574-4_28")[doi:10.1007/978-3-319-24574-4_28].

[3] Kingma, D. P., and Ba, J. (2015). Adam: A method for stochastic optimization. ICLR. #link("https://arxiv.org/abs/1412.6980")[arXiv:1412.6980].

[4] Dice, L. R. (1945). Measures of the amount of ecologic association between species. Ecology, 26, 297–302. #link("https://doi.org/10.2307/1932409")[doi:10.2307/1932409].

[5] Yildirim, B., and Cole, J. M. (2021). Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification. Journal of Chemical Information and Modeling, 61, 1136–1149. #link("https://doi.org/10.1021/acs.jcim.0c01455")[doi:10.1021/acs.jcim.0c01455]. EMPS source repository: #link("https://github.com/by256/emps")[github.com/by256/emps].

[6] Sytwu, K., Rangel DaCosta, L., and Scott, M. (2023). Segmented high-resolution transmission electron microscopy images of nanoparticles. Dryad. #link("https://doi.org/10.7941/D1SP93")[doi:10.7941/D1SP93]; #link("https://github.com/ScottLabUCB/HRTEM-Generalization")[source repository].

[7] Cho, M. G., and Scott, M. (2025). Transmission electron microscopy images and deep learning-predicted segmentation for statistical analysis of cobalt oxide nanoparticles. Zenodo. #link("https://doi.org/10.5281/zenodo.14927582")[doi:10.5281/zenodo.14927582]. #link("https://zenodo.org/records/14927582")[Dataset record].

[8] Sytwu, K., Rangel DaCosta, L., and Scott, M. (2024). Generalization Across Experimental Parameters in Neural Network Analysis of High-Resolution Transmission Electron Microscopy Datasets. Microscopy and Microanalysis, 30. #link("https://doi.org/10.1093/micmic/ozae001")[doi:10.1093/micmic/ozae001].

= Appendix: additional results and reproducibility
#plot("02_material_iou", [Material-specific common-grid IoU.])
#plot("06_nominal_size", [Performance by nominal particle size. Nominal metadata and acquisition conditions are confounded.])

The repository uses Python 3.11.18, CPU PyTorch 2.15.0, NumPy 2.4.6, Pandas 3.1.1, Pillow 13.0.0, Matplotlib 3.11.2, Safetensors 0.8.0, h5py 3.16.0, scikit-image 0.26.0, ncempy 1.17 and Typst 0.13.1 in the tested CPU container. GPU training was conducted separately. The live pipeline regenerates EMPS results and figures; archived HRTEM results are not recomputed by report compilation. The original and supplementary inference outputs, manifests, configuration and source provenance are retained separately.

#table(columns: (1.2fr, 2.5fr), table.header([Command], [Purpose]), [`just`], [Data preparation, live training and report], [`just full`], [Extended training], [`just report`], [Compile current live results], [`just reproduce`], [Compile archived research report], [`just check`], [Tensor validation])

#align(left)[Verified SHA-256 fingerprints of archived artifacts:]
#text(size: 8pt)[
GPU checkpoint: `9cc32a686193ac69a00effff8743f0e46439c1da57a5445db3386ea888dfb14d`

Combined results: `27c95e088385293d0ccde9aac2b049bf0a253a0d4cb890728d11d191fbc1bc61`

Combined manifest: `ec92c0ae7f495e318f3dfaf865fcccdc969d9d7aec524849c37a221c335dcb76`
]
