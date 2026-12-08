#import "theme.typ": *

#show: theme

#let p1 = json("../artifacts/phase1_report_data.json")
#let md = json("../artifacts/report_data.json")

#let multi = "../experiments/multidomain_finetuning/analysis/figures/"
#let hrtem = "../experiments/hrtem_combined_evaluation/analysis/hrtem_figures/"

#let avg(method, metric) = {
  p1.hrtem.overall.methods.at(method).metrics.at(metric).mean
}

#let best = md.ranking.macro_dice.models.first()
#let best-model = md.methods.at(best)

#let improvement = md.comparisons.D_vs_C.macro_dice.relative_percent

// SLIDE 1 — Title

#v(0.55in)

#text(size: 17pt, weight: "bold", fill: teal)[
  GENERATIVE DESIGN IN MATERIALS SCIENCE
]

#v(18pt)

#text(size: 37pt, weight: "bold")[
  Cross-Dataset Generalization and Multi-Domain
  Learning for Nanoparticle Segmentation in
  Transmission Electron Microscopy
]

#v(15pt)

#subtitle[
  A Comparative Study of Inference Strategies
  and Multi-Domain Training
]

#v(25pt)

#text(size: 24pt, weight: "bold")[Shanza Nusrat]

Ph.D. Student, Materials Science and Engineering

University of Central Florida

#pagebreak()

// SLIDE 2 — Motivation

#slide-title[Introduction and Research Motivation]

#grid(
  columns: (1fr, 1fr),
  gutter: 22pt,
  [
    - TEM reveals nanoparticle morphology and microstructure.
    - Manual particle annotation is time-consuming.
    - Variable contrast and background texture complicate segmentation.
    - Automated segmentation supports quantitative materials characterization.
  ],
  [
    #image(
      multi + "fig20_cross_domain_overview.png",
      width: 100%,
      height: 3.1in,
      fit: "contain",
    )
    #subtitle[Examples from the three microscopy domains.]
  ],
)

#v(14pt)

#highlight[
  Research focus: accurate binary foreground segmentation
  across different microscopy datasets.
]

#pagebreak()

// SLIDE 3 — Objectives

#slide-title[Research Problem and Objectives]

*Research problem*

Models trained on one microscopy dataset may perform poorly
when imaging conditions, materials and particle morphology change.

#v(12pt)

*Research objectives*

- Establish conventional and learned segmentation baselines.
- Investigate frozen U-Net transfer to HRTEM.
- Compare full-image and overlapping patch inference.
- Evaluate multi-domain learning against EMPS-only fine-tuning.
- Investigate pretrained DINOv2 for improved segmentation.

#pagebreak()

// SLIDE 4 — Datasets

#slide-title[Datasets and Data Engineering]

#grid(
  columns: (1.2fr, 1fr),
  gutter: 24pt,
  [
    #table(
      columns: (1.4fr, 1fr),
      inset: 10pt,
      stroke: 0.6pt + muted,
      fill: (x, y) => if y == 0 { pale },
      [*Dataset*], [*Records*],
      [EMPS], [465],
      [HRTEM], [407],
      [Co₃O₄], [256],
      [*Total*], [*1128*],
    )

    #v(14pt)

    #subtitle[
      EMPS: electron microscopy images and instance masks.

      HRTEM: DM3 images and binary PNG masks.

      Co₃O₄: HDF5 microscopy arrays.
    ]
  ],
  [
    *ETL workflow*

    - Dataset retrieval and auditing
    - Unified SQLite database
    - Grayscale normalization
    - Binary mask conversion
    - Group-aware dataset splitting
    - Tensor generation
  ],
)

#pagebreak()

// SLIDE 5 — Methodology

#slide-title[Overall Experimental Methodology]

#grid(
  columns: (1fr, 1fr),
  gutter: 22pt,
  [
    #highlight[Phase I: Cross-dataset transfer]

    - Train compact U-Net on EMPS.
    - Freeze trained model weights.
    - Compare full-image and patch inference.
    - Evaluate #p1.hrtem.held_out_images non-pilot HRTEM images.
  ],
  [
    #highlight[Phase II: Multi-domain learning]

    - Model A: Original U-Net
    - Model B: EMPS-only fine-tuning
    - Model C: Multi-domain fine-tuning
    - Model D: DINOv2 + CNN decoder
    - Common test set: #md.test_records records
  ],
)

#v(18pt)

#align(center)[
  *Evaluation metrics*

  #grid(
    columns: (1fr, 1fr),
    align: center,
    [$ "Dice" = (2 T P)/(2 T P + F P + F N) $],
    [$ "IoU" = (T P)/(T P + F P + F N) $],
  )
]

#pagebreak()

// SLIDE 6 — Phase I

#slide-title[Phase I: Frozen U-Net Transfer]

#grid(
  columns: (1fr, 1.25fr),
  gutter: 20pt,
  [
    #metric(
      fmt(p1.gpu.unet.dice),
      "In-domain EMPS Dice",
    )

    #v(12pt)

    #table(
      columns: (1.6fr, 1fr),
      inset: 8pt,
      [*HRTEM inference*], [*Dice*],
      [Full image], [#fmt(avg("full_image", "dice"))],
      [Overlapping patches], [#fmt(avg("patch_common", "dice"))],
    )

    #v(12pt)

    #subtitle[
      Identical trained weights; common evaluation grid.

      Compact U-Net: 29,617 parameters.

      Encoder, bottleneck, decoder and skip connections.
    ]
  ],
  [
    #image(
      hrtem + "01_overall.png",
      width: 100%,
      height: 3.6in,
      fit: "contain",
    )
  ],
)

#highlight[
  Preserving local resolution alone did not resolve domain shift.
]

#subtitle[
  Group-bootstrap 95% interval for patch minus full-image Dice:
  (#fmt(p1.uncertainty.image_weighted_interval.at(0)),
  #fmt(p1.uncertainty.image_weighted_interval.at(1))).
]


#pagebreak()

// SLIDE 7 — Phase II

#slide-title[Phase II: Multi-Domain Learning]

#table(
  columns: (0.65fr, 2fr, 2fr),
  inset: 12pt,
  stroke: 0.6pt + muted,
  fill: (x, y) => if y == 0 { pale },
  [*Model*], [*Architecture*], [*Training strategy*],
  [A], [Compact U-Net], [Original EMPS checkpoint],
  [B], [Compact U-Net], [EMPS-only fine-tuning],
  [C], [Compact U-Net], [Multi-domain fine-tuning],
  [D], [DINOv2 + CNN decoder], [Frozen encoder; trainable decoder],
)

#v(20pt)

#grid(
  columns: (1fr, 1fr, 1fr),
  metric(str(md.domain_counts.EMPS), "EMPS test records"),
  metric(str(md.domain_counts.HRTEM), "HRTEM test records"),
  metric(str(md.domain_counts.Co3O4), "Co₃O₄ test records"),
)

#v(12pt)

#subtitle[
  Group-aware partitions and identical held-out evaluation
  records across all four models.

  Training (B–D): Adam, learning rate 0.0001,
  BCE + soft Dice loss, batch size 12,
  #md.training.D.completed_epochs epochs.
]

#pagebreak()

// SLIDE 8 — DINOv2

#slide-title[Pretrained DINOv2 Architecture]

#let stage(title, description) = block(
  width: 100%,
  fill: pale,
  radius: 6pt,
  inset: 14pt,
  align(center)[
    #text(size: 21pt, weight: "bold", fill: teal, title)
    #v(8pt)
    #text(size: 16pt, description)
  ],
)

#grid(
  columns: (1fr, auto, 1fr, auto, 1fr),
  gutter: 10pt,
  align: horizon,
  stage("TEM input", [256 × 256 grayscale patch]),
  [→],
  stage("Frozen DINOv2", [ViT-S/14 pretrained encoder]),
  [→],
  stage("CNN decoder", [Trainable pixel-level segmentation]),
)

#v(20pt)

- Grayscale replicated into three channels.
- Input padded to 266 × 266 pixels.
- Encoder produces 19 × 19 spatial feature tokens.
- Decoder reconstructs the binary segmentation mask.

#v(10pt)

#highlight[
  Pretrained visual features are retained while the decoder
  learns the microscopy segmentation task.
]

#pagebreak()

// SLIDE 9 — Quantitative results

#slide-title[Held-Out Quantitative Performance]

#grid(
  columns: (2fr, 1fr),
  gutter: 16pt,
  [
    #image(
      multi + "fig02_macro_performance.png",
      width: 100%,
      height: 3.15in,
      fit: "contain",
    )
  ],
  [
    #metric(fmt(best-model.macro_dice), "Best-model macro Dice")
    #v(12pt)
    #metric(fmt(best-model.macro_iou), "Best-model macro IoU")
    #v(12pt)
    #align(center)[
      #text(size: 24pt, weight: "bold", fill: teal)[
        #str(calc.round(improvement, digits: 2))%
      ]
      #linebreak()
      #subtitle[Relative Dice change: D vs C]
    ]
  ],
)

#highlight[
  Highest observed macro Dice: #best-model.label
]

#subtitle[
  Negative control: all-background prediction.
  Classical comparator: Otsu thresholding.

  Positive control: ground-truth identity
  (metric sanity check, not a practical predictor).
]

#pagebreak()

// SLIDE 10 — Qualitative and domain results

#slide-title[Cross-Domain Segmentation Performance]

#grid(
  columns: (1.35fr, 1fr),
  gutter: 16pt,
  [
    #image(
      multi + "fig20_cross_domain_overview.png",
      width: 100%,
      height: 4.6in,
      fit: "contain",
    )
  ],
  [
    #text(size: 18pt, weight: "bold")[Mean Dice by domain]

    #v(8pt)

    #set text(size: 15pt)

    #table(
      columns: (0.65fr, 1fr, 1fr, 1fr),
      inset: 6pt,
      align: center,
      fill: (x, y) => if y == 0 or y == 4 { pale },
      [*Model*], [*EMPS*], [*HRTEM*], [*Co₃O₄*],
      ..md.model_order.map(id => (
        id,
        fmt(md.methods.at(id).domains.EMPS.dice),
        fmt(md.methods.at(id).domains.HRTEM.dice),
        fmt(md.methods.at(id).domains.Co3O4.dice),
      )).flatten(),
    )

    #v(12pt)

    Model C versus Model B:

    HRTEM: #fmt(
      md.methods.C.domains.HRTEM.dice -
      md.methods.B.domains.HRTEM.dice
    ) absolute Dice change.

    #v(8pt)

    #subtitle[
      Examples selected from fixed test-record positions.
    ]
  ],
)

#pagebreak()

// SLIDE 11 — Conclusion

#slide-title[Conclusions and Future Work]

- Frozen U-Net transfer revealed substantial domain-shift limitations.
- Multi-domain training changed performance differently across datasets.
- #best-model.label achieved the highest observed macro Dice of
  #fmt(best-model.macro_dice).
- Reproducibility: Python analysis → JSON and figures
  → Typst presentation → PDF.

#v(12pt)

*Limitations and future work*

- Single training seed and limited independent acquisition groups.
- Architecture, capacity and pretraining effects are not isolated.
- Independent laboratory validation and particle-level analysis are needed.

#pagebreak()

// SLIDE 12 — References

#slide-title[Selected References]

#set text(size: 16pt)

- Otsu, N. (1979). A threshold selection method from gray-level histograms. IEEE Transactions on Systems, Man, and Cybernetics.
- Ronneberger et al. (2015). U-Net: Convolutional networks for biomedical image segmentation. MICCAI.
- Yildirim and Cole (2021). Bayesian Particle Instance Segmentation for Electron Microscopy Image Quantification. JCIM.
- Sytwu et al. (2024). Generalization Across Experimental Parameters in Neural Network Analysis of HRTEM Datasets. Microscopy and Microanalysis.
- Cho and Scott (2025). Cobalt oxide nanoparticle microscopy and segmentation dataset. Zenodo.
- Oquab et al. (2024). DINOv2: Learning Robust Visual Features without Supervision. TMLR.

#v(12pt)

#text(size: 22pt, weight: "bold", fill: teal)[Thank you]

#link("https://github.com/shanzanusrat11-arch/tem-segmentation-project")[
  Project GitHub repository
]
