# Dataset Attribution and Third-Party Rights

This academic project uses three externally sourced electron
microscopy datasets. Ownership of the original datasets remains
with their respective creators or rights holders, where applicable.

## 1. Electron Microscopy Particle Segmentation (EMPS)

Authors: B. Yildirim and J. M. Cole (2021).

Publication:
Bayesian Particle Instance Segmentation for Electron
Microscopy Image Quantification.

https://doi.org/10.1021/acs.jcim.0c01455

Dataset repository:
https://github.com/by256/emps

The upstream repository lists an MIT license.
Individual microscopy images may be subject to additional
third-party rights.

EMPS is used for supervised U-Net training, validation,
held-out testing and baseline comparisons.

## 2. High-Resolution Transmission Electron Microscopy (HRTEM)

Authors: Katherine Sytwu, Luis Rangel DaCosta and Mary Scott (2023).

Dataset:
Segmented high-resolution transmission electron microscopy
images of nanoparticles.

https://doi.org/10.7941/D1SP93

Associated publication:
https://doi.org/10.1093/micmic/ozae001

Dryad publishes research datasets under the Creative Commons
Zero (CC0) Public Domain Dedication.

https://creativecommons.org/publicdomain/zero/1.0/

HRTEM is used for external evaluation of the frozen EMPS-trained
model and comparison of full-image and patch-based inference.

## 3. Cobalt Oxide Nanoparticle Dataset

Authors: Min Gee Cho and Mary Scott (2025).

Dataset:
Transmission electron microscopy images and deep Learning-predicted
segmentation for statistical analysis of cobalt oxide nanoparticles.

https://doi.org/10.5281/zenodo.14927582

This dataset is used for ETL and database integration only.
No model performance is claimed for this dataset.

## Redistribution and Research Artifacts

Raw datasets are excluded from Git and acquired from their
original sources through the automated pipeline.

Third-party microscopy images and annotations retain their
applicable rights and licensing conditions.

This project does not claim ownership of third-party microscopy
images or grant additional rights to redistribute them.

The original sources should be consulted before further
redistribution or commercial use.

## EMPS qualitative figure source attribution

The locally reconstructed qualitative prediction figure
uses the following two held-out EMPS images:

- 0384c4e782.png:
  https://doi.org/10.1016/j.ceramint.2019.10.198
  Original figure locator: gr1.

- 04dbda93f9.png:
  https://doi.org/10.1016/j.porgcoat.2019.05.018
  Original figure locator: gr1.

Explicit public redistribution permission for these
original micrographs has not been established.

The qualitative comparison is therefore reconstructed
locally from the acquired dataset and frozen model
checkpoint rather than distributed as a tracked figure.
