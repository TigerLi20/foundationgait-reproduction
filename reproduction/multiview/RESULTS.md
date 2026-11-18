# Multi-camera fusion results

All downloads, preprocessing, feature extraction, fitting and evaluation ran on OSCAR.
Encoders were frozen; only eleven shared camera logits were fitted. Test identities
075–124 were excluded from fitting and validation. No result is synthetic.

Camera weights were fitted on subjects 001–060, with 061–074 used only for
validation and 075–124 used for testing (60 / 14 / 50 subjects). The original
FoundationGait inference path, including horizontal body-part pooling, was kept;
its strip-based backbone pretraining procedure was not rerun.

Each fused probe combines cameras from one subject, condition and walking take.
The gallery retains separate NM-01–04 sequences at one angle; probes are
NM-05/06, BG-01/02 and CL-01/02. Every contributing probe camera differs from
the gallery angle. All 495 two-camera and 1,320 three-camera configurations
were evaluated. The single-view comparisons use the same eligible walks.

The main OSCAR workflow ran from 16:34 to 17:20 EST on November 17, 2026, about 46 minutes
including overlapping jobs and queue waits. Each model's fusion fitting and
evaluation took about 30 seconds; preprocessing and feature extraction dominated.
Large datasets, checkpoints and feature caches remain on OSCAR. The durable
report and trained heads are in `/users/tfli/multiview-results/2026-11-17/9246058`.

## FoundationGait 0.03B

| Probe cameras | Method | NM Rank-1 | BG Rank-1 | CL Rank-1 |
| --- | --- | ---: | ---: | ---: |
| 1 | Original upstream evaluator | 92.02% | 72.94% | 39.40% |
| 1 | Matched single views | 92.02% | 72.94% | 39.40% |
| 2 | Matched single views | 92.02% | 72.98% | 39.40% |
| 2 | Equal embedding average | 96.72% | 82.19% | 42.11% |
| 2 | Equal distance average | 96.87% | 82.63% | 42.46% |
| 2 | Learned weights (mean of 3 seeds) | 96.80% | 82.28% | 42.32% |
| 3 | Matched single views | 92.02% | 73.02% | 39.40% |
| 3 | Equal embedding average | 98.18% | 85.73% | 43.09% |
| 3 | Equal distance average | 98.40% | 86.30% | 43.53% |
| 3 | Learned weights (mean of 3 seeds) | 98.23% | 85.74% | 43.36% |

Matched single-view rows are recalculated on each camera group’s eligible walks.
They are means of individual-camera accuracies, not an ensemble. The learned row
averages the accuracies of three independently fitted heads, not their predictions.

| Cameras | Learned gain vs matched single (NM / BG / CL), pp | Gain vs equal embedding average, pp |
| --- | --- | --- |
| 2 | +4.78 / +9.30 / +2.92 | +0.07 / +0.10 / +0.21 |
| 3 | +6.22 / +12.72 / +3.96 | +0.05 / +0.01 / +0.27 |

| Cameras | Condition | Learned gain vs single, 95% interval (pp) | Learned gain vs equal mean, 95% interval (pp) |
| --- | --- | --- | --- |
| 2 | NM | [+3.48, +6.12] | [+0.04, +0.12] |
| 2 | BG | [+7.50, +10.98] | [-0.02, +0.23] |
| 2 | CL | [+1.42, +4.51] | [+0.06, +0.38] |
| 3 | NM | [+4.50, +8.05] | [+0.00, +0.10] |
| 3 | BG | [+10.23, +15.10] | [-0.11, +0.13] |
| 3 | CL | [+1.91, +6.19] | [+0.13, +0.41] |

Intervals resample probe subjects while keeping the gallery fixed.
Camera configurations and both takes stay within each subject cluster.

| Seed | Steps run | Selected step | Validation mean Rank-1 |
| --- | ---: | ---: | ---: |
| 1 | 500 | 300 | 89.72% |
| 2 | 2000 | 1600 | 89.72% |
| 3 | 500 | 100 | 89.45% |

Fusion fitting/evaluation runtime: 0.5 minutes.

## FoundationGait 0.13B

| Probe cameras | Method | NM Rank-1 | BG Rank-1 | CL Rank-1 |
| --- | --- | ---: | ---: | ---: |
| 1 | Original upstream evaluator | 94.02% | 75.46% | 40.14% |
| 1 | Matched single views | 94.02% | 75.46% | 40.14% |
| 2 | Matched single views | 94.02% | 75.47% | 40.14% |
| 2 | Equal embedding average | 97.60% | 83.92% | 42.12% |
| 2 | Equal distance average | 97.71% | 84.22% | 42.41% |
| 2 | Learned weights (mean of 3 seeds) | 97.71% | 84.01% | 42.40% |
| 3 | Matched single views | 94.02% | 75.48% | 40.14% |
| 3 | Equal embedding average | 98.66% | 86.77% | 42.81% |
| 3 | Equal distance average | 98.82% | 87.29% | 43.19% |
| 3 | Learned weights (mean of 3 seeds) | 98.71% | 86.80% | 43.17% |

Matched single-view rows are recalculated on each camera group’s eligible walks.
They are means of individual-camera accuracies, not an ensemble. The learned row
averages the accuracies of three independently fitted heads, not their predictions.

| Cameras | Learned gain vs matched single (NM / BG / CL), pp | Gain vs equal embedding average, pp |
| --- | --- | --- |
| 2 | +3.69 / +8.54 / +2.26 | +0.12 / +0.08 / +0.28 |
| 3 | +4.69 / +11.33 / +3.04 | +0.05 / +0.03 / +0.36 |

| Cameras | Condition | Learned gain vs single, 95% interval (pp) | Learned gain vs equal mean, 95% interval (pp) |
| --- | --- | --- | --- |
| 2 | NM | [+2.46, +5.05] | [+0.05, +0.20] |
| 2 | BG | [+6.97, +10.12] | [-0.09, +0.24] |
| 2 | CL | [+0.83, +3.77] | [+0.06, +0.53] |
| 3 | NM | [+3.09, +6.45] | [-0.00, +0.12] |
| 3 | BG | [+9.17, +13.45] | [-0.13, +0.20] |
| 3 | CL | [+1.01, +5.09] | [+0.07, +0.70] |

Intervals resample probe subjects while keeping the gallery fixed.
Camera configurations and both takes stay within each subject cluster.

| Seed | Steps run | Selected step | Validation mean Rank-1 |
| --- | ---: | ---: | ---: |
| 1 | 500 | 200 | 89.72% |
| 2 | 2000 | 900 | 90.04% |
| 3 | 500 | 300 | 89.77% |

Fusion fitting/evaluation runtime: 0.5 minutes.

## Standard Gait3D checkpoint evaluations

| Setting | Published R1 / R5 | Measured R1 / R5 | Measured mAP / mINP |
| --- | --- | --- | --- |
| Pretrained 0.03B | 41.1 / 59.0 | 41.10 / 59.00 | 30.03 / 18.00 |
| Pretrained 0.13B | 48.0 / 66.5 | 48.00 / 66.50 | 36.42 / 22.05 |
| Gait3D fine-tuned 0.03B | 77.7 / 89.6 | 77.70 / 89.60 | 71.13 / 52.04 |
| GaitBase (dataset-supervised) | 64.6 / — | 64.60 / 81.60 | 55.31 / 36.75 |

## Additional OpenGait CASIA-B reference

| Released supervised model | Published NM / BG / CL | Measured NM / BG / CL |
| --- | --- | --- |
| GaitBase | 97.6 / 94.0 / 77.4 | 97.89 / 93.87 / 77.01 |

The CASIA-B GaitBase differences are +0.29 / -0.13 / -0.39 percentage points;
their cause was not isolated. These measured values were preserved.

GaitBase uses dataset-supervised training, unlike the frozen zero-shot FoundationGait
encoders used for fusion. This is a reference benchmark, not a controlled estimate
of fusion gain. A fused multi-camera query also has more observations than a
single-view published benchmark.

Gait3D uses its official fixed single-probe/tracklet-gallery protocol.
No synchronized Gait3D fusion was attempted: common-clock camera groups were not established.

## Limits

- More cameras supply more observations. This run does not isolate angular diversity from total frame count.
- Only global camera weights were learned; the encoder was not fine-tuned for fused inputs.
- The learned fusion system uses CASIA-B training labels; only its frozen encoder is zero-shot. Equal averaging uses no new training labels.
- Full-sequence, raw-feature fusion only; normalization and concatenation were not evaluated.
- CASIA-B uses the previously accepted audited mirror, with its recorded missing sequences.
- These results do not establish a new state of the art under an unchanged single-view input budget.

Published reference sources: [FoundationGait](https://arxiv.org/html/2512.00691v3),
[OpenGait model zoo](https://github.com/ShiqiYu/OpenGait/blob/master/docs/1.model_zoo.md).
Released checkpoint revisions and SHA256 hashes are recorded in the JSON evidence.

![Fusion gain over matched single views](fusion-gains.png)
