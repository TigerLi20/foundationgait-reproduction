# FoundationGait Table 3 verification on CASIA-B

Target: WebGait-2M pretrained FoundationGait rows in
https://arxiv.org/pdf/2512.00691v3, Table 3.

## Measured Rank-1 accuracy (%)

| Model | Condition | Paper | Measured | Difference (percentage points) |
| --- | --- | ---: | ---: | ---: |
| 0.03B | Normal walking (NM) | 92.0 | 92.02 | +0.02 |
| 0.03B | Carrying a bag (BG) | 72.9 | 72.94 | +0.04 |
| 0.03B | Changed clothing (CL) | 39.4 | 39.39 | -0.01 |
| 0.13B | Normal walking (NM) | 94.0 | 94.02 | +0.02 |
| 0.13B | Carrying a bag (BG) | 75.4 | 75.46 | +0.06 |
| 0.13B | Changed clothing (CL) | 40.2 | 40.14 | -0.06 |

**All three 0.03B measurements match the paper when rounded to its reported
one-decimal precision.** All 0.13B measurements are within **0.06 percentage
points** of Table 3. Its BG and CL measurements round to 75.5 and 40.1,
respectively, so they do not exactly reproduce the paper's one-decimal entries
75.4 and 40.2. The cause of these residual differences has not been isolated.
The measurements were preserved without changing data, model weights or the
evaluation protocol to obtain a closer match.

The requested released-checkpoint evaluation of both model sizes on CASIA-B
is complete. Gait3D remains optional; no Rank-5 claim has been tested because
Table 3 reports only Rank-1 for CASIA-B.

## Method and scope

- Evaluated the authors' released pretrained checkpoints without any training
  or downstream fine-tuning.
- Used repository commit `4d228e154ae6f7473db49e0ef33493be0c137601` with original
  model and evaluation code unchanged.
- Followed the official split: 74 training subjects and 50 test subjects (075–124).
- Used original-resolution public CASIA-B silhouettes and upstream preprocessing.
- Used 5485 nonempty test sequences and 446551 frames. The nominal 5500 slots
  include 14 absent raw slots and one additional sequence with no retained frames.
  Their exact identities were recorded before measuring accuracy. No missing data
  were invented or filled, and no samples were selected based on model performance.
- Kept frames in sequence order (up to 720), used half-precision (FP16), and
  compared features by Euclidean distance. References: nm-01–04; queries: nm-05/06, bg-01/02, cl-01/02.
- Compared queries against one reference view at a time, skipped same-angle
  comparisons, and averaged accuracy across the eleven query views.
- CASIA-B Table 3 reports NM/BG/CL Rank-1, not Rank-5.

## Data provenance

The README's official archive host was unreachable. The original-resolution
copy came from https://www.kaggle.com/datasets/yeeandres/casiagdb, version 1.
Its checksum, metadata and absent slots are recorded in `evidence/CASIA-B-source.json`
and `casiab_reference.json`.

An independently resized public mirror has the same test frame counts and
array dimensions; 4179 sequences are pixel-identical. Ten examined differing
sequences each differ at only 1–4 pixels by one 8-bit intensity level, consistent
with resizing-rounding differences. It also matches the paper's total frame and
training-sequence counts. No official checksum was available to establish exact
identity with the authors' archive. The user accepted this dataset version for
the evaluation.

## Reproducibility evidence

0.03B job: **8843533**, OSCAR `gpu2108`, NVIDIA RTX 3090.
Remote run: `/oscar/scratch/tfli/foundationgait/runs/CASIA-B-zeroshot-8843533`.
Small evidence files, including the evaluation log, config, result JSON, package
versions, dataset validation and checkpoint hashes, are copied under
`evidence/CASIA-B-zeroshot-8843533/`. Full source snapshots and large inputs
remain on OSCAR. See `README.md` for launch commands.

0.13B job: **8843799**, OSCAR `gpu2113`, NVIDIA RTX 3090.
Remote run: `/oscar/scratch/tfli/foundationgait/runs/CASIA-B-zeroshot013-8843799`.
Its equivalent small evidence files are under `evidence/CASIA-B-zeroshot013-8843799/`.
Both runs used the same dataset reference and FP16 configuration.
