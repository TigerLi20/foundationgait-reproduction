# Execution status — November 17, 2026

**Complete.** All final preprocessing, extraction, fusion and reference-evaluation
jobs exited with code 0. See [RESULTS.md](RESULTS.md) for results, intervals and
limits. The main OSCAR workflow spanned 16:34–17:20 EST (about 46 minutes with overlap
and queueing). Both encoders were frozen. Each fusion head learned eleven camera
logits using 60 fitting identities and 14 validation identities; the 50 test
identities were reserved for evaluation. Three training seeds were completed.

Durable OSCAR report, source, trained heads and small evidence:
`/users/tfli/multiview-results/2026-11-17/9246058`.
Large data, checkpoints and feature caches remain under
`/oscar/scratch/tfli/foundationgait`.
The local copy of final evidence is `evidence/final-report-9246058/` (about 3.7 MB).

Final job record:

| Job | Result |
| --- | --- |
| 9244279 | CASIA-B training data prepared |
| 9244328 / 9244329 | 0.03B / 0.13B features extracted; historical baseline checks passed |
| 9245574 / 9244453 | 0.03B / 0.13B fusion fitting and test completed |
| 9244501 | Authorized Gait3D archive downloaded and preprocessed; official test split validated |
| 9244565 / 9244566 / 9244567 | Gait3D pretrained 0.03B / pretrained 0.13B / fine-tuned 0.03B evaluations completed |
| 9245966 / 9245967 | Released GaitBase CASIA-B / Gait3D evaluations completed |
| 9246058 | Report, plots and per-camera CSVs assembled in durable OSCAR home storage |

The initial fusion job 9244452 failed before fitting because of a validation
gallery gap; the corrected run is 9245574. That failed run is preserved for audit.
Two superseded pending report jobs were cancelled and replaced with 9246058.

## Original launch record and subsequent corrections

User authorized running the experiment after receiving the estimate of 1–3 hours
active runtime plus Slurm queue time. All downloads and compute run on OSCAR.

Workspace: `/oscar/scratch/tfli/foundationgait`.
Source: `OpenGait/reproduction/multiview/` within that workspace.

Initial Slurm jobs:

| Job | Action | Dependency |
| --- | --- | --- |
| 9244279 | Prepare CASIA-B training subjects | None |
| 9244328 | Extract frozen 0.03B CASIA-B embeddings | 9244279 |
| 9244329 | Extract frozen 0.13B CASIA-B embeddings | 9244279 |
| 9244452 | Fit and test 0.03B camera weights | 9244328 |
| 9244453 | Fit and test 0.13B camera weights | 9244329 |
| 9244501 | Download/preprocess approved Gait3D silhouettes | None |
| 9244565 | Official Gait3D pretrained 0.03B evaluation | 9244501 |
| 9244566 | Official Gait3D pretrained 0.13B evaluation | 9244501 |
| 9244567 | Official Gait3D released fine-tuned 0.03B evaluation | 9244501 |

CASIA-B training archive inventory: 8,107 sequences and 671,012 original frames.
Its source SHA256 matched the previously accepted audited original-resolution
mirror. Test PKLs and official split files are unchanged.

Final metrics are not available in this initial status record. Use completed run
artifacts and `RESULTS.md`, once generated, for results; queue submission or
synthetic correctness checks are not recognition results.

Execution updates:

- CASIA-B preparation and 0.03B extraction completed. The current upstream
  baseline is NM 92.01818%, BG 72.93555%, CL 39.40000%; CL differs by 0.01 pp
  from the saved RTX 3090 result and passed the predefined 0.02 pp tolerance.
- First fusion job 9244452 stopped before fitting when validation subject 068
  lacked all gallery references at 126 degrees. The evaluator now preserves
  those queries as failures for every method, matching upstream behavior;
  training triplets require a real positive reference. A synthetic coverage
  check verifies that absent enrollment does not silently remove queries.
- Replacement 0.03B fusion job: 9245574. The failed run is retained for auditing.
- The first report dependency job was cancelled and replaced to depend on the
  corrected fusion run. Both report jobs only assemble small evidence files.
