# CASIA-B multi-camera fusion on OSCAR

All numerical work and full data/checkpoint downloads run on allocated OSCAR
compute nodes. The Mac is used for editing and receiving small result artifacts.
The implementation does not modify upstream model, loader or metric code.

`prepare_training.sbatch` extracts subjects 001–074 from the retained,
SHA256-verified CASIA-B archive and applies upstream silhouette preprocessing.
Training outputs are separate from the previously audited test PKLs.

`extract.sbatch` strictly loads a released frozen FoundationGait checkpoint and
writes sequence features with metadata. A derived inference partition covers all
124 subjects; the official split file is never edited. The extraction job checks
the original test subset against the historical upstream Rank-1 scores before
marking the feature cache complete.

`experiment.sbatch` runs algebra/metric/missing-view correctness checks, fits only
eleven camera logits on subjects 001–060, selects stopping points on subjects
061–074, and evaluates subjects 075–124. It uses three seeds. Training runs for
500 steps, extending to 2,000 only when validation chooses an improving checkpoint
at step 400 or later. A validation choice of step zero retains equal weights.
The learned fusion system uses CASIA-B labels and is not itself zero-shot; the
recognition encoder remains the released pretrained encoder. Equal averaging
requires no fitting or new identity labels.

All unordered camera pairs/triples are tested against every disjoint gallery
angle. The gallery keeps NM-01–04 embeddings separate. Queries use NM-05/06,
BG-01/02 and CL-01/02. Every fusion comparison uses complete camera groups;
constituent single-view results use the exact same eligible query takes.
If an identity has no reference at a gallery angle, its queries remain failures
for all methods, matching the upstream evaluator; they are not silently excluded.
Training triplets require an actual positive reference and skip unavailable ones.

The custom comparisons consistently compute body-part Euclidean distances in
float32. The original upstream baseline check retains the original feature dtype
and metric; its number can differ slightly from the custom K=1 calculation.
The three fusion alternatives are equal embedding averages, equal distance
averages, and learned embedding averages. FoundationGait already normalizes its
returned individual embeddings over channels within each body part; no additional
normalization is added before or after fusion.

`prepare_gait3d.sbatch` downloads the authorized original silhouettes directly to
OSCAR, checks archive inventory against the supplied README, extracts to temporary
compute-node storage, and runs upstream preprocessing and fixed-test validation.
The existing FoundationGait evaluator supplies the separate standard Gait3D
checkpoint comparisons. No synchronized Gait3D camera grouping is assumed.

`benchmark_gaitbase.sbatch` downloads and SHA256-verifies the released GaitBase
checkpoint for CASIA-B or Gait3D, then runs the unchanged single-view evaluator.
These are dataset-supervised reference checkpoints, not newly trained models.
`report.sbatch` assembles completed runs, exports compressed per-camera CSV
tables and plots, and preserves small evidence files in OSCAR home storage under
`~/multiview-results/2026-11-17/`. Dataset archives and feature caches stay in scratch.

Example invocation from the OSCAR repository, after prerequisite jobs succeed:

```bash
export REPRO_WORK=/oscar/scratch/tfli/foundationgait
sbatch reproduction/multiview/prepare_training.sbatch
MODE=zeroshot sbatch --dependency=afterok:DATA_JOB_ID reproduction/multiview/extract.sbatch
MODE=zeroshot sbatch --dependency=afterok:EXTRACT_JOB_ID reproduction/multiview/experiment.sbatch
```

Use `zeroshot013` for the 0.13B checkpoint. Do not rerun a completed cache; reuse
its `manifest.json` and feature/key files. Per-run results include training logs,
selected weights, locked settings, camera configurations and subject-level
success/coverage counts. The 95% intervals resample test subjects with the gallery
fixed, preserving all their walks and camera configurations together. They
describe probe-subject variability conditional on this gallery, not a new
population of enrollment identities.

This first experiment uses full sequences. Equal total frame-budget experiments,
normalization, concatenation and full backbone fine-tuning are not implemented in
this run and must not be claimed as completed controls.
