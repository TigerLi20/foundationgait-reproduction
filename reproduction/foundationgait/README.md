# FoundationGait checkpoint evaluation

Measured results and their comparison with the paper are in [RESULTS.md](RESULTS.md).

Primary target: https://arxiv.org/pdf/2512.00691v3, Table 3, WebGait-2M
FoundationGait rows. The `zeroshot` mode evaluates the self-supervised pretrained
0.03B model, and `zeroshot013` evaluates the pretrained 0.13B model without
downstream fine-tuning. **CASIA-B is the primary dataset; Gait3D is secondary.** Existing `finetuned` tooling is optional
and does not verify Table 3. See `STATUS.md` for the clarified scope.
Source commit: `4d228e154ae6f7473db49e0ef33493be0c137601`.
No pretraining or fine-tuning is performed. Both jobs use `--phase test`.

## OSCAR workspace

```bash
export REPRO_WORK=/oscar/scratch/tfli/foundationgait
export REPRO_ROOT="$REPRO_WORK/OpenGait"
export REPRO_ENV="$REPRO_WORK/env"
export DATASET=CASIA-B
export REPRO_DATA="$REPRO_WORK/data/$DATASET-pkl"
# For the explicitly audited mirror only:
export CASIAB_REFERENCE="$REPRO_ROOT/reproduction/foundationgait/casiab_reference.json"
cd "$REPRO_ROOT"
```

Scratch is temporary storage. Preserve important results and the resolved
environment specification in durable project storage before scratch expiration.

## Preparation

`bootstrap.sbatch` installs a private Python 3.11, CUDA-enabled PyTorch 2.5.1,
and the dependencies; verifies model imports; downloads the two authors'
checkpoints at a pinned Hugging Face revision; verifies their sizes and SHA256
hashes; and writes evaluation configs to `$REPRO_WORK/configs/CASIA-B` and
`$REPRO_WORK/configs/Gait3D`.
No shell profiles or existing Python environments are modified.

```bash
sbatch reproduction/foundationgait/bootstrap.sbatch
sbatch reproduction/foundationgait/smoke.sbatch
```

With the existing environment, use `prepare_pretrained.sbatch` instead of
`bootstrap.sbatch`; this reuses the 0.03B weights and downloads the 0.13B weights.

Submit the smoke job after setup succeeds, or use `--dependency=afterok:JOBID`.
It strictly loads both checkpoints, checks finite embeddings from synthetic
inputs on a GPU, and exercises the actual `torchrun --phase test` entry point
with a tiny synthetic dataset. This establishes compatibility, not recognition
accuracy. Scores in files named `ddp-synthetic.log` are artificial and must not
be reported as benchmark results.

## Dataset

The CASIA-B README points to the original silhouette archive:
http://www.cbsr.ia.ac.cn/GaitDatasetB-silh.zip.
This endpoint timed out from OSCAR and the user's browser. Two public Kaggle
mirrors were downloaded directly to OSCAR. Audit results are in
`evidence/CASIA-B-mirror-audit.json`: one is already 64x64, the other is
original-resolution 320x240. They have 15 and 14 absent test sequences relative
to the nominal 5500. The resized copy's total frame count (1,117,083) and training
sequence count (8,107) match paper Table 1, suggesting that nominal slots may be
empty/unusable. This does not prove identity with the authors' dataset copy.

`casiab_data.sbatch` uses the pinned original-resolution mirror, checks its hash
and exact gap list against `casiab_reference.json`, extracts test frames to
temporary storage on the OSCAR compute node, and runs upstream preprocessing.
The archive and processed PKLs remain on OSCAR scratch. It validates that the
processed output matches the independently resized mirror's 5485 nonempty test
sequences and 446551 frames, with every absent slot recorded. There is no
padding, duplication or invention of missing sequences. Do not store the
archives on the Mac. Use original CASIA-B silhouettes, not CASIA-B* or gait
energy images.

Secondary Gait3D access: https://gait3d.github.io/#dataset
The owners require a signed agreement emailed to their official contact.
Obtain the **original 2D silhouettes**, not Gait3D-Parsing or RGB frames.
FoundationGait does not require SMPL files, raw videos, or the complete WebGait-2M
pretraining corpus for these evaluations.

After obtaining and extracting the authorized archive on OSCAR:

```bash
export REPRO_RAW=/absolute/path/to/CASIA-B
sbatch reproduction/foundationgait/preprocess.sbatch
```

Preprocessing follows upstream's original script, including its frame filtering.
CASIA-B validation checks test subjects 075–124, ten nominal sequences per
subject and eleven views. Without an explicit audit reference it requires all
5500 nominal sequences; with the supplied reference it permits only the exact
15 documented absent processed slots. Gallery sequences are nm-01 through
nm-04; probes are nm-05/06, bg-01/02 and cl-01/02. The evaluator excludes
identical-view comparisons and reports NM/BG/CL Rank-1 separately.
Gait3D validation requires 1000 test identities, 1000 probes, gallery coverage
and 6369 test sequences. Both require nonempty uint8 silhouette arrays at
64x64; the model transform crops these to 64x44.
If upstream preprocessing omits sequences, investigate rather than changing
the protocol to force an accuracy match. Only load pickles from trusted data.

## Full evaluation

Once data validation passes:

```bash
MODE=zeroshot sbatch reproduction/foundationgait/evaluate.sbatch
MODE=zeroshot013 sbatch reproduction/foundationgait/evaluate.sbatch
```

Each job requests one GPU, four CPU cores, 32 GiB system RAM and four hours.
These are initial allocations, not measured requirements. Slurm supplies GPU
visibility; the scripts do not override `CUDA_VISIBLE_DEVICES`.

| Pretrained model | CASIA-B NM R1 | BG R1 | CL R1 | Gait3D R1 | Gait3D R5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.03B | 92.0 | 72.9 | 39.4 | 41.1 | 59.0 |
| 0.13B | 94.0 | 75.4 | 40.2 | 48.0 | 66.5 |

Table 3 reports CASIA-B Rank-1 only, for three conditions. Rank-5 comparisons
apply to Gait3D. Both rows above correspond to WebGait-2M pretraining.

Results go to `$REPRO_WORK/runs/DATASET-MODE-JOBID/`, with source snapshots, configs,
package versions, GPU information, dataset validation, checkpoint hashes,
evaluation logs and a JSON comparison in percentage points. Discrepancies
are reported without automatically declaring a reproduction successful.

Both configs preserve upstream's `all_ordered`, `frames_all_limit: 720`,
Euclidean metric, FP16 setting and evaluation transforms. The global evaluation
batch size is one, as required by this code for one GPU. Zero-shot uses
`FoundationGait_Scaling` with the pretrained teacher's predictor features;
fine-tuned evaluation uses `FoundationGait_Scaling_Finetune` and its task head.

## Checkpoints

Source: https://huggingface.co/opengait/OpenGait/tree/4967ed67cf529f8dd4f9d10165955c3930ae7839/FoundationGait

Sizes, hashes and metric targets are stored in `prepare.py` and copied into the
download manifest. The two pretrained downloads total approximately 2.77 GB;
the already downloaded 0.03B Gait3D fine-tuned checkpoint is an additional 0.68 GB
and is outside the primary experiment. Network interruption
leaves a `.partial` file; rerunning downloads that file again, and already
verified final files are reused.

## Known limitations

- A reachable original CASIA-B source is needed; Gait3D access requires approval.
- Synthetic checks exercise the distributed evaluator, but cannot establish actual dataset accuracy.
- The environment pins are a compatibility choice, not the authors' published lockfile.
- These evaluations verify selected Table 3 entries, not all experiments in the paper.
