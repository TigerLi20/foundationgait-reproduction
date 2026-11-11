# Status — November 11, 2026

## Clarified objective

Verify the WebGait-2M FoundationGait rows in **Table 3 of arXiv:2512.00691v3**,
using released self-supervised pretrained checkpoints without downstream
fine-tuning. **CASIA-B is now the primary dataset; Gait3D is secondary.**
The already tested fine-tuned 0.03B checkpoint is outside this Table 3 objective.

| Pretrained model | CASIA-B NM Rank-1 | BG Rank-1 | CL Rank-1 | Gait3D Rank-1 | Rank-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.03B | 92.0 | 72.9 | 39.4 | 41.1 | 59.0 |
| 0.13B | 94.0 | 75.4 | 40.2 | 48.0 | 66.5 |

## Latest model preparation

- Pretrained 0.13B checkpoint downloaded directly to OSCAR and SHA256 verified.
- Preparation job **8841810** completed with exit code **0:0**.
- CASIA-B smoke job **8841811** completed with exit code **0:0** on `gpu1414`.
  Both 0.03B and 0.13B passed strict loading, finite GPU embeddings and the
  actual CASIA-B evaluation path on synthetic inputs. No benchmark accuracy
  is implied by these synthetic checks.
- Configs for both sizes and both datasets are in
  `/oscar/scratch/tfli/foundationgait/configs/{CASIA-B,Gait3D}/`.
- The README's CASIA-B archive URL timed out from OSCAR, the web tool and the
  user's browser. Two public mirrors were downloaded on OSCAR. Initial checks
  held both because of absent nominal slots; further auditing showed a resized
  copy matching the paper's reported frame/training-sequence counts and a
  corresponding original-resolution copy. The explicit pre-evaluation reference
  records 14 absent raw slots and 15 absent processed slots, rather than
  requiring every nominal slot to contain data.
- Dataset job **8843259** completed upstream preprocessing and validation:
  **50 test identities, 5485 nonempty sequences, 446551 frames**, 3298 probes
  and 2187 gallery sequences. No frames or sequences were fabricated to fill gaps.
- Cross-mirror comparison found 4179 sequences pixel-identical; all sequences
  have matching frame counts and dimensions. In ten examined differing sequences,
  only 1–4 pixels per sequence differed by one intensity level out of 255,
  consistent with resizing-rounding differences. The strict identity diagnostic
  failed as recorded; this does not invalidate upstream preprocessing of the raw copy.
- The user accepted this dataset version as sufficient and requested proceeding
  to accuracy measurement. The original-resolution mirror is used with unchanged
  upstream preprocessing/evaluation code; provenance remains recorded.
- Real pretrained 0.03B CASIA-B evaluation job **8843533** completed:
  **NM 92.02%, BG 72.94%, CL 39.39%**, matching Table 3 at its one-decimal
  precision. See `RESULTS.md` and the saved real-evaluation evidence.
- Real pretrained 0.13B CASIA-B evaluation job **8843799** completed on `gpu2113`:
  **NM 94.02%, BG 75.46%, CL 40.14%**. All three are within 0.06 percentage
  points of Table 3. BG and CL do not exactly match at one-decimal precision;
  these differences are preserved and their cause has not been isolated.

## Completed on OSCAR

- Repository cloned at `4d228e154ae6f7473db49e0ef33493be0c137601`.
- Workspace: `/oscar/scratch/tfli/foundationgait`.
- Private Python 3.11 environment: `/oscar/scratch/tfli/foundationgait/env`.
- PyTorch `2.5.1+cu121` and torchvision `0.20.1+cu121` installed; dependency
  consistency and imports of both FoundationGait model classes passed.
- Both authors' 0.03B checkpoints downloaded on OSCAR; SHA256 checks matched
  the pinned Hugging Face revision recorded in `prepare.py`.
- Full-data evaluation configs generated under `configs/` in the workspace.
- Setup job **8840600** completed with exit code **0:0** (10 min 16 sec).
- GPU smoke job **8840806** completed with exit code **0:0** (1 min 12 sec),
  on `gpu2106`, NVIDIA RTX 3090, 24 GiB GPU memory.
- Strict weight loading and finite synthetic embeddings passed for both modes:
  fine-tuned `(1, 256, 31)` and zero-shot `(1, 512, 31)`.
- Actual NCCL/DDP `torchrun ... --phase test` completed for both modes using
  tiny synthetic inputs, including loader, transforms, FP16 inference, feature
  collection and the Gait3D metric function.
- Original model code and original configuration files remain unchanged.

Synthetic checks establish that the software runs, not recognition accuracy.
No Gait3D benchmark accuracy has been measured. Real CASIA-B accuracy has been
measured for both model sizes separately from the synthetic smoke logs.

## Evidence

Small copies of the environment record, evaluation configs, GPU information,
checkpoint manifest and smoke logs are in `evidence/`. The remote run is:

`/oscar/scratch/tfli/foundationgait/runs/smoke-8840806`

The GPU run emitted upstream's nonfatal NCCL process-group shutdown warning.
Both entry-point invocations still exited successfully; original model code was
left intact.

## External dependency

The user confirmed they emailed Gait3D's completed signed agreement. Waiting for
approval and authorized download instructions. The official site requires this
for the dataset and its subsets: https://gait3d.github.io/.

CASIA-B acquisition/preprocessing is complete on OSCAR. Mirror provenance and
the exact absent slots are recorded; without an official checksum, byte-for-byte
identity with the official archive remains unverified. No further user dataset
action is currently required.

## Focused procedure and current outcome

1. Acquire and audit original-resolution CASIA-B silhouettes on OSCAR — complete.
2. Run upstream preprocessing and validate the fixed test data/reference — complete.
3. Verify and evaluate pretrained 0.03B and 0.13B without fine-tuning — complete.
4. Compare NM/BG/CL Rank-1 with Table 3 and preserve evidence — complete; see
   `RESULTS.md` for exact measurements and residual differences.
5. Optional future work: isolate the small 0.13B numerical differences, or add
   Gait3D Rank-1/Rank-5 once access arrives. Neither has been completed here.

No retraining or additional Mac storage is needed for these steps. The large
environment, checkpoints and future dataset remain on OSCAR.
