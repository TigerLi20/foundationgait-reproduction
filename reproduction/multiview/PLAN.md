# Multi-camera embedding fusion experiment

Prepared November 17, 2026. This document records the original plan. Execution
is complete; see [RESULTS.md](RESULTS.md) for measurements and [STATUS.md](STATUS.md)
for the run record.

## Objective and scope

Measure whether combining embeddings of the same walking take from multiple
cameras improves recognition over one camera. Start with existing FoundationGait
0.03B and 0.13B checkpoints, whose CASIA-B single-view evaluations are recorded in
`../foundationgait/RESULTS.md`. These are two sizes of one architecture, not two
different recognition methods. GaitBase is the proposed additional OpenGait
architecture, subject to locating a released checkpoint and verifying its config.

CASIA-B is the primary same-take experiment. Gait3D is the newly approved dataset;
OpenGait is the software framework, not a separate dataset. Gait3D provides
cross-camera tracklets, but the published protocol and released README do not
establish simultaneous multi-camera groups. Audit its metadata before making a
same-time claim. A camera ID or shared subject ID does not establish simultaneity.

All full data/checkpoint downloads, extraction, preprocessing, feature extraction,
training and evaluation must run on OSCAR. The Mac holds only code, this plan,
small metadata and compact result/evidence files. The earlier OSCAR paths below
come from saved evidence; their present existence and scratch retention still
need checking. Download access was checked locally using bounded HTTP requests,
not by downloading the archives.

## 1. Acquire and organize data on OSCAR

### Access findings

Google Drive folder:
https://drive.google.com/drive/folders/1Ej9pJykl6Hzx85TG4ug17F5RSN-yWJJS

Unauthenticated direct HTTPS requests successfully read the supplied README and
official partition and fetched 64-byte ZIP headers after Google's large-file
confirmation page. The official partition matches `datasets/Gait3D/Gait3D.json`
exactly as a JSON object: 3,000 training identities, 1,000 test identities and
1,000 fixed probes. No Google account connection is currently needed for this
access route. End-to-end downloading from OSCAR remains to be checked.

| File | Drive file ID | Verified compressed size | Use |
| --- | --- | ---: | --- |
| `2D_Silhouettes.zip` | `1n4IN6-hRLVS6suqoUIWqIhBliY-ghBYF` | 6,919,133,478 bytes | Preferred source; preprocess with the same upstream pipeline as earlier work |
| `Gait3D-pkls.zip` | `1f6WaxhV9ZUvudyMlS3_dV6udpEZ2y54q` | 3,361,757,281 bytes | Optional shortcut only after auditing resolution, modalities and preprocessing |
| `Gait3D.json` | `19WPkVfi5hcCGYnnlYChk7RDdzZJNp1-n` | 101,667 bytes | Fixed official identity/probe split |
| `ReadMe.txt` | `1GP2SbhPXXfHwVZ3te8lyg8A63-hfysKv` | 3,458 bytes | File layout and subset counts |

Do not download both large archives by default. Original 2D silhouettes suffice
for FoundationGait and GaitBase; SMPL, pose, RGB and parsing inputs are outside
the minimum experiment. Gait3D-Parsing has its own agreement and is not implied
by the original Gait3D approval. Baidu failed in the web viewer; Google Drive is
the working route.

If OSCAR cannot download: first distinguish a network/quota failure from an
account permission failure. For a real account restriction, download directly
on OSCAR through an authenticated transfer tool, or transfer from an approved
remote storage location to OSCAR. The user would authorize that account locally;
no passwords, session cookies, or public resharing are needed. A Drive connector
is not a prerequisite and should not be assumed to support bulk archive transfer.

### Workspace and data layout

Reuse `/oscar/scratch/tfli/foundationgait` for existing environment, checkpoints
and CASIA-B inputs. Add a separate experiment area:

```text
/oscar/scratch/tfli/foundationgait/
  OpenGait/
  env/
  checkpoints/
  data/CASIA-B-pkl/          # previously processed test data; audit availability
  data/Gait3D-pkl/           # newly processed silhouettes
  multiview/
    downloads/              # authorized Gait3D archive + source manifest
    manifests/              # splits, take groups, missing views, camera metadata
    configs/                # separate baseline and fusion experiment configs
    features/               # one cache per dataset/model/split/preprocessing hash
    heads/                  # learned fusion weights and validation decisions
    runs/                   # predictions, metrics, logs and provenance
```

Preserve final results and source manifests in an available durable OSCAR project
location; scratch expiration must not be the only copy of the experiment.

CASIA-B grouping key is `(subject, condition, take)`, e.g. `(075, bg, 01)`.
The eleven camera-angle folders are the members of that group. Never combine
different takes or NM/BG/CL conditions as if they were one walk. Verify the
same-take interpretation against original capture documentation and spot-check
raw frame numbering before using “same-time” in final claims. Embedding-level
fusion needs the same walking event, not frame-perfect alignment. Frame-level
claims would require additional synchronization checks.

The existing processed CASIA-B copy contains test identities 075–124 only in its
audited evaluation scope: 5,485 usable sequences and 446,551 frames, with 15
documented empty/missing nominal slots. Keep that exact test reference. Inspect
the retained raw archive and preprocess training subjects 001–074 on OSCAR if
they are not already prepared; do not assume the test-only preprocessing job
created training PKLs. Audit training omissions separately.

For Gait3D preserve `subject/camidX_videoidY/seqZ` and original frame filenames.
Validate the official 25,309 sequences: 18,940 training, 1,000 probe and 5,369
gallery sequences. Record any upstream filtering discrepancy before evaluation.
Investigate camera/video timing, common clock offsets, and overlapping tracklet
intervals. Frame numbers alone may be local to a video and cannot prove timing
across cameras. If common-clock metadata is absent, keep Gait3D as a standard
benchmark and label any later fusion as multi-tracklet, not synchronized fusion.

Download manifests should include source file IDs, byte counts, local SHA256,
download date, extraction inventory, preprocessing commit/options and omissions.
A locally computed hash identifies our copy; it is not an author-supplied hash.

## 2. Minimal feasible training

First perform the training-free experiment. Extract each sequence embedding once
with a frozen encoder, save it alongside subject/take/view metadata, and reuse it
for every fusion experiment. Use a separate extraction wrapper/evaluator so the
existing benchmark protocol remains reproducible. Save only the required main
embedding rather than every auxiliary inference tensor.

Start with FoundationGait 0.03B, then confirm the fixed protocol with 0.13B.
Use the existing strict checkpoint loading, FP16 inference, ordered frames,
720-frame limit and silhouette transforms. Validate the cache by reproducing
the original single-view scores before fusion. Training subjects must use a
separate extraction partition; do not edit the official test split in place.

Primary methods:

1. One-view embeddings: existing unchanged reference.
2. Unweighted mean of two or three same-take camera embeddings: no training.
3. Learned weighted mean: freeze the encoder and learn eleven scalar camera
   logits, masked and softmax-normalized over available selected views. Uniform
   initialization reproduces averaging. This trains only a fusion head and does
   not retrain the recognition backbone.

Keep raw-feature averaging as the direct primary extension of the existing
Euclidean baseline. Treat channel-wise, per-part L2 normalization before/after
fusion as a separate ablation with its own normalized one-view baseline. The
upstream distance averages Euclidean distances over body parts; flattening all
features and computing one Euclidean distance would change the metric.

Train the small head using cached CASIA-B training embeddings. Use identities
001–060 for fitting and 061–074 for validation; 075–124 remain untouched for test.
Each fitting example contains two or three cameras of one probe take; references
come from different NM takes, using the same view-disjoint rule as test. Use a
ranking/triplet objective with negatives from other training identities. Balance
NM/BG/CL examples and camera masks; initialize equal weights and regularize
against collapse onto one camera.

Pilot budget: 500 steps, extend to at most 2,000 steps if validation improves,
with validation every 100 steps. Fix the optimizer/settings using validation
only and repeat the chosen configuration with three seeds. Keep the 14-subject
validation holdout throughout this minimum experiment. Report the small training
split explicitly. Do not spend the initial budget on full backbone fine-tuning.

Concatenation is secondary: it needs a fixed camera-slot order and compatible
query/reference dimensions. Test it only in a separate symmetric K-view versus
K-view protocol, using different walking takes for query and reference. Compare
mean fusion in that same protocol. A concatenated K-view query cannot be compared
directly to the original one-view embedding without another defined mapping.

## 3. Testing and evaluation

### Preserve the existing single-view benchmark

CASIA-B: test identities 075–124; gallery NM-01–04; probes NM-05/06, BG-01/02 and
CL-01/02. Evaluate each query/gallery view pair separately, exclude identical
views, and retain upstream averaging/rounding. The baseline is:

| Frozen pretrained encoder | NM Rank-1 | BG Rank-1 | CL Rank-1 |
| --- | ---: | ---: | ---: |
| FoundationGait 0.03B, measured | 92.02% | 72.94% | 39.39% |
| FoundationGait 0.13B, measured | 94.02% | 75.46% | 40.14% |

### Main fusion test: K probe cameras, one gallery camera

For each fixed gallery angle `g`, fuse K=2 or K=3 cameras of the same probe take,
excluding `g` from every probe camera set. Keep the gallery's NM-01–04 sequence
embeddings separate, exactly as in the reference. No gallery/probe fusion crosses
a take boundary. This preserves the original cross-view restriction for every
camera contributing to a fused query.

Enumerate all valid unordered probe camera subsets: 45 pairs or 120 triples per
gallery angle, across 11 gallery angles. Report the macro average across these
fixed configurations and the per-condition/per-camera results. Use K=1 to verify
the upstream protocol. Lock all subsets and aggregation rules before inspecting
test fusion accuracy. Report illustrative fixed camera sets separately; do not
select the best-performing test cameras as the main result.

Missing-view handling: require all K real embeddings for the primary comparison.
For each configuration compare fusion with each constituent single view on the
same eligible query takes and unchanged gallery; report their average and the
delta. Preserve the official full-test baseline as a separate row, since matched
coverage may differ. Publish query counts and omissions. Any masked fallback is
a separate missing-camera robustness experiment, with actual K recorded.

Controls and reporting:

- Raw mean versus learned mean on identical cameras, takes and feature metric.
- Normalization ablation against its corresponding normalized one-view baseline.
- Equal total frame-budget single-view versus K-view test, in addition to the
  practical full-sequence test, to distinguish angular diversity from more input.
  Select frame windows deterministically without test-score tuning.
- Optional same-camera, multiple-take control, explicitly labeled as additional
  temporal observations rather than same-time views.
- NM/BG/CL Rank-1 and absolute percentage-point gain; include losses as well as gains.
- Paired 95% bootstrap intervals clustered by test subject (all their walks and
  camera subsets remain together), using the same fixed gallery per resample.
  Three training seeds characterize head-fitting variation separately.
- Feature extraction time, fusion cost, storage and coverage. K views require
  K encoder passes for a fresh query, even though cached sweeps are cheap.

### Gait3D and additional OpenGait references

Run the unchanged official Gait3D split first: 3,000 training identities, 1,000
test identities, the fixed 1,000 probes and 5,369 gallery tracklets. Report Rank-1,
Rank-5, mAP and mINP where supported. Compare identical checkpoint, input size and
preprocessing settings; do not mix zero-shot and dataset-supervised rows.

| Model/setting | Published Gait3D Rank-1 | Rank-5 | Purpose |
| --- | ---: | ---: | --- |
| FoundationGait 0.03B, WebGait-2M pretrained | 41.1% | 59.0% | Extend the earlier checkpoint verification |
| FoundationGait 0.13B, WebGait-2M pretrained | 48.0% | 66.5% | Confirm model-size comparison |
| FoundationGait 0.03B, released Gait3D fine-tuned | 77.7% | 89.6% | Already prepared checkpoint; distinct supervised reference |
| GaitBase, OpenGait model zoo | 64.6% | — | Additional architecture, if a compatible checkpoint is available |

The released fine-tuned 0.03B checkpoint also has an existing mAP target of 71.1%
in `../foundationgait/prepare.py`. Validate against its matching paper/config.
OpenGait's CASIA-B GaitBase reference is NM/BG/CL 97.6/94.0/77.4%; it is a
supervised comparison, not the zero-shot FoundationGait baseline.

Checkpoint acquisition/config compatibility is a gate for GaitBase: the local
model-zoo row has a config but no direct checkpoint link. Locate and pin an
appropriate released checkpoint before promising its reproduction. The older
Gait3D-Benchmark model zoo supplies a different “OpenGait Baseline” at 64x44
(Rank-1 42.9%, Rank-5 63.9%); that is SMPLGait without 3D, not GaitBase 64.6%.
It is a possible separately named fallback reference.

If Gait3D lacks same-event camera groups, stop the synchronized-fusion branch
there. Optional identity-level gallery aggregation can be evaluated as a custom
multi-tracklet protocol with the official probes unchanged; group gallery data
by its known enrollment identities, never add labeled gallery samples to a test
query. Report its matched baseline and coverage separately. Aggregating gallery
tracklets into identity templates changes retrieval units, so official tracklet
mAP/mINP numbers cannot be compared directly with template retrieval metrics.

### Correctness checks before real fusion evaluation

Verify metadata-to-embedding alignment and checkpoint/cache hashes; reject
duplicate sequence keys, split overlap and mixed-take groups. Check K=1 metric
agreement, equal-logit head equivalence to mean fusion, permutation invariance
for means, explicit missing-view behavior, and the ban on gallery angles in
fused cross-view probes. These checks establish evaluator correctness, not an
accuracy gain. No gain is assumed until measured on the locked test protocol.

## Execution order, resources and deliverables

1. OSCAR read-only readiness check: existing data/checkpoints/environment, current
   storage/quota and compute access. Check Google Drive archive access from OSCAR.
2. Download Gait3D silhouettes there; inspect ZIP inventory and expanded sizes
   before extraction. Audit/preprocess CASIA-B training subjects and Gait3D.
3. Extract CASIA-B 0.03B features, reproduce one-view results, and run fixed
   two-/three-view means. Fit/validate the tiny head and evaluate locked settings.
4. Confirm fixed methods with 0.13B. Run official Gait3D references using the
   prepared checkpoints; add GaitBase if the checkpoint gate passes.
5. Preserve predictions, subject-level comparisons, confidence intervals, camera
   coverage tables, configs and logs; summarize actual gains and limitations.

One 24 GiB RTX 3090-class GPU on OSCAR is sufficient for the already verified
inference path. Use the existing one-GPU Slurm pattern (4 CPU cores, 32 GiB RAM,
up to 4 hours initially per extraction/evaluation job). Previous 5,485-sequence
CASIA-B inference progress logs show 2m56s for 0.03B and 8m44s for 0.13B on
RTX 3090 nodes; these exclude setup/queue/metric overhead and do not guarantee
new-job duration. Head fitting can use CPU or that GPU without backbone gradients;
benchmark the 500-step pilot before scheduling extensions.

With a 512x31 embedding, float32 CASIA-B caches occupy roughly 0.9 GB per model
for the nominal whole dataset; Gait3D roughly 1.6 GB per model. Measure the real
embedding shapes. Avoid caching all auxiliary model outputs or every frame crop.
Provision storage from actual ZIP inventories and check quota; reserve space for
archive + extracted source + processed PKLs + caches. An initial 50–100 GB OSCAR
allowance is a planning estimate, not a measured requirement.

Minimum successful deliverable: verified CASIA-B one-view references, two-/three-
view mean results, one small trained fusion head with held-out validation, matched
test deltas and uncertainty, plus official Gait3D checkpoint results. Gait3D
synchronized fusion and full backbone fine-tuning are conditional extensions.

## Sources

- Local baseline evidence: `../foundationgait/RESULTS.md`, `STATUS.md`,
  `prepare.py`, and the two saved CASIA-B evaluation logs.
- Local data/evaluation implementation: `datasets/CASIA-B/README.md`,
  `datasets/Gait3D/Gait3D.json`, `opengait/evaluation/evaluator.py`,
  `opengait/evaluation/metric.py`, `docs/1.model_zoo.md`.
- Access findings: `evidence/gait3d-access-2026-11-17.json` and
  `evidence/Gait3D-ReadMe.txt`, obtained from the approved Drive folder.
- Gait3D paper, construction and official protocol:
  https://arxiv.org/html/2204.02569
- FoundationGait checkpoint references, Table 3:
  https://arxiv.org/html/2512.00691v3
- OpenGait model zoo:
  https://github.com/ShiqiYu/OpenGait/blob/master/docs/1.model_zoo.md
- Gait3D-Benchmark model zoo and preprocessing:
  https://github.com/Gait3D/Gait3D-Benchmark/blob/main/docs/model_zoo.md
  https://github.com/Gait3D/Gait3D-Benchmark/blob/main/docs/pretreatment.md
- Gait3D-Parsing's separate access requirements:
  https://gait3d.github.io/gait3d-parsing-hp/
