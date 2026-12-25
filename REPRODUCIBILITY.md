# Reproducibility Guide

## HCEF-Biomedical-Structured-Learning

**Software release:** v1.0.0  
**Study:** Hybrid Contrastive–Ensemble Framework for Biomedical Image Classification (HCE-F)  
**GitHub:** https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning  
**Zenodo:** Version-specific biomedical software/archive DOI to be inserted when the deposit is published.

This document describes how to verify and reproduce the biomedical experiments, from the original MedMNIST+ image archives to the locked-checkpoint test evaluation. It accompanies [README.md](README.md), [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md), [requirements.txt](requirements.txt), [environment.json](environment.json), [CITATION.cff](CITATION.cff), and the release integrity manifests.

The earlier HCE-F tabular and Jena Climate forecasting experiments are maintained separately at https://github.com/mahmoudrokaya/HCEF-Structured-Learning. Their inputs, checkpoints, results and protocols must not be substituted for the biomedical artifacts.

## 1. Reproduction scope and available routes

Choose the route appropriate to the verification objective. There is no need to retrain the models to verify the published aggregate metrics if the original evidence is available.

| Route | Required artifacts | Expected outcome |
| --- | --- | --- |
| A — Evidence verification | Original Phase 12 and Phase 13 review archives, release inventory and hashes | Verify experimental coverage, selected epochs, published metrics and statistical summaries without model inference |
| B — Prediction-based analysis | Route A plus original held-out prediction arrays and corrected test manifests | Independently recompute discrimination, classification, calibration and ROC/PR analyses |
| C — Frozen-checkpoint replay | Route A plus numerical source, original datasets, corrected manifests, normalization records and selected checkpoint files | Validate and rerun the original held-out inference without training or fitting |
| D — Independent training | Numerical source, original datasets and approved upstream protocol artifacts; suitable CUDA environment | Recreate the 180-run training and validation design with separately recorded provenance |
| E — Synthetic smoke test | Numerical source and dependencies | Exercise the training implementation using isolated artificial data; not evidence of biomedical performance |

The release is intended to support all routes, subject to actual deposition and redistribution authorization. Consult the published GitHub tag and Zenodo file inventory; the planned availability of an artifact is not proof that it has already been uploaded. Reproduction claims must be restricted to the artifacts actually accessible.

## 2. Obtain the versioned implementation

Clone the biomedical repository and use the release tag, once published:

```bash
git clone https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning.git
cd HCEF-Biomedical-Structured-Learning
git fetch --tags
git checkout v1.0.0
git rev-parse HEAD
```

Record the resolved commit SHA and the version-specific Zenodo DOI. For an offline reproduction, restore the source from the corresponding tagged archive instead. Do not mix source files from different releases.

All subsequent commands assume execution from the working repository root. Original scripts use `--root .` when supported. Keep original numerical source bytes and directory names unchanged. In particular, `Code/10B_Architecture_Protocol_Finalization.py` defines the finalized architecture; the initial Phase 10 architecture alone is not the complete A6 implementation.

Use separate working copies for the original evidence, a replay, independent training, and synthetic testing. Never overwrite the original experiment artifacts.

## 3. Computational environment

The original evaluation records identify the following environment.

| Component | Recorded setting |
| --- | --- |
| Python | Python 3.10+ required by the workflow; consult the release environment record for the exact interpreter |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| NumPy | 2.2.6 |
| CUDA build | 12.8 |
| GPU | NVIDIA GeForce RTX 5070 |
| Training | CUDA for full Phase 12; synthetic fixture uses CPU |
| Final inference | Original Phase 13 used CUDA; implementation can select CPU if CUDA is unavailable |
| CPU thread setting | 2 in the training and final evaluation seed utility |

The exact operating system, driver and remaining package versions should be recorded in `environment.json` and the original environment evidence rather than inferred from these values.

Create an isolated Python environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Install the appropriate PyTorch/torchvision build using the [official PyTorch installation guidance](https://pytorch.org/get-started/locally/), targeting the recorded CUDA-compatible environment for full training. Then install the remaining requirements and verify that dependency resolution has not replaced the intended PyTorch build:

```bash
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch, torchvision, numpy; print(torch.__version__, torchvision.__version__, numpy.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Capture the reproduction environment in a separate log directory:

```bash
python --version
python -m pip freeze
python -m torch.utils.collect_env
nvidia-smi
```

The last command applies to NVIDIA systems. Preserve the outputs together with the executed commands, start/end times and relevant warnings. Review environment logs for credentials, usernames or local private paths before publishing them.

A CUDA-capable system with sufficient free GPU memory, host RAM and disk space is required for the full experiment. Derive storage requirements from the deposited inventory, allowing extra space for decompressed data, checkpoint files, per-epoch sampler schedules and temporary resume state. Do not rely on a nominal disk or runtime estimate as a guarantee.

### Deterministic execution

The implementation seeds Python, NumPy, PyTorch and CUDA random generators, enables deterministic PyTorch algorithms, disables cuDNN benchmarking, enables deterministic cuDNN behavior and disables CUDA matrix-multiplication TF32. Phase 12 and Phase 13 set `CUBLAS_WORKSPACE_CONFIG=:4096:8` by default. Keep these settings unchanged for the original replay.

Seed-controlled execution does not establish bitwise equivalence across devices, drivers, library versions, or hardware generations. Report numerical differences and the environment used. See [PyTorch reproducibility guidance](https://pytorch.org/docs/stable/notes/randomness.html).

## 4. Dataset acquisition and integrity

Use the official MedMNIST+ v3.0 native 64 × 64 archives, not resized 28 × 28 images or alternative dataset versions.

- Project and source attribution: <https://medmnist.com/>
- Versioned dataset record: <https://doi.org/10.5281/zenodo.10519652>

Download the original files and retain their exact filenames:

| Dataset | Download | Required relative path |
| --- | --- | --- |
| PathMNIST | [pathmnist_64.npz](https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1) | `data/pathmnist/pathmnist_64.npz` |
| OrganAMNIST | [organamnist_64.npz](https://zenodo.org/records/10519652/files/organamnist_64.npz?download=1) | `data/organamnist/organamnist_64.npz` |
| PneumoniaMNIST | [pneumoniamnist_64.npz](https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1) | `data/pneumoniamnist/pneumoniamnist_64.npz` |

The original dataset SHA-256 values pinned in `Code/10_HCEF_Architecture_Implementation.py` are:

```text
1e7fc200dd5aac79f39f0da26178be801ffac8e6d59c8533e51acebae953745a  data/pathmnist/pathmnist_64.npz
7c39150fd57085477a9f0b7f1dcec76eae366f578f4e600653ddc15d46aab6e0  data/organamnist/organamnist_64.npz
97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756  data/pneumoniamnist/pneumoniamnist_64.npz
```

Do not unpack/recompress an NPZ to make an alternative archive. Hash the downloaded original bytes. For example, from PowerShell:

```powershell
Get-FileHash data/pathmnist/pathmnist_64.npz -Algorithm SHA256
Get-FileHash data/organamnist/organamnist_64.npz -Algorithm SHA256
Get-FileHash data/pneumoniamnist/pneumoniamnist_64.npz -Algorithm SHA256
```

On systems with `sha256sum`, use that utility on the same paths. Stop if a digest differs. Consult the data source and the original experiment records instead of replacing expected hashes.

### 4.1. Corrected experimental partitions

| Dataset | Channels | Classes | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PathMNIST | 3 | 9 | 89,996 | 10,004 | 7,180 | 107,180 |
| OrganAMNIST | 1 | 11 | 34,561 | 6,491 | 17,778 | 58,830 |
| PneumoniaMNIST | 1 | 2 | 4,682 | 524 | 621 | 5,827 |
| **Total** | — | — | **129,239** | **17,019** | **25,579** | **171,837** |

The Phase 09B correction retains the official partitions except for 29 exact-image exclusions from PneumoniaMNIST (26 training and 3 test records). Same-label exact matches are resolved by priority test, validation, training, then lowest original index within a partition. No conflicting-label groups were identified in the final records.

The near-duplicate procedure screened 8,672 candidate pairs using 64-bit difference hashes (Hamming radius 3) followed by image similarity/error measures. No near-duplicate exclusion was made following the recorded candidate adjudication. These checks neither prove patient-level independence nor establish absence of every possible near duplicate.

Restore the original Phase 09B directory:

```text
outputs/Phase09B/20261217T012006_336726Z/
├── 01_all_candidates.csv
├── 02_exact_remediation.csv
├── 03_class_distributions.csv
├── 04_review_queue.csv
├── 05_readiness.csv
├── 06_training_normalization.json
├── 07_summary.json
├── pathmnist_corrected_manifest.csv
├── organamnist_corrected_manifest.csv
└── pneumoniamnist_corrected_manifest.csv
```

Expected raw-byte SHA-256 values for the three corrected manifest CSVs, in the order above:

```text
da50cdbc633c3c4c2c7cea5c93cfc985884df9f7c7f19b984b21ebe5fc00b0f2
65b509aeec5db4342d094d88b8bd6b50397f3c592c78e889802478dbdc1af884
2db93b663a6e0cdf35f77971f645779dd71290e03bf866e94c78933902abe21d
```

Preserve membership and order, original split indices, integer class labels and image hashes. Do not regenerate random partitions, relabel samples or re-export CSVs in spreadsheet software.

### 4.2. Training-only normalization

Convert integer pixel values to float by dividing by 255 and normalize channel-wise using the original training-subset statistics:

| Dataset | Training channel means | Training channel standard deviations |
| --- | --- | --- |
| PathMNIST | (0.740517, 0.532951, 0.705796) | (0.140415, 0.195245, 0.138761) |
| OrganAMNIST | (0.468053) | (0.285758) |
| PneumoniaMNIST | (0.571613) | (0.174067) |

The table is rounded for documentation; execute using the full-precision values from `06_training_normalization.json`. The normalization record has raw SHA-256 `b2d567e1dbc6ecd616b9458dd3af85c311174c600e719ddbbc8b6cc38f73f196`.

Keep the original image resolution and channel count. Training uses no image augmentation or external pretraining. Validation and test are evaluated in the corrected manifest order, without resampling or statistics fitted on those splits. All three tasks are trained independently.

## 5. Experimental phase map

The following files support the documented experimental sequence. Earlier exploratory scripts may retain historical absolute paths or additional prerequisites; review their command-line arguments and upstream records before running them. Reuse deposited approved artifacts for exact replay rather than regenerating them.

| Phase | Implementation | Reproducibility purpose |
| --- | --- | --- |
| 07 | `07_Validate_Mathematics_verified.py` | Synthetic mathematical, gradient, probability and implementation consistency |
| 08 | `08_Dataset_Investigation.py` | Dataset investigation and selection |
| 09 | `09_Dataset_Acquisition_Validation.py` | Original archive acquisition and integrity screening |
| 09B | `09B_Leakage_Remediation.py` | Candidate adjudication, corrected manifests and training normalization |
| 10 | `10_HCEF_Architecture_Implementation.py` | Initial encoder and numerical building blocks |
| 10B | `10B_Architecture_Protocol_Finalization.py` | Final architecture and protocol |
| 11 | `11_Contribution_Refinement.py` | Contribution review |
| 11A | `11A_Biomedical_Training_Pilot.py` | Pilot training and shared training utilities |
| 11B | `11B_Collect_Phase11A_Results.py` | Pilot result collection |
| 11C | `11C_Diagnostic_Validation.py` | Diagnostic validation |
| 11D | `11D_Prototype_Ensemble_Mechanism_Investigation.py` | Prototype/fusion mechanism investigation |
| 12 | `12_Full_Biomedical_Evaluation.py` | Full training, validation, robustness and checkpoint locking |
| 13 | `13_Final_Biomedical_Evaluation.py` | Frozen-checkpoint held-out inference and reporting |

All implementation files in this table reside under `Code/`. Consult the associated `outputs/` phase folders and `Supplementary/` evidence.

## 6. Frozen architecture and training protocol

### 6.1. Model configurations

| ID | Configuration |
| --- | --- |
| A6 | Full HCE-F |
| R4 | Learned-logit-only fusion; geometric correction disabled |
| R6 | Uniform head weights; no prototype refresh |
| R1 | No gated reconstruction; compression retained for bilinear features |
| R2 | No projected bilinear interactions |
| R3 | No supervised contrastive loss; projection and prototypes retained |
| A5 | Full A6 without Brier penalty |
| A0 | Shared-CNN global-pooled single-head baseline |
| B4 | Compact internal HCE-F precursor with geometry-only fusion after warm-up |
| B1 | ResNet-18 |
| B2 | MobileNetV3-Small |
| B3 | EfficientNet-B0 |

A6 uses a 4 × 4 × 128 CNN feature tensor, 2 × 2 × 16 compressed tensor, independent compression/reconstruction factors, a channel-adaptive residual gate, a projected bilinear descriptor of size 128, a shared 128-dimensional feature vector, a 64-dimensional normalized contrastive embedding and three heads (linear, MLP and scaled cosine). Exact architectural definitions and variant differences are given in the Phase 10B source and protocol records.

### 6.2. Training and objective settings

| Setting | Value |
| --- | --- |
| Datasets / configurations / seeds | 3 / 12 / 5 |
| Training seeds | 481, 482, 483, 484, 485 |
| Total training runs | 180 |
| Epochs per run | 50 |
| Mini-batch size | 64 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Schedule | Per-optimizer-step cosine annealing |
| Steps per epoch | PathMNIST: 1,407; OrganAMNIST: 541; PneumoniaMNIST: 74 |
| Contrastive temperature | 0.1 |
| Prototype temperature | 0.2 |
| Cosine classifier scale | 10 |
| MLP dropout probability | 0.2 |
| A6 objective | Fused NLL + 0.3 head NLL + 0.2 supervised contrastive loss + 0.1 multiclass Brier loss |
| A6 geometric coefficient | 0 in epochs 1–5; 1 in epochs 6–50 |
| Prototype refresh | From end of epoch 5, training set only, where required by configuration |
| Model selection | Highest clean validation ROC-AUC; earliest epoch on exact tie |
| Test policy | No training, architecture tuning, prototype refresh, threshold optimization or calibration fitting on the test split |

For each dataset, seed and epoch, deterministic class-balanced mini-batches are shared across all configurations. The number of steps equals the ceiling of corrected training membership divided by batch size. Class quotas rotate, sampling is without replacement within each class inside each batch, and repeated observations across batches are allowed. The actual sampled original indices are recorded in `ids_XX.npz` and have a corresponding digest in the epoch record. The RNG is independently seeded at each epoch with `seed * 1000 + epoch`.

The prototype bank uses the complete corrected training set once per refresh, with evaluation mode and no gradient tracking. It remains a detached buffer. In Phase 12, the current epoch's coefficient and the newly refreshed bank are used together for validation; the selected checkpoint stores the matching state and coefficient.

The complete Phase 12 plan contains **180 jobs, 9,000 epoch records and 6,066,000 optimizer updates**. These figures are protocol targets confirmed in the original review summary, not counts of independent clinical patients.

## 7. Restore the archived evidence

The intended Zenodo distribution contains the following packages, preserving paths relative to the repository root.

| Archive | Intended contents |
| --- | --- |
| `HCEF_Biomedical_Code_and_Protocol.zip` | Original numerical source, corrected manifests, normalization, final architecture/protocol and approved contribution-review records |
| `HCEF_Biomedical_Results_and_Evidence.zip` | Original review ZIPs, mathematical validation, acquisition/leakage and diagnostic evidence |
| `HCEF_Biomedical_Locked_Checkpoints.zip` | Original selected checkpoints, epoch histories and corresponding validation arrays |
| `HCEF_Biomedical_Test_Predictions.zip` | Original held-out prediction arrays and available integrity receipts |

These names follow the planned package inventory; check the actual versioned deposit for filenames, access and completeness. Obtain source datasets separately as described in Section 4.

Download packages, `release_inventory.csv`, `release_audit.json` and the accompanying `MANIFEST.sha256`, when available, into a staging folder. Verify the ZIP bytes **before extraction**. For example, in the package download directory:

```bash
sha256sum -c MANIFEST.sha256
```

A portable Python alternative for the standard two-space-separated manifest format is:

```python
from hashlib import sha256
from pathlib import Path

root = Path.cwd().resolve()
def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

for line in (root / "MANIFEST.sha256").read_text(encoding="utf-8-sig").splitlines():
    if not line.strip():
        continue
    expected, name = line.split("  ", 1)
    path = (root / name).resolve()
    if root not in path.parents or not path.is_file():
        raise RuntimeError(f"Invalid or missing entry: {name}")
    actual = digest(path)
    if actual.lower() != expected.lower():
        raise RuntimeError(f"SHA-256 mismatch: {name}")
    print(f"OK {name}")
```

Use the manifest in its own intended directory; the package manifest and repository-root file manifest may cover different files. Check all relevant entries and fail on missing files rather than ignoring them. After verification, extract into a clean working copy, ensuring archive entries remain within that directory. Avoid overwriting originals or conflicting existing source files. Verify extracted files against the release inventory and exact lock records.

### 7.1. Critical paths

```text
outputs/Phase09B/20261217T012006_336726Z/
outputs/Phase10B/20261217T060729_157026Z/
outputs/Phase11D/20261217T205144_216090Z/
outputs/Contribution_Refinement/20261218T013138_237467Z/Contribution_Review.zip
outputs/Phase12/full_9d9b663678c5/Full_Evaluation_Review.zip
outputs/Phase13/final_9d9b663678c5/Final_Biomedical_Review.zip
```

The locked Phase 12 files are organized as:

```text
outputs/Phase12/full_9d9b663678c5/<dataset>/<seed>/<configuration>/
├── best.pt
├── epochs.json
└── val.npz
```

The complete checkpoint replay requires all 180 sets (540 files). Retain `completed.json` and original `ids_XX.npz` schedules separately where available for training provenance and resume auditing. Those are not all included automatically in the selected-checkpoint ZIP.

The original Phase 13 prediction cache is organized as:

```text
outputs/Phase13/final_9d9b663678c5/predictions/<dataset>/<seed>/<configuration>.npz
outputs/Phase13/final_9d9b663678c5/predictions/<dataset>/<seed>/<configuration>.json
```

The original review ZIP itself does not contain the large prediction arrays.

### 7.2. Byte-level provenance

The Phase 13 script pins the original Phase 12 review ZIP and protocol identifier:

```text
Full_Evaluation_Review.zip SHA-256:
07aba369d4629d14fefb187ba75136dd82e67d73044999cb7de20b989c72588a
Phase 12 protocol:
9d9b663678c5be0a0a4e66955718a164bf1e5fb7dbc1cfe862563d9d4e3f009e
```

Additional raw-byte hashes:

```text
Phase10B/12_summary.json:
52505d6d59d6b5f3c70c2981dd662eb0dec8ecef1add1c2a3fc74034bcc57ca8
Approved Contribution_Review.zip:
455363ff91e217d15e247807b2faa4bc80e55c724fffd2fe1758e95c92c7d2d6
Phase12 entry-point source (from config.json):
d24feab00392d7df169081a1fdfe2532b19e4cba31f0f95fc8369b1e699cff32
Phase13 entry-point source (from run.json):
6b9258a647755c0aaba1853cae9083f49b7c1939d063a3dbd4b0d60f0cedd87f
```

The four imported numerical modules additionally have LF-normalized source digests pinned in the evaluation scripts:

| File | Expected LF-normalized SHA-256 |
| --- | --- |
| `07_Validate_Mathematics_verified.py` | `5e9c9d1035889571f5643a575a11035ebda7cd851b0dfb50677c99cf3e968ae9` |
| `10_HCEF_Architecture_Implementation.py` | `e1421f77724734bf4bba53cdb54de9bceeea02701ddcc29c9e9e26453316c082` |
| `10B_Architecture_Protocol_Finalization.py` | `3e59273dd4d12740b543e93c3a033ca0ccc9e22a33929bee779750e21abaa34b` |
| `11A_Biomedical_Training_Pilot.py` | `52964398292d2ecfa851d78c1a1b143663471500bb6acccfe334dd39ff1b9c28` |

Preserve the original bytes even where source import checks allow LF normalization. Re-zipping the original review files, rewriting JSON, re-saving a checkpoint or changing Git line endings can invalidate byte-pinned hashes. The lock is an integrity safeguard, not an obstacle to be edited away. See `.gitattributes` for the repository's byte-preservation rules.

## 8. Execute the reproduction routes

### 8.1. Route A — Inspect the original evidence

Open the original `Full_Evaluation_Review.zip` and `Final_Biomedical_Review.zip` without rewriting them. Use these authoritative members:

| Archive | Member | Expected role |
| --- | --- | --- |
| Phase 12 | `config.json`, `plan.csv`, `summary.json` | Configuration, complete run plan and test-lock status |
| Phase 12 | `epochs.csv` | 9,000 training/validation epoch records |
| Phase 12 | `validation.csv` | 540 selected-checkpoint validation evaluations (clean, noise, contrast) |
| Phase 12 | `locked_models.csv` | 180 selected-model locks with artifact hashes |
| Phase 13 | `run.json`, `summary.json`, `checkpoint_locks.csv` | Final provenance, completion status and inherited locks |
| Phase 13 | `test_runs.csv`, `test_aggregates.csv` | 180 per-seed test records and 36 dataset/configuration aggregate rows |
| Phase 13 | `paired_seed_differences.csv`, `paired_signflip.csv` | 165 matched seed differences and 264 contrast/metric tests |
| Phase 13 | `paired_prediction_outcomes.csv` | 165 matched prediction-outcome summaries |
| Phase 13 | `per_class.csv`, `calibration_bins.csv` | 1,320 class-level rows and 2,700 confidence-bin rows |
| Phase 13 | `validation_robustness.csv`, `validation_explanations.csv` | 72 perturbation summaries and 22 qualitative validation examples |

Confirm the statuses are `VALIDATION_COMPLETE_TEST_LOCKED` (Phase 12) and `FINAL_EVALUATION_COMPLETE` (Phase 13). Verify the latter reports 180 checkpoints, no training, no architecture change and no test tuning. Recompute group means and sample standard deviations from the original per-run records, grouping by dataset and configuration. Compare with the aggregate record before rounding for publication.

### 8.2. Route B — Recompute metrics from archived probabilities

For each dataset, seed and configuration, load the authorized original NPZ with `allow_pickle=False`. The stored fields include `y` (labels), `p` (class probabilities), `indices` (original image indices), `ms_per_image` and the checkpoint binding `token`.

Verify:

1. The raw NPZ SHA-256 equals the corresponding `prediction_sha256` in `test_runs.csv`; compare available adjacent JSON receipts as well.
2. Dataset, seed, configuration and checkpoint hash agree with the Phase 12 lock and Phase 13 run record.
3. The observed index/label pairs match the corrected test manifest in the original order.
4. Probabilities are finite, nonnegative, have the correct class count and sum to one within the evaluation tolerance.
5. There are 60 prediction arrays per dataset and 180 overall; do not mix runs from different releases.

The original evaluation operates on each seed separately, not pooled probabilities as though repeated predictions were independent patients. See Section 9 for metric definitions and plot conventions.

### 8.3. Route C — Audit the original frozen checkpoints

Restore the original Phase 12 review ZIP, all selected checkpoints, all upstream records, source modules and original datasets, then execute:

```bash
python Code/13_Final_Biomedical_Evaluation.py --root . --audit-only
```

Expected completion messages:

```text
All locked files verified.
Preflight passed. 180 selected checkpoints frozen.
```

This verifies archive provenance, complete run coverage, selected epochs, checkpoint/validation-artifact hashes, source module digests, dataset and manifest hashes, upstream normalization/protocol records and agreement of stored validation predictions with the selected validation metrics. It returns before test inference. It is not a retraining command and does not by itself recompute test metrics.

### 8.4. Route C — Replay held-out inference

After the audit passes, use a fresh working copy containing the original Phase 12 lock artifacts and upstream data/code, without any preexisting Phase 13 cache or run metadata for the replay. Preserve the published Phase 13 directory elsewhere, untouched.

```bash
python Code/13_Final_Biomedical_Evaluation.py --root .
```

The original implementation restores selected model states strictly, uses the stored geometric coefficient, switches to evaluation mode, checks prediction membership and verifies model state is unchanged after inference. The command can resume an interrupted replay if the existing run metadata and cache checks agree. Reusing a valid cached prediction is not the same as a fresh forward pass.

Results are written under `outputs/Phase13/final_9d9b663678c5/`. In the replay copy, compare the generated outcomes with the preserved original `test_runs.csv` and `test_aggregates.csv`. Record differences and runtime metadata. The Phase 13 run records and newly generated timing/prediction files need not have identical hashes on another system; do not replace published results or label a new record as the original.

Only load trusted, verified checkpoint files. The original implementation uses PyTorch restricted weights-only loading for selected checkpoints.

### 8.5. Route D — Independent training and validation

In an isolated working copy, restore the approved Phase 09B normalization/manifests, original dataset NPZs, final Phase 10B summary, and approved contribution-review ZIP. First verify the planned workload:

```bash
python Code/12_Full_Biomedical_Evaluation.py --root . --plan-only
```

Expected plan: 180 jobs and 6,066,000 optimizer updates. Plan-only prints the job count and optimizer update count; it is not a substitute for data/prerequisite validation.

Execute the full training process on an appropriate CUDA-enabled system:

```bash
python Code/12_Full_Biomedical_Evaluation.py --root .
```

Phase 12 uses the prescribed source and upstream checks, trains exclusively on corrected training images, selects each checkpoint using clean validation ROC-AUC, evaluates validation perturbations and writes the locked review archive. The script can resume using its own matching per-job metadata and saved state; repeat the same command with the same environment and workspace after an interruption. Do not start a conflicting concurrent process in the same directory.

Fresh training creates new provenance. Even if settings match, the newly generated review archive need not have the same byte hash as the original. The original Phase 13 script has the original Phase 12 archive hash explicitly pinned; it is not designed to accept freshly retrained checkpoints as the original lock. A new held-out assessment requires a separately documented, validation-frozen protocol and new provenance identifier. Do not bypass the original lock or tune on the original test outcomes.

### 8.6. Route E — Synthetic smoke testing

Run from a clean separate test copy:

```bash
python Code/12_Full_Biomedical_Evaluation.py --root . --fixture
```

This exercises synthetic data and a reduced CPU workload. Keep resulting `fixture_` artifacts separate. A successful fixture is evidence of limited implementation functionality, not reproduction of the reported biomedical scores.

## 9. Metric, statistical and figure reproduction

### 9.1. Metric definitions

Use the exact conventions in the shared `metrics()` function in `Code/11A_Biomedical_Training_Pilot.py`, which is also used by Phase 13.

| Metric | Convention |
| --- | --- |
| ROC-AUC | Macro one-versus-rest for multiclass datasets; class-1 positive-class ROC-AUC for PneumoniaMNIST |
| Accuracy | Class prediction by argmax |
| Balanced accuracy | Mean class recall |
| Macro-F1 | Macro average of class-specific F1 scores; zero-division handling as in source |
| Macro average precision | Macro mean of one-versus-rest class average precision from the one-hot targets, including both classes for binary tasks |
| Negative log-likelihood | Mean negative natural log of true-class predicted probability; lower clamp 1e-30 |
| Brier score | Mean across images of the sum of squared probability minus one-hot target errors across classes; not divided by number of classes |
| Expected calibration error (ECE) | Top-label ECE using 15 equally spaced confidence bins, weighted by bin occupancy |
| Sensitivity and specificity | One-versus-rest, computed for every class from the confusion matrix |

For A6, the reference published result checks are:

| Dataset | ROC-AUC (mean ± sample SD) | Macro-F1 (mean ± sample SD) | Accuracy (mean ± sample SD) | Trainable parameters |
| --- | ---: | ---: | ---: | ---: |
| PathMNIST | 0.9772 ± 0.0047 | 0.8560 ± 0.0212 | 0.8878 ± 0.0220 | 597,173 |
| OrganAMNIST | 0.9922 ± 0.0008 | 0.9038 ± 0.0035 | 0.9093 ± 0.0039 | 597,241 |
| PneumoniaMNIST | 0.9414 ± 0.0208 | 0.8168 ± 0.0302 | 0.8444 ± 0.0216 | 594,343 |

These rounded values are drawn from the original Phase 13 `test_aggregates.csv`; use full stored precision for calculation. A different aggregation convention or hardware environment must be distinguished from the reported study.

### 9.2. Paired statistical procedure

Compare A6 with each comparator using matched training seeds on the same fixed dataset partitions. For every metric, calculate A6 minus comparator seed-wise differences, mean and sample standard deviation. Interpret negative differences favorably for loss/error metrics (NLL, Brier, ECE), rather than reversing their signs silently.

The exact two-sided sign-flip procedure enumerates all 2^5 sign combinations for the five matched seed differences and uses the absolute mean as the statistic. The primary multiplicity family comprises the three A6-minus-R4 ROC-AUC contrasts, one per dataset. The remaining contrasts form a separate exploratory family. Apply Holm adjustment within each family as implemented in Phase 13.

With five paired seeds the smallest possible unadjusted two-sided sign-flip p-value is 0.0625. No primary comparison crossed the adjusted 0.05 threshold. These comparisons describe seed variability conditional on fixed image partitions; SD is not a patient-level confidence interval. Do not infer clinical-level statistical independence from the image counts or conflate lack of significance with equivalence.

### 9.3. Validation robustness and interpretation

Reproduce perturbation results from the Phase 12 locked validation records:

- Clean normalized validation image (reference).
- Additive Gaussian noise in normalized space, standard deviation 0.1, using the fixed generator seed 90210.
- Contrast condition: multiply normalized image values by 0.8.

Compute perturbed minus clean metric changes for each matched seed, then summarize across seeds. These are controlled validation perturbations, not external clinical validation or perturbed test experiments.

The original qualitative explanation procedure is deterministic: use the selected A6 checkpoint of seed 481 and the first validation image from each class in fixed manifest order (9 + 11 + 2 = 22 images). Partition the normalized 64 × 64 image into sixteen nonoverlapping 16 × 16 patches, independently replace each patch by zero in normalized space and measure the signed change in the original predicted-class probability. The resulting 4 × 4 grids are descriptive spatial sensitivity maps, not anatomical masks or clinically validated lesion localizations.

### 9.4. Figures and tables

Use deposited scripts in `Code/Figures_Code/` and their corresponding source tables. Retain all original research outputs and record the actual input file hashes, plotting script version, figure caption and run selection for each revised manuscript figure.

- Convergence curves: use the original Phase 12 `epochs.csv`, summarizing matching epochs across seeds as specified in the manuscript.
- Test comparison, ablation and statistical panels: use Phase 13 `test_runs.csv`, `test_aggregates.csv` and paired comparison CSVs.
- ROC curves: the original Phase 13 archived ROC figures depict **seed 481**, not a five-seed average. For five-seed ROC plots, reconstruct curves from all five verified prediction arrays per configuration, using consistent class handling and interpolation to a common false-positive-rate grid. Label the aggregation method and dispersion explicitly; compute tabulated AUC independently from original per-seed scores.
- Calibration: use the reported 15-bin method and state whether a curve is seed-specific, averaged across seeds or pooled for a descriptive display. Do not interpret pooled repeated predictions as independent clinical evidence.
- Qualitative occlusion: use the archived validation maps and their numerical records. Do not replace them with illustrative synthetic heatmaps and present them as results.
- Architectural diagrams: distinguish schematic illustrations from measured representations.

A manuscript figure is reproducible only if its actual plotting source and data inputs are included or clearly identified. Confirm the final figure inventory before publication.

### 9.5. Resource efficiency

Trainable parameter counts exclude nontrainable buffers and frozen parameters. The Phase 12 total recorded training-run duration includes training, prototype refresh and validation performed during the timed epoch procedure; the stored values do not constitute universal device-independent wall-clock guarantees. Peak CUDA training memory is allocated-memory peak, not total system GPU memory. Test timing is synchronized batched forward-pass time divided by image count; it excludes acquisition, decoding/transfer overhead outside the timed region and clinical workflow latency. Re-measure on the reproduction device instead of claiming hardware-independent timing.

## 10. Troubleshooting

| Finding | Required action |
| --- | --- |
| Original dataset checksum mismatch | Download the exact MedMNIST+ version and resolution; preserve original bytes |
| Manifest or normalization mismatch | Restore the original Phase 09B records; do not create new partitions or edit the expected digests |
| Source mismatch | Restore the exact locked source module; check Git line-ending conversion and tag |
| Different Phase12 archive | Restore the exact original ZIP; do not create a new ZIP from its contents |
| Missing or changed selected checkpoint | Restore its original best.pt, epochs.json and val.npz from verified backup |
| Missing approved contribution review | Restore the original Contribution_Review.zip at the expected relative location |
| Existing final run configuration differs | Use a fresh replay workspace; preserve old caches and run records |
| CUDA unavailable or deterministic operation fails | Check driver/build and compatible hardware; record the error; use fixture or evidence routes if full training is not possible |
| Metric mismatch | Check membership, class order, probability normalization, metric convention, seed pairing and environment |
| Missing prediction arrays or plotting code | Report the affected reproduction route as unavailable; do not invent curves or substitute unrelated results |

## 11. Verification and release checklist

Before publishing or asserting reproduction of the biomedical study, verify:

- [ ] The GitHub tag and version-specific Zenodo archive identify the same biomedical release.
- [ ] Original source, data archives, corrected split manifests and training-only normalization pass their expected SHA-256 checks.
- [ ] The mathematical validation and approved architecture/contribution records are included.
- [ ] Phase 12 contains all 180 jobs, 9,000 epoch records, 540 validation-condition records and 180 selected-checkpoint locks.
- [ ] The original Phase 12 ZIP retains its exact approved SHA-256.
- [ ] All 180 checkpoint file sets and all reported prediction arrays pass the recorded integrity checks, where publicly distributed.
- [ ] Phase 13 audit-only completes without test scoring; the original final review confirms 180 held-out assessments.
- [ ] Recomputed aggregate metrics and statistical tables agree with the original records under the same conventions.
- [ ] Every empirical manuscript figure has its real plotting code, source data, run selection and provenance.
- [ ] Dependency versions, hardware environment and replay deviations are documented.
- [ ] Archives and metadata are checked for sensitive information and redistribution permissions.
- [ ] The public inventory accurately identifies any missing or restricted artifacts.
- [ ] Repository documentation consistently uses the new biomedical repository name, version, CC BY 4.0 licensing for eligible original materials and the correct dataset citations.

Keep `MANIFEST.sha256` synchronized with the finalized release package after all documentation and artifact updates. Verify it against a clean clone and an independently extracted copy of the deposit. Do not claim the release passed the full audit until the corresponding checks are actually performed.

## 12. Scope, limitation and citation

The experiments are image-level classifications on three public benchmarks. They do not establish patient-independent validation, multimodal fusion, clinical diagnostic suitability, universal performance superiority, external clinical generalization or equivalent performance on all hardware. Mathematical consistency checks, bounded fusion and qualitative explanations are not substitutes for biomedical validation.

The original experiment evidence distinguishes stored-result verification, locked model inference, and independent training. A fresh run on a different platform should document deviations and be reported as new evidence, not a replacement for the original locked record.

Cite the version-specific biomedical software deposit and associated manuscript using [CITATION.cff](CITATION.cff). Cite the original MedMNIST+ release and source datasets as detailed in [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md). See [LICENSE](LICENSE) for the CC BY 4.0 terms applicable to project-owned materials; third-party materials retain their respective rights and attribution obligations.

For reproducibility issues, use https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning/issues and provide the repository commit, archive version, environment, command, error message and affected artifact hashes. Do not publish private or patient-identifying information.

### Reference resources

- [MedMNIST project](https://medmnist.com/)
- [MedMNIST+ v3.0 versioned data archive](https://doi.org/10.5281/zenodo.10519652)
- [PyTorch installation guidance](https://pytorch.org/get-started/locally/)
- [PyTorch reproducibility documentation](https://pytorch.org/docs/stable/notes/randomness.html)
- [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
