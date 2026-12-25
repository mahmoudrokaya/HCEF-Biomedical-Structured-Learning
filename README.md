# HCEF-Biomedical-Structured-Learning

## Hybrid Contrastive–Ensemble Framework for Biomedical Image Classification

**Release:** v1.0.0 (biomedical study)  
**GitHub:** [HCEF-Biomedical-Structured-Learning](https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning)  
**Permanent archive:** Zenodo version-specific DOI — to be added once the biomedical deposit is published.

## 1. Project overview

This repository accompanies the biomedical image classification study of the **Hybrid Contrastive–Ensemble Framework (HCE-F)**. HCE-F integrates structured tensor feature preservation, higher-order feature interactions, supervised contrastive representation learning, and adaptive probabilistic decision fusion in a unified end-to-end architecture.

Rather than combining independently trained classifiers, the complete HCE-F configuration (A6) jointly optimizes a shared image encoder, three heterogeneous prediction heads, a contrastive projection, and a sample-dependent fusion network. Training-derived class prototypes introduce a geometric disagreement term into the decision-fusion rule.

The study evaluates HCE-F independently on three public biomedical image benchmarks representing histopathology, axial computed tomography (CT), and chest radiography. It investigates both the potential advantages and the limitations of the proposed integration through controlled comparisons, component ablations, mechanism diagnostics, probability-quality assessment, perturbation testing, and computational measurements.

The earlier HCE-F structured-data and forecasting project is preserved separately at [HCEF-Structured-Learning](https://github.com/mahmoudrokaya/HCEF-Structured-Learning). Its experiments are **not** part of this biomedical evaluation.

## 2. Methodological contributions

The implemented A6 architecture combines the following mechanisms:

- **Tensorized residual feature encoding:** a residual CNN produces a spatial feature tensor of size 4 × 4 × 128. Learnable mode-wise compression factors transform it into a 2 × 2 × 16 descriptor. Independent decoding factors and a channel-adaptive reconstruction gate retain a direct identity path.
- **Projected bilinear interactions:** two affine projections of the compressed tensor are combined element-wise to capture complementary second-order interactions without constructing a dense outer product.
- **Supervised contrastive learning:** a 64-dimensional normalized projection is trained to encourage alignment of same-class samples relative to competing classes.
- **Heterogeneous decision heads:** linear, multilayer perceptron, and scaled cosine classifiers operate on a shared 128-dimensional feature representation.
- **Prototype-guided adaptive fusion:** learned sample-dependent logits are corrected using normalized Jensen–Shannon disagreement between head probabilities and a training-derived class-prototype reference. The resulting simplex weights determine the final probability mixture.
- **Joint probability-sensitive learning:** the objective combines fused negative log-likelihood (NLL), auxiliary head supervision, supervised contrastive loss, and multiclass Brier loss.

The class-prototype bank is refreshed from the corrected training set only and remains detached from gradient computation. It is not a fourth classifier and is not estimated from validation or test images.

### Architecture and objective settings (A6)

| Setting | Value |
| --- | --- |
| Input image size | 64 × 64 |
| Final CNN feature tensor | 4 × 4 × 128 |
| Compressed tensor | 2 × 2 × 16 |
| Shared representation | 128 dimensions |
| Contrastive embedding | 64 dimensions |
| Projected bilinear descriptor | 128 dimensions |
| Classification heads | 3 |
| Contrastive temperature | 0.1 |
| Prototype temperature | 0.2 |
| Cosine-head scale | 10 |
| MLP dropout | 0.2 |
| Prototype-guided geometric coefficient | 0 during epochs 1–5; 1 during epochs 6–50 |
| Fused NLL / head NLL / contrastive / Brier coefficients | 1.0 / 0.3 / 0.2 / 0.1 |

The additional mechanisms are hypotheses about representation and decision quality, not guarantees of improved generalization, calibration, or robustness.

## 3. Biomedical datasets

The experiments use the official **MedMNIST+ Version 3.0** datasets at their native 64 × 64 resolution. Original files can be obtained from:

- MedMNIST project: <https://medmnist.com/>
- Official versioned dataset archive: <https://doi.org/10.5281/zenodo.10519652>

| Dataset | Biomedical modality | Channels | Classes | Corrected train | Validation | Test | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PathMNIST | Colorectal histopathology | 3 | 9 | 89,996 | 10,004 | 7,180 | 107,180 |
| OrganAMNIST | Axial CT | 1 | 11 | 34,561 | 6,491 | 17,778 | 58,830 |
| PneumoniaMNIST | Pediatric chest radiography | 1 | 2 | 4,682 | 524 | 621 | 5,827 |
| **Total** | — | — | — | **129,239** | **17,019** | **25,579** | **171,837** |

### Data preparation

The official partitions are retained except for 29 exact-image exclusions in PneumoniaMNIST (26 training and 3 test images). Image hashes and near-duplicate candidate screening were used to audit image-level overlap. The retained manifests and training-only channel-normalization statistics are recorded in Phase 09B.

All models use native image resolution, training-derived normalization, and matched deterministic class-balanced training schedules. Validation and test images are evaluated in their corrected manifest order. No training augmentation, external pretraining, or evaluation resampling is applied.

Image-level auditing does not establish patient-level independence or prove the absence of all near duplicates. The three benchmarks are separate image classification tasks, not multimodal fusion or direct patient-level clinical diagnosis.

See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md) for source attribution, download instructions, licensing, and dataset integrity information.

## 4. Repository structure

```text
HCEF-Biomedical-Structured-Learning/
├── README.md
├── LICENSE
├── CITATION.cff
├── CHANGELOG.md
├── REPRODUCIBILITY.md
├── DATA_AVAILABILITY.md
├── requirements.txt
├── environment.json
├── MANIFEST.sha256
├── .gitignore
├── .gitattributes
├── Code/
│   ├── 07_Validate_Mathematics_verified.py
│   ├── 08_Dataset_Investigation.py
│   ├── 09_Dataset_Acquisition_Validation.py
│   ├── 09B_Leakage_Remediation.py
│   ├── 10_HCEF_Architecture_Implementation.py
│   ├── 10B_Architecture_Protocol_Finalization.py
│   ├── 11_Contribution_Refinement.py
│   ├── 11A_Biomedical_Training_Pilot.py
│   ├── 11B_Collect_Phase11A_Results.py
│   ├── 11C_Diagnostic_Validation.py
│   ├── 11D_Prototype_Ensemble_Mechanism_Investigation.py
│   ├── 12_Full_Biomedical_Evaluation.py
│   ├── 13_Final_Biomedical_Evaluation.py
│   └── Figures_Code/
├── data/
│   ├── README.md
│   ├── pathmnist/
│   ├── organamnist/
│   └── pneumoniamnist/
├── outputs/
│   ├── Phase07_MathValidation/
│   ├── Phase08/
│   ├── Phase09/
│   ├── Phase09B/
│   ├── Phase10/
│   ├── Phase10B/
│   ├── Phase11A/
│   ├── Phase11C/
│   ├── Phase11D/
│   ├── Contribution_Refinement/
│   ├── Phase12/
│   └── Phase13/
└── Supplementary/
    ├── Mathematical_Validation/
    ├── Leakage_Audit/
    ├── Experimental_Protocols/
    ├── Statistical_Analysis/
    └── Artifact_Inventory/
```

The tree describes the intended complete working layout. Empty dataset directories and large archived output files may need to be created or populated after cloning. Keep the original relative paths: several scripts validate the exact original sources, manifests, archives, and selected checkpoints. In particular, Phase 10B defines the final architecture; the provisional Phase 10 architecture is not the final A6 model.

## 5. Experimental workflow

| Phase | Purpose |
| --- | --- |
| Phase 07 | Mathematical and implementation consistency checks |
| Phase 08 | Biomedical dataset investigation and experimental selection |
| Phase 09 | Dataset acquisition, integrity checks, and candidate overlap screening |
| Phase 09B | Exact-image leakage remediation, corrected manifests, and training normalization |
| Phase 10 | Initial architecture implementation and validation |
| Phase 10B | Final architecture and experimental protocol freeze |
| Contribution refinement | Controlled contribution assessment and approved pre-training review |
| Phase 11A/B | Pilot training and collection of pilot results |
| Phase 11C | Diagnostic validation |
| Phase 11D | Prototype–ensemble mechanism and fusion-coefficient diagnostics |
| Phase 12 | Full training, validation, checkpoint selection, and validation-only perturbation evaluation |
| Phase 13 | Locked-checkpoint held-out evaluation and final quantitative reports |

### Evaluated model configurations

| ID | Configuration |
| --- | --- |
| A6 | Complete HCE-F |
| A0 | Global-pooled single-head shared-CNN baseline |
| A5 | A6 without the Brier penalty |
| R1 | A6 without gated reconstruction; retain compression for bilinear features |
| R2 | A6 without projected bilinear interactions |
| R3 | A6 without supervised contrastive loss; retain projection and prototypes |
| R4 | Learned-logit-only fusion; geometric correction disabled |
| R6 | Uniform head weights; no prototype refresh |
| B1 | ResNet-18 |
| B2 | MobileNetV3-Small |
| B3 | EfficientNet-B0 |
| B4 | Compact internal HCE-F precursor with geometry-only fusion after warm-up |

### Main training and evaluation protocol

| Setting | Value |
| --- | --- |
| Datasets | 3 |
| Configurations | 12 |
| Matched training seeds | 481, 482, 483, 484, 485 |
| Completed training runs | 180 |
| Epochs per run | 50 |
| Batch size | 64 |
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0001 |
| Learning-rate schedule | Per-step cosine decay |
| Data augmentation / external pretraining | None / none |
| Checkpoint selection | Highest clean validation ROC-AUC; earliest epoch in a tie |
| Final test policy | Frozen validation-selected checkpoints; no test-based fitting or tuning |

The evaluation includes 9,000 epoch records and 180 final selected-checkpoint test assessments. The primary contrast is A6 versus learned-only fusion (R4), examined independently for each dataset. The statistical comparisons use matched seed differences and exact sign-flip procedures with Holm adjustment. Seed variability is not a patient-level confidence interval.

## 6. Principal experimental results

The following results are from the completed Phase 13 evaluation of A6. Values are mean ± sample standard deviation across the five training seeds.

| Dataset | ROC-AUC | Macro-F1 | Accuracy | Trainable parameters |
| --- | ---: | ---: | ---: | ---: |
| PathMNIST | 0.9772 ± 0.0047 | 0.8560 ± 0.0212 | 0.8878 ± 0.0220 | 597,173 |
| OrganAMNIST | 0.9922 ± 0.0008 | 0.9038 ± 0.0035 | 0.9093 ± 0.0039 | 597,241 |
| PneumoniaMNIST | 0.9414 ± 0.0208 | 0.8168 ± 0.0302 | 0.8444 ± 0.0216 | 594,343 |

ROC-AUC is macro one-versus-rest for multiclass tasks and positive-class ROC-AUC for PneumoniaMNIST.

### Interpretation

- A6 achieved high absolute discrimination with approximately 0.60 million parameters, using about 94.7% fewer parameters than ResNet-18 and 85.1% fewer than EfficientNet-B0.
- A6 exceeded MobileNetV3-Small in ROC-AUC and macro-F1 on PathMNIST and PneumoniaMNIST, but did not achieve the best mean ROC-AUC or macro-F1 among principal comparators on any benchmark.
- The geometric correction produced limited incremental effects relative to learned-only fusion and no primary comparison was significant at 0.05 after adjustment.
- On PneumoniaMNIST, high pneumonia sensitivity (98.55%) coexisted with lower specificity (61.11%), and probability calibration remained imperfect.
- Controlled validation perturbations showed greater sensitivity to contrast reduction than to the examined additive Gaussian noise.

No clinical validation, universal superiority, validated lesion localization, external transfer, or hardware-independent deployment claim is made.

The authoritative data source is `test_aggregates.csv` inside:

```text
outputs/Phase13/final_9d9b663678c5/Final_Biomedical_Review.zip
```

Additional files in this archive contain the per-run metrics, class-level results, calibration bins, paired comparisons, validation perturbation results, and model provenance.

## 7. Software requirements

The original evaluation recorded the following environment:

| Component | Recorded configuration |
| --- | --- |
| Python | 3.10 or later required by the workflow |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| NumPy | 2.2.6 |
| CUDA | 12.8 |
| GPU | NVIDIA GeForce RTX 5070 |

Use [environment.json](environment.json) and [requirements.txt](requirements.txt) for the full release environment. Install the appropriate PyTorch build for your system using the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). The original full Phase 12 training script requires CUDA; the explicitly synthetic fixture mode is an isolated CPU smoke test. Exact runtime and numerical behavior are not guaranteed on different hardware.

### Installation

```bash
git clone https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning.git
cd HCEF-Biomedical-Structured-Learning
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Linux/macOS:

```bash
source .venv/bin/activate
```

Install the appropriate PyTorch/torchvision build, then install remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Verify the resulting installed versions and CUDA support before running full training. Do not use an unreviewed dependency lock generated on a different environment as evidence of exact reproduction.

## 8. Running and reproducing the experiments

Run the commands from the repository root. Use explicit `--root .` rather than relying on machine-specific paths embedded in earlier phase scripts.

### 8.1. Download the original datasets

Download these exact archives from the official MedMNIST+ record, preserving the filenames:

| Dataset archive | Required local path |
| --- | --- |
| [pathmnist_64.npz](https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1) | `data/pathmnist/pathmnist_64.npz` |
| [organamnist_64.npz](https://zenodo.org/records/10519652/files/organamnist_64.npz?download=1) | `data/organamnist/organamnist_64.npz` |
| [pneumoniamnist_64.npz](https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1) | `data/pneumoniamnist/pneumoniamnist_64.npz` |

Verify the source hashes before loading. Do not replace the corrected Phase 09B manifests by newly randomized splits.

### 8.2. Restore the frozen evaluation artifacts

Consult the version-specific Zenodo release and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the exact published downloadable inventory. The planned archive distribution consists of:

- `HCEF_Biomedical_Code_and_Protocol.zip`
- `HCEF_Biomedical_Results_and_Evidence.zip`
- `HCEF_Biomedical_Locked_Checkpoints.zip`
- `HCEF_Biomedical_Test_Predictions.zip`

Availability and access terms must be confirmed against the deposited version. Large files need not be present in the GitHub clone. Extract each available archive into a clean working repository layout while preserving relative paths. Check the SHA-256 manifest and avoid overwriting any existing original artifacts on the research machine.

The principal frozen paths are:

```text
outputs/Phase09B/20261217T012006_336726Z/
outputs/Phase10B/20261217T060729_157026Z/
outputs/Phase11D/20261217T205144_216090Z/
outputs/Phase12/full_9d9b663678c5/Full_Evaluation_Review.zip
outputs/Phase13/final_9d9b663678c5/Final_Biomedical_Review.zip
```

For each of the 180 selected checkpoint sets, Phase 13 requires the original `best.pt`, `epochs.json`, and `val.npz` files stored under:

```text
outputs/Phase12/full_9d9b663678c5/<dataset>/<seed>/<configuration>/
```

The original Phase 12 review archive SHA-256 is:

```text
07aba369d4629d14fefb187ba75136dd82e67d73044999cb7de20b989c72588a
```

Recreating this ZIP from its expanded contents will typically change its hash. Preserve the original bytes.

### 8.3. Verify the original locked evaluation

With the original files and datasets restored:

```bash
python Code/13_Final_Biomedical_Evaluation.py --root . --audit-only
```

This runs the original validation/checkpoint preflight and does not score the test set. A successful verification reports that all locked files have been verified and that 180 selected checkpoints are frozen.

### 8.4. Recompute metrics and figures from stored predictions

Where deposited and authorized, the cached held-out prediction arrays are organized as:

```text
outputs/Phase13/final_9d9b663678c5/predictions/<dataset>/<seed>/<configuration>.npz
```

Use the stored labels and probabilities to recompute ROC curves, precision–recall curves, probability scores, reliability diagrams, and classification outcomes. Validate the recorded array hashes and membership against the manifests before use. Plotting utilities are organized under `Code/Figures_Code/`; supporting results are under `Supplementary/Statistical_Analysis/`. The original archived Phase 13 ROC plots describe seed 481; five-seed results must use the arrays for all five seeds.

### 8.5. Replay fixed-checkpoint test inference

Use a **separate fresh working copy**, preserving the original frozen Phase 12 artifacts while omitting previously generated Phase 13 caches and run metadata if fresh inference is required:

```bash
python Code/13_Final_Biomedical_Evaluation.py --root .
```

This is an evaluation-only operation. No model training, test-based tuning, threshold optimization, prototype refitting, or calibration fitting is performed.

### 8.6. Plan or rerun the training experiment

In a separate workspace, with the original approved Phase 09B, Phase 10B and contribution-review prerequisites restored:

```bash
python Code/12_Full_Biomedical_Evaluation.py --root . --plan-only
```

To execute the full training and validation workflow on a suitable CUDA-enabled GPU:

```bash
python Code/12_Full_Biomedical_Evaluation.py --root .
```

For an isolated synthetic smoke test in a clean separate workspace containing the required code:

```bash
python Code/12_Full_Biomedical_Evaluation.py --root . --fixture
```

The full training experiment involves 180 runs and can require substantial GPU time and storage. The original Phase 13 implementation pins the SHA-256 of the original reviewed Phase 12 archive. A newly trained set of checkpoints constitutes new provenance and is not accepted as the original frozen evaluation; do not change integrity checks to force acceptance. Any new training/test experiment must be separately documented and verified.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the detailed reproduction and integrity procedure.

## 9. Supplementary materials

| Directory | Purpose |
| --- | --- |
| `Supplementary/Mathematical_Validation/` | Tensor shapes, equivalence, gradient and probability consistency |
| `Supplementary/Leakage_Audit/` | Image-level duplicate screening and corrected membership |
| `Supplementary/Experimental_Protocols/` | Architecture, configurations and approved training/evaluation settings |
| `Supplementary/Statistical_Analysis/` | Paired comparisons, ROC, calibration, robustness and mechanism diagnostics |
| `Supplementary/Artifact_Inventory/` | File inventory, checkpoint/prediction provenance and integrity hashes |

The GitHub repository is intended to distribute source code, documentation and lightweight results. Larger model, prediction and evidence archives are intended for versioned Zenodo preservation. Check the published file inventory and access conditions; the absence of a large file in GitHub does not imply it is available elsewhere until the deposit is verified.

## 10. Citation, licensing and contact

Please cite the biomedical manuscript and the version-specific Zenodo software/archive DOI when available. Use [CITATION.cff](CITATION.cff) to obtain the verified software citation.

For dataset attribution, cite the official [MedMNIST+ v3.0 record](https://doi.org/10.5281/zenodo.10519652) and the corresponding source-dataset publications listed by the [MedMNIST project](https://medmnist.com/).

See [LICENSE](LICENSE) for software licensing terms. Third-party datasets and other artifacts are governed by their own applicable licenses; the software license does not transfer ownership or override source-data restrictions.

Report reproducibility problems through the repository's [GitHub Issues](https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning/issues). Include the release version, environment, reproduction command, and a non-sensitive description of the discrepancy. Do not submit patient-identifying information or credentials.
