# Data Availability

## HCEF-Biomedical-Structured-Learning

**Software release:** v1.0.0  
**Study:** Hybrid Contrastive–Ensemble Framework for Biomedical Image Classification (HCE-F)  
**GitHub repository:** <https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning>  
**Biomedical reproducibility archive:** Version-specific Zenodo DOI to be added once the deposit is published.

This document identifies the original biomedical datasets, their provenance and access conditions, the corrected experimental partitions, and the research artifacts needed to reproduce the reported results. It complements [README.md](README.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [LICENSE](LICENSE), and [CITATION.cff](CITATION.cff).

The biomedical study does not use the Jena Climate dataset, Breast Cancer Wisconsin (Diagnostic) dataset, UCI Heart Disease dataset, or the older tabular medical dataset from the preceding HCE-F project. Those experiments remain associated with the separate [HCEF-Structured-Learning repository](https://github.com/mahmoudrokaya/HCEF-Structured-Learning).

## 1. Data availability statement

The study uses three publicly distributed biomedical image classification benchmarks from **MedMNIST+ version 3.0**, in their official 64 × 64 image format: PathMNIST, OrganAMNIST, and PneumoniaMNIST. The original datasets are available from the [MedMNIST project](https://medmnist.com/) and the [version-specific Zenodo dataset record](https://doi.org/10.5281/zenodo.10519652), without requiring access to a private hospital database.

The experimental workflow retains the official dataset partitions except for documented exact-image exclusions in PneumoniaMNIST. Corrected split manifests, training-only normalization records, mathematical and implementation validation reports, evaluation summaries, and reproducibility materials are intended for distribution through the biomedical GitHub repository and its versioned Zenodo companion archive, subject to file-level integrity checks and redistribution authorization.

Large model checkpoints and prediction archives are intended for the Zenodo companion deposit rather than routine inclusion in GitHub. Their actual availability must be confirmed against the published deposit inventory. The DOI above identifies the **source dataset release**, not the HCE-F software or research-results deposit.

No new patient recruitment, private clinical-record collection, external clinical cohort, or cross-modality patient-level linkage is part of the reported biomedical evaluation.

## 2. Original biomedical datasets

### 2.1. Dataset provenance and scope

| Dataset | Imaging modality | Classification task | Source material |
| --- | --- | --- | --- |
| PathMNIST | RGB colorectal histopathology | Nine tissue categories | Hematoxylin-and-eosin histology patches derived from the NCT-CRC-HE-100K collection and its associated validation cohort |
| OrganAMNIST | Grayscale axial computed tomography (CT) | Eleven anatomical organ categories | LiTS CT volumes and corresponding organ-localization annotations |
| PneumoniaMNIST | Grayscale pediatric chest radiography | Normal versus pneumonia | Pediatric chest radiograph collection described by Kermany et al. |

These datasets are modeled independently. They are image-level classification benchmarks, not paired multimodal images from the same individuals, clinical segmentation datasets for this experiment, or direct patient-level diagnostic outcomes.

### 2.2. Official repository and version

- **Dataset:** MedMNIST+ v3.0
- **Release date:** 16 January 2024
- **Version-specific data DOI:** [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)
- **Original project website:** <https://medmnist.com/>
- **Original dataset publication:** [Yang et al., Scientific Data, 2023](https://doi.org/10.1038/s41597-022-01721-8)
- **Image resolution used in this study:** 64 × 64 pixels
- **Archive format:** NumPy compressed NPZ
- **Dataset license:** Creative Commons Attribution 4.0 International (CC BY 4.0) for the three selected MedMNIST+ subsets, as stated in the versioned data record.

The MedMNIST+ distribution includes other datasets and resolutions. They are not interchangeable with the three versioned archives used here. In particular, the 28 × 28, 128 × 128, and 224 × 224 variants must not be substituted when reproducing this study.

### 2.3. Direct download links

| Original archive | Download | Approximate archive size reported by Zenodo | Required local path |
| --- | --- | ---: | --- |
| pathmnist_64.npz | [Download](https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1) | 1.1 GB | `data/pathmnist/pathmnist_64.npz` |
| organamnist_64.npz | [Download](https://zenodo.org/records/10519652/files/organamnist_64.npz?download=1) | 200.4 MB | `data/organamnist/organamnist_64.npz` |
| pneumoniamnist_64.npz | [Download](https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1) | 20.6 MB | `data/pneumoniamnist/pneumoniamnist_64.npz` |

The raw biomedical NPZ archives need not be duplicated in the project's GitHub or Zenodo deposit. Retrieve the original files directly from their authoritative versioned record, retain the original filenames and verify their checksums.

The quoted download sizes are approximate archive sizes, not total space required for extraction, training, or checkpoint storage.

## 3. Data directory and file structure

Download the original data into the following layout, relative to the biomedical repository root:

```text
HCEF-Biomedical-Structured-Learning/
└── data/
    ├── README.md
    ├── pathmnist/
    │   └── pathmnist_64.npz
    ├── organamnist/
    │   └── organamnist_64.npz
    └── pneumoniamnist/
        └── pneumoniamnist_64.npz
```

If the original archives are not part of the Git clone, create the appropriate directories before downloading.

All three NPZ files contain the original image and label arrays for the official training, validation and test splits:

```text
train_images
train_labels
val_images
val_labels
test_images
test_labels
```

PathMNIST has three image channels; OrganAMNIST and PneumoniaMNIST each have one grayscale channel. The implementation converts the arrays into the expected channel-first model input format. The class labels retain the original MedMNIST integer coding.

Do not alter, resize, overwrite, or recompress the source NPZ files. The corrected experiment is represented by explicit retained-image manifests, not by modifying the original dataset archives.

## 4. Source-data integrity and checksums

The following MD5 values are published by the official MedMNIST+ v3.0 Zenodo record and agree with the values specified in `Code/09_Dataset_Acquisition_Validation.py`.

| Archive | Published MD5 |
| --- | --- |
| pathmnist_64.npz | `55aa9c1e0525abe5a6b9d8343a507616` |
| organamnist_64.npz | `2dcccc29b88e6da5a01161ef20cda288` |
| pneumoniamnist_64.npz | `8f4eceb4ccffa70c672198ea285246c6` |

The stronger SHA-256 values below are recorded in the original HCE-F implementation and used to pin the exact dataset bytes for reproducibility:

```text
1e7fc200dd5aac79f39f0da26178be801ffac8e6d59c8533e51acebae953745a  data/pathmnist/pathmnist_64.npz
7c39150fd57085477a9f0b7f1dcec76eae366f578f4e600653ddc15d46aab6e0  data/organamnist/organamnist_64.npz
97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756  data/pneumoniamnist/pneumoniamnist_64.npz
```

Use these SHA-256 values as the project-level integrity reference, rather than relying solely on filename or archive size.

### 4.1. Verify the original archives

Windows PowerShell, run from the repository root:

```powershell
Get-FileHash data/pathmnist/pathmnist_64.npz -Algorithm SHA256
Get-FileHash data/organamnist/organamnist_64.npz -Algorithm SHA256
Get-FileHash data/pneumoniamnist/pneumoniamnist_64.npz -Algorithm SHA256
```

On Linux or another system with `sha256sum`:

```bash
sha256sum data/pathmnist/pathmnist_64.npz
sha256sum data/organamnist/organamnist_64.npz
sha256sum data/pneumoniamnist/pneumoniamnist_64.npz
```

For a portable automated check, execute the following Python code from the repository root:

```python
from hashlib import sha256
from pathlib import Path

expected = {
    "data/pathmnist/pathmnist_64.npz":
        "1e7fc200dd5aac79f39f0da26178be801ffac8e6d59c8533e51acebae953745a",
    "data/organamnist/organamnist_64.npz":
        "7c39150fd57085477a9f0b7f1dcec76eae366f578f4e600653ddc15d46aab6e0",
    "data/pneumoniamnist/pneumoniamnist_64.npz":
        "97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756",
}

for filename, checksum in expected.items():
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(filename)
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise RuntimeError(f"SHA-256 mismatch: {filename}")
    print(f"VERIFIED: {filename}")
```

If a file is absent or any digest differs, stop and restore the exact original archive. Do not replace the pinned checksum to accommodate an incorrectly downloaded or repackaged file.

## 5. Original and corrected experimental partitions

### 5.1. Original official partitions

These are the original memberships of the MedMNIST+ archives before the study's exact-image correction:

| Dataset | Classes | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| PathMNIST | 9 | 89,996 | 10,004 | 7,180 | 107,180 |
| OrganAMNIST | 11 | 34,561 | 6,491 | 17,778 | 58,830 |
| PneumoniaMNIST | 2 | 4,708 | 524 | 624 | 5,856 |
| **Total** | — | **129,265** | **17,019** | **25,582** | **171,866** |

### 5.2. Corrected experimental partitions

The following counts define the dataset membership used by all configurations in the biomedical training and evaluation:

| Dataset | Channels | Classes | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PathMNIST | 3 | 9 | 89,996 | 10,004 | 7,180 | 107,180 |
| OrganAMNIST | 1 | 11 | 34,561 | 6,491 | 17,778 | 58,830 |
| PneumoniaMNIST | 1 | 2 | 4,682 | 524 | 621 | 5,827 |
| **Total** | — | — | **129,239** | **17,019** | **25,579** | **171,837** |

The counts refer to image observations rather than unique patients, scans, slides, or clinical encounters.

### 5.3. Exact-image exclusions and near-duplicate review

The acquisition and leakage-remediation phases investigate the official partitions using SHA-256 image-content hashes and perceptual candidate screening.

For exact-image groups with consistent labels, the retained record follows the priority test, validation, training, and then the lowest original index within the selected split. Conflicting-label groups require separate review; no such group was identified in the final records.

The correction excludes 29 exact-image records from PneumoniaMNIST:

| Dataset | Training exclusions | Validation exclusions | Test exclusions | Total excluded |
| --- | ---: | ---: | ---: | ---: |
| PathMNIST | 0 | 0 | 0 | 0 |
| OrganAMNIST | 0 | 0 | 0 | 0 |
| PneumoniaMNIST | 26 | 0 | 3 | 29 |
| **Total** | **26** | **0** | **3** | **29** |

The near-duplicate screen identified 8,672 candidate pairs with a 64-bit difference-hash search at Hamming radius 3. The subsequent review used aligned structural similarity, normalized mean absolute error, normalized root-mean-square error, Pearson correlation and peak signal-to-noise ratio. No retained near-duplicate candidates were excluded under the recorded adjudication procedure.

These checks provide image-level overlap remediation within the documented search scope. They do not establish the absence of all near duplicates, nor do they prove patient-, slide-, or scan-level independence. The original MedMNIST archives remain unchanged.

## 6. Corrected dataset manifests and normalization

### 6.1. Phase 09B records

The authoritative retained-image membership and preprocessing records are located under:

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

| Record | Purpose |
| --- | --- |
| `01_all_candidates.csv` | Candidate image-pair screening evidence |
| `02_exact_remediation.csv` | Exact-image correction records |
| `03_class_distributions.csv` | Comparison of official and corrected class distributions |
| `04_review_queue.csv` | Candidate records requiring review under the designated criteria |
| `05_readiness.csv` | Dataset readiness and audit decisions |
| `06_training_normalization.json` | Full-precision channel means and standard deviations from corrected training data |
| `07_summary.json` | Phase 09B summary, decision scope and limitations |
| `*_corrected_manifest.csv` | Dataset-specific retained-image membership, split, original index, class label and image hash |

The corrected manifests and normalization records are necessary data derivatives of the biomedical experiments. The publicly distributable records should be included in the companion release, subject to privacy and rights checks.

### 6.2. Expected manifest hashes

The original raw-byte SHA-256 values recorded by the implementation are:

| Manifest file | Expected SHA-256 |
| --- | --- |
| pathmnist_corrected_manifest.csv | `da50cdbc633c3c4c2c7cea5c93cfc985884df9f7c7f19b984b21ebe5fc00b0f2` |
| organamnist_corrected_manifest.csv | `65b509aeec5db4342d094d88b8bd6b50397f3c592c78e889802478dbdc1af884` |
| pneumoniamnist_corrected_manifest.csv | `2db93b663a6e0cdf35f77971f645779dd71290e03bf866e94c78933902abe21d` |
| 06_training_normalization.json | `b2d567e1dbc6ecd616b9458dd3af85c311174c600e719ddbbc8b6cc38f73f196` |

Restore these files using their original relative paths and content. Preserve manifest row ordering and membership. Re-exporting the files, changing line endings, or recalculating statistics can change their hashes and invalidate the locked evaluation.

### 6.3. Training-only data normalization

The image data are converted to floating-point values in the unit interval by division by 255, then channel-normalized using means and standard deviations estimated exclusively from all pixels of the corrected training images.

| Dataset | Channel mean(s) | Channel standard deviation(s) |
| --- | --- | --- |
| PathMNIST | (0.740517, 0.532951, 0.705796) | (0.140415, 0.195245, 0.138761) |
| OrganAMNIST | 0.468053 | 0.285758 |
| PneumoniaMNIST | 0.571613 | 0.174067 |

The table shows rounded values for documentation. Use the full-precision constants in `06_training_normalization.json` for numerical reproduction.

No validation- or test-derived normalization, training augmentation, external pretraining, or additional clinical covariates were used. Class-balanced mini-batches are drawn only from training membership. Validation and test data retain their corrected manifest order and are not resampled. All ablations and reference architectures use the same corrected per-dataset partitions.

## 7. Generated research data and availability

The new biomedical evidence comprises the mathematical validation, data audits, architecture and contribution records, pilot and diagnostic experiments, and the complete Phase 12–13 evaluation.

The final experiment covers three datasets, 12 model configurations, and five matched training seeds (481–485), yielding 180 training runs and 180 validation-selected checkpoints. The 9,000 epoch records and test summaries are derived research data, not new patient observations.

### 7.1. Authoritative evaluation sources

| Artifact | Expected location |
| --- | --- |
| Mathematical validation | `outputs/Phase07_MathValidation/` and original Phase 07B validation archive |
| Acquisition and leakage evidence | `outputs/Phase09/`, `outputs/Phase09B/` |
| Final architecture protocol | `outputs/Phase10B/20261217T060729_157026Z/` |
| Contribution refinement | `outputs/Contribution_Refinement/` |
| Pilot and diagnostic outputs | `outputs/Phase11A/`, `outputs/Phase11C/`, `outputs/Phase11D/` |
| Full validation review | `outputs/Phase12/full_9d9b663678c5/Full_Evaluation_Review.zip` |
| Final held-out evaluation | `outputs/Phase13/final_9d9b663678c5/Final_Biomedical_Review.zip` |
| Publication figure code | `Code/Figures_Code/` |
| Reviewed supplementary documentation and evidence | `Supplementary/` |

The original final evaluation archive preserves the per-run and aggregate performance metrics, paired statistical comparisons, calibration summaries, class-level outcomes, perturbation robustness results and validation-only qualitative sensitivity records. The full held-out prediction arrays are separate from the original final review ZIP.

The complete original selected-checkpoint replay requires 180 sets of `best.pt`, `epochs.json`, and `val.npz`, preserving their original dataset/seed/configuration hierarchy. The corresponding held-out prediction archive is expected to contain 180 individual prediction NPZ arrays, subject to release verification.

### 7.2. Planned GitHub and Zenodo distribution

| Resource | Intended distribution |
| --- | --- |
| Original MedMNIST+ datasets | Original public [source dataset archive](https://doi.org/10.5281/zenodo.10519652); download separately |
| Source code and release documentation | Biomedical GitHub repository, with versioned source archive |
| Corrected manifests, normalization and protocol records | Versioned biomedical Zenodo deposit and/or tracked lightweight repository records |
| Review ZIPs, mathematical and diagnostic evidence, statistical reports | Versioned biomedical Zenodo deposit and/or reviewed lightweight repository outputs |
| Selected model checkpoints and validation arrays | Versioned biomedical Zenodo deposit |
| Per-seed held-out prediction arrays | Versioned biomedical Zenodo deposit |
| Supporting manuscript figure code and verified figure inputs | GitHub and/or versioned biomedical Zenodo deposit |

The planned companion deposit packages are:

- `HCEF_Biomedical_Code_and_Protocol.zip`
- `HCEF_Biomedical_Results_and_Evidence.zip`
- `HCEF_Biomedical_Locked_Checkpoints.zip`
- `HCEF_Biomedical_Test_Predictions.zip`

The release inventory, audit report, and package checksum manifest should describe the actual deposited files and their hashes. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for restoration and verification instructions.

This section specifies the intended distribution rather than claiming that all packages have already been published. After publication, insert the actual version-specific biomedical Zenodo DOI, confirm access to every file described as public, and disclose any missing or restricted artifacts. Do not substitute an earlier HCE-F repository DOI or the MedMNIST+ DOI for the biomedical deposit.

## 8. Licensing, privacy and research-use limitations

### 8.1. Licensing and attribution

The [MedMNIST+ v3.0 data record](https://doi.org/10.5281/zenodo.10519652) identifies the selected datasets as licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The exception for DermaMNIST (CC BY-NC 4.0) does not apply to this study because DermaMNIST was not used.

This project's own eligible materials are also distributed under CC BY 4.0, as specified in [LICENSE](LICENSE). This license statement does not transfer ownership of third-party materials or override their independently applicable terms. The MedMNIST software, if used separately, is identified by its upstream project as Apache-2.0 licensed. Refer to the source publications, original dataset terms and upstream notices when reusing or redistributing third-party materials.

When sharing the data or authorized derivatives, retain their source attribution, relevant license information, and a clear indication of the exact-image membership modification introduced by the study. Cite both the MedMNIST+ data release and the original source publications. Do not redistribute research materials whose rights or privacy status have not been established.

### 8.2. Privacy and scope of human data

The study is a secondary analysis of publicly distributed benchmark image data. It does not introduce newly collected patient records, direct patient identifiers, or linkage with private clinical records. Patient identifiers are not available in the NPZ files for independent patient-level auditing by this study.

The following safeguards apply to the companion archive:

- Publish only reviewed and authorized derived materials.
- Inspect archived metadata, logs, prediction files and explanation images for potentially identifying information, private paths or credentials.
- Retain the original data-source citations and conditions of use.
- Do not claim that image-level leakage remediation proves patient-, scan-, or slide-level independence.
- Report restricted or unavailable artifacts explicitly if they cannot be publicly released.

The datasets and results are used for research on benchmark image classification. They do not establish clinical diagnostic suitability, external clinical generalization, or clinically validated lesion localization. Ethical or institutional approval declarations, if required by a journal or institution, must be made separately using the verified facts and applicable requirements; public access alone is not a universal ethics-exemption determination.

## 9. Dataset and source-publication citations

When using this biomedical release, cite the related HCE-F manuscript, the version-specific software/evidence archive once published, and the applicable data sources.

### 9.1. MedMNIST+ dataset and benchmark

- Yang, J.; Shi, R.; Wei, D.; Liu, Z.; Zhao, L.; Ke, B.; Pfister, H.; Ni, B. (2024). *[MedMNIST+] 18x standardized datasets for 2D and 3D biomedical image classification with multiple size options: 28 (MNIST-like), 64, 128, and 224* (Version 3.0) [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.10519652>
- Yang, J.; Shi, R.; Wei, D.; Liu, Z.; Zhao, L.; Ke, B.; Pfister, H.; Ni, B. (2023). MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41. <https://doi.org/10.1038/s41597-022-01721-8>

### 9.2. Original biomedical source publications

**PathMNIST**

- Kather, J. N.; Halama, N.; Marx, A. (2018). *100,000 histological images of human colorectal cancer and healthy tissue* (Version v0.1) [Data set]. Zenodo. <https://doi.org/10.5281/zenodo.1214456>
- Kather, J. N.; Krisam, J.; et al. (2019). Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study. *PLOS Medicine*, 16(1), e1002730. <https://doi.org/10.1371/journal.pmed.1002730>

**OrganAMNIST**

- Bilic, P.; Christ, P.; Li, H. B.; et al. (2023). The Liver Tumor Segmentation Benchmark (LiTS). *Medical Image Analysis*, 84, 102680. <https://doi.org/10.1016/j.media.2022.102680>
- Xu, X.; Zhou, F.; Liu, B.; Fu, D.; Bai, X. (2019). Efficient multiple organ localization in CT image using 3D region proposal network. *IEEE Transactions on Medical Imaging*, 38(8), 1885–1898. <https://doi.org/10.1109/TMI.2019.2894854>

**PneumoniaMNIST**

- Kermany, D. S.; Goldbaum, M.; Cai, W.; et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.e9. <https://doi.org/10.1016/j.cell.2018.02.010>

These source citations complement the official MedMNIST+ release; they do not change the fixed input archive version. For complete source-author lists and any additional required dataset citations, use the linked publications and the official [MedMNIST project website](https://medmnist.com/).

## 10. Reproducibility and contact

To reproduce the experiments, follow [REPRODUCIBILITY.md](REPRODUCIBILITY.md) after downloading the exact data, verifying the original archive digests, restoring the corrected manifests and normalization, and confirming the availability of the required frozen evaluation files.

For data-access, integrity or reproduction issues, contact the project through:

<https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning/issues>

Provide the dataset name, version, expected archive path, computed checksum, relevant repository commit and a non-sensitive description of the issue. Do not include private patient information or credentials.

### Release-completion checklist

- [ ] Confirm the biomedical GitHub v1.0.0 tag.
- [ ] Insert the version-specific biomedical Zenodo DOI after publication.
- [ ] Confirm that all publicly described research artifacts are actually accessible.
- [ ] Verify the original source-data and manifest checksums.
- [ ] Publish the approved archive inventory and integrity manifest.
- [ ] Record any artifact restrictions, missing files or independently applicable licenses.
- [ ] Keep the manuscript's Data Availability Statement, Code Availability Statement, GitHub documentation and Zenodo metadata consistent.
