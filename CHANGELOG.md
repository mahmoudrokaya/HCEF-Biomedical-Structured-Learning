# Changelog

All notable changes to **HCEF-Biomedical-Structured-Learning** will be recorded in this file.

This repository is the independent biomedical implementation of the Hybrid Contrastive–Ensemble Framework (HCE-F). The earlier [HCEF-Structured-Learning](https://github.com/mahmoudrokaya/HCEF-Structured-Learning) project, including its tabular classification and climate forecasting experiments, remains separate. Versions and results from that repository are not part of this repository's release history.

## [1.0.0] — Initial biomedical research release

**Release status:** Prepared for publication; the release date, GitHub tag and version-specific Zenodo archive DOI will be confirmed at publication.

### Added — Biomedical image classification

- End-to-end HCE-F architecture for independently trained biomedical image classification tasks.
- Residual CNN feature extraction with learnable tensor compression, independent tensor reconstruction and channel-adaptive gated residual feature preservation.
- Projected bilinear feature interactions and a shared 128-dimensional representation.
- Supervised contrastive learning with a 64-dimensional normalized embedding.
- Three heterogeneous prediction heads: linear, multilayer perceptron and scaled cosine.
- Sample-dependent probabilistic fusion using learned logits and normalized Jensen–Shannon disagreement with a training-derived class-prototype reference.
- Training-only prototype refresh, with geometric fusion activated after the initial five-epoch warm-up in the full A6 configuration.
- Unified optimization combining fused negative log-likelihood, auxiliary head supervision, supervised contrastive loss and multiclass Brier loss.

### Added — Biomedical datasets and data preparation

- Official [MedMNIST+ v3.0](https://doi.org/10.5281/zenodo.10519652) source archives at 64 × 64 resolution: PathMNIST (histopathology), OrganAMNIST (axial CT) and PneumoniaMNIST (chest radiography).
- Dataset-acquisition and integrity checks, corrected split manifests, class-distribution evidence and training-only channel normalization.
- Image-level exact-duplicate and near-duplicate candidate auditing (Phase 09 and Phase 09B).

### Fixed — Dataset membership integrity during experiment preparation

- Excluded 29 exact-image duplicate records from PneumoniaMNIST: 26 training records and three test records.
- Retained the official partitions in PathMNIST and OrganAMNIST without exact-image exclusions.
- Preserved the original public dataset archives unchanged; exclusions are represented by corrected manifests.
- Recorded 8,672 near-duplicate candidate pairs and their screening evidence. No additional near-duplicate exclusions were made under the adopted review criteria.

The corrected experimental membership contains 171,837 images: 129,239 training, 17,019 validation and 25,579 test images. Image-level auditing does not establish patient-level independence or the absence of every possible near duplicate.

### Added — Controlled experiment and evaluation workflow

- Phase 07–10B: mathematical validation, dataset selection and acquisition, leakage remediation, architecture implementation and protocol finalization.
- Phase 11A–11D and contribution refinement: pilot training, collection of results, diagnostic validation, and investigation of the prototype–ensemble fusion mechanism.
- Phase 12: complete training and validation across 12 configurations, three datasets and five matched seeds (481–485), resulting in 180 training runs and 9,000 epoch records.
- Controlled component ablations and comparisons with ResNet-18, MobileNetV3-Small, EfficientNet-B0 and the internal HCE-F precursor.
- Phase 13: evaluation of all 180 frozen validation-selected checkpoints on the corrected held-out test partitions, without test-based training, model selection, prototype fitting or calibration fitting.
- Per-run and aggregate metrics, ROC analysis, per-class sensitivity and specificity, probability-quality assessment, paired seed comparisons and multiplicity-adjusted statistical evaluation.
- Validation-only Gaussian-noise and contrast perturbation experiments and 22 descriptive validation-image occlusion maps.
- Resource-efficiency measurements, including trainable parameters, recorded training duration, CUDA allocated-memory peaks and synchronized batched inference times.

### Added — Reproducibility and research evidence

- Explicit versioned dataset links and MD5/SHA-256 checksums.
- Locked source, dataset, manifest and selected-checkpoint provenance checks.
- Audit-only and fixed-checkpoint inference procedures, separate from independent training and synthetic smoke testing.
- Prescribed release layout for implementation, corrected data manifests, original experiment outputs and supplementary evidence.
- Instructions for CPU/CUDA installation and documented original PyTorch, torchvision and NumPy versions.
- Publication figure utilities and instructions distinguishing seed-specific ROC plots from multi-seed summaries.
- Repository documentation: [README.md](README.md), [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md), [requirements.txt](requirements.txt), [CITATION.cff](CITATION.cff), and [LICENSE](LICENSE).
- CC BY 4.0 licensing for eligible original project materials, with third-party data and software retaining their respective licenses.

### Experimental verification

The original Phase 12 records report `VALIDATION_COMPLETE_TEST_LOCKED`; the original Phase 13 records report `FINAL_EVALUATION_COMPLETE`.

The principal A6 test results are summarized below as mean ± sample standard deviation across the five training seeds.

| Dataset | ROC-AUC | Macro-F1 | Accuracy |
| --- | ---: | ---: | ---: |
| PathMNIST | 0.9772 ± 0.0047 | 0.8560 ± 0.0212 | 0.8878 ± 0.0220 |
| OrganAMNIST | 0.9922 ± 0.0008 | 0.9038 ± 0.0035 | 0.9093 ± 0.0039 |
| PneumoniaMNIST | 0.9414 ± 0.0208 | 0.8168 ± 0.0302 | 0.8444 ± 0.0216 |

ROC-AUC is macro one-versus-rest for the multiclass tasks and positive-class ROC-AUC for PneumoniaMNIST. These results describe the tested image benchmarks and do not imply universal superiority, statistically established benefit from geometric weighting, patient-independent validation or clinical deployment readiness.

Authoritative experimental evidence:

- `outputs/Phase12/full_9d9b663678c5/Full_Evaluation_Review.zip`
- `outputs/Phase13/final_9d9b663678c5/Final_Biomedical_Review.zip` (`test_aggregates.csv`, `test_runs.csv`, `summary.json` and the statistical reports)

The reported experimental results are distinct from release packaging and access verification.

### Publication checklist

The following release-specific items must be confirmed before representing v1.0.0 as a fully published reproducibility package:

- Confirm the repository tag `v1.0.0` and actual publication date.
- Complete `environment.json`, including any recoverable original environment metadata, and confirm dependency versions that were not recorded.
- Finalize the repository and archive integrity manifests and verify the original locked artifacts.
- Verify the deposited code, checkpoints, predictions, data derivatives and figure-generation materials against the approved inventory.
- Insert the version-specific biomedical Zenodo DOI into repository documentation and citation metadata.
- Confirm the final software creator list and the rights and public accessibility of all released artifacts.

## Versioning policy

Future releases should distinguish code changes, methodological changes, newly generated results, corrections to existing records and documentation-only changes. Any modification that changes the frozen numerical implementation, dataset membership, checkpoint selection or evaluation outcomes must be documented with its own provenance. Original published artifacts and their identifiers must remain traceable.

## References

- Biomedical repository: <https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning>
- Official MedMNIST+ v3.0 dataset record: <https://doi.org/10.5281/zenodo.10519652>
- MedMNIST benchmark publication: <https://doi.org/10.1038/s41597-022-01721-8>
- Creative Commons Attribution 4.0 International: <https://creativecommons.org/licenses/by/4.0/>
