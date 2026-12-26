# HCE-F Biomedical: Supplementary Materials

**Repository:** [HCEF-Biomedical-Structured-Learning](https://github.com/mahmoudrokaya/HCEF-Biomedical-Structured-Learning)  
**Release scope:** Biomedical image classification (initial biomedical release, v1.0.0)  
**Prepared:** 26 December 2026

This directory consolidates the supporting evidence for the Hybrid Contrastive–Ensemble Framework (HCE-F) evaluated on the native 64 × 64 PathMNIST, OrganAMNIST and PneumoniaMNIST benchmark images. It is separate from earlier tabular and forecasting studies. The intended repository location is `Supplementary/`, alongside `Code/`, `data/` and `outputs/`.

## Contents and manuscript mapping

| Directory | Main evidence | Manuscript use |
|---|---|---|
| [Mathematical_Validation](Mathematical_Validation/README.md) | Synthetic mathematical checks, biomedical smoke validation, contribution refinement | Sections 3.1, 3.3–3.6; mathematical and implementation consistency |
| [Leakage_Audit](Leakage_Audit/README.md) | Original archive verification, exact/near-duplicate screening, corrected counts, training-only normalization | Sections 3.2, 4.1, 5; scope of independence |
| [Experimental_Protocols](Experimental_Protocols/README.md) | Dataset selection, architecture/protocol draft, pilot, diagnostic training | Sections 3.6 and 4.1–4.4; experiment lineage |
| [Statistical_Analysis](Statistical_Analysis/README.md) | Mechanism analysis, locked validation, final test tables, original plots, independent table reconciliation | Sections 4 and 5; quantitative evidence |
| [Artifact_Inventory](Artifact_Inventory/README.md) | Source/member digests, required original artifact hashes, audit evidence and package checksum manifest | All sections; traceability and release verification |

## Which results are authoritative?

Phase 07B is synthetic mathematics validation, not a clinical study. Phases 08–11 are preparation, functional checks and exploratory development; earlier protocol drafts and pilot results are retained for transparency, not reported as final test performance. The contribution refinement precedes the final Phase 12 design. Phase 12 provides 180 completed training runs and validation-selected checkpoints; its review archive was frozen before the test evaluation. Phase 13 is the final locked test evaluation; no additional training, model selection, calibration fitting or hyperparameter tuning on test images was performed.

Use `Statistical_Analysis/Phase13/test_runs.csv` and `test_aggregates.csv` for final per-seed and aggregate test metrics, `paired_signflip.csv` for the preidentified primary and exploratory comparison families, and the corresponding Phase 12 records for validation and learning curves. The original figures are included as analysis evidence, not automatically the manuscript's final renumbered or redesigned figures.

## Verification

From the repository root, on systems with GNU coreutils:

```sh
sha256sum -c Supplementary/Artifact_Inventory/PACKAGE.sha256
python Supplementary/Statistical_Analysis/verify_final_statistics.py
```

The statistics script uses only the Python standard library and runs without GPU, images, or trained models. It verifies the archived numbers and selected-run consistency, not original checkpoint bytes or individual-prediction metrics.

The source file inventory identifies byte-identical copies and seven descriptive files whose workstation-specific experiment root was replaced by `<EXPERIMENT_ROOT>`. Original hashes are recorded for both provenance and release verification. Neither the transformed files nor any reconstructed ZIP should substitute for byte-pinned original artifacts in the execution workflow.

## Reproducibility and limitations

This compact evidence package is not a full raw-artifact deposit. Restore the original dataset archives, corrected per-image manifests, original review ZIPs, selected checkpoints, histories and validation/test prediction arrays separately from the approved sources or the author's versioned archive. Refer to the repository root `REPRODUCIBILITY.md`, `DATA_AVAILABILITY.md`, and the missing-artifact inventory. Do not claim that such files have been uploaded to Zenodo until the actual deposit has been verified.

Exact-image remediation does not certify the absence of all near duplicates or patient-level independence. Test findings are benchmark image-level results. The five-seed SD is not a patient-level confidence interval. The primary comparisons are exploratory conditional on the fixed split. Qualitative occlusion does not validate lesion localization; synthetic noise/contrast sensitivity does not establish clinical generalization.

## Data sources and attribution

- [MedMNIST official project](https://medmnist.com/)
- [MedMNIST+ native image archives, Zenodo](https://doi.org/10.5281/zenodo.10519652)
- [MedMNIST v2, Scientific Data](https://doi.org/10.1038/s41597-022-01721-8)
- [Original PathMNIST source collection](https://doi.org/10.5281/zenodo.1214456)
- [Original pediatric chest radiograph study](https://doi.org/10.1016/j.cell.2018.02.010)

The repository's CC BY 4.0 license applies to author-created materials to the extent the authors own the relevant rights; cite the relevant original data sources and respect their separate terms. Original plots containing sample benchmark images must retain source attribution. The supplementary files do not establish publication or licensing of third-party raw datasets on the new repository.
