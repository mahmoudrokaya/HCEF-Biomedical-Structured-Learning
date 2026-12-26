# PneumoniaMNIST — HCE-F biomedical data

## Dataset and source

- **Modality:** Grayscale pediatric chest radiography
- **Task:** Normal versus pneumonia
- **Image dimensions:** 64 × 64; 1 channel(s)
- **Source:** Pediatric chest radiograph collection described by Kermany et al.
- **Distribution:** [MedMNIST+ v3.0](https://doi.org/10.5281/zenodo.10519652)
- **Selected MedMNIST+ subset license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Download [pneumoniamnist_64.npz](https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1) from the official record and retain it at `data/pneumoniamnist/pneumoniamnist_64.npz`. Alternatively, copy the already verified archive from your original experiment directory using `data/prepare_datasets.py --copy-from`.

The raw images are not stored in this GitHub directory. Do not resize, recompress, rename, re-split or edit the original archive.

## Data integrity

| Check | Expected value |
| --- | --- |
| MD5 (source record) | `8f4eceb4ccffa70c672198ea285246c6` |
| SHA-256 (locked HCE-F archive) | `97c5a52c65a74f6c5b77a3d8b3bb8aba58276d5a1aaa3b0340d079e54f8e9756` |

From the repository root, run:

```bash
python data/prepare_datasets.py --dataset pneumoniamnist
```

The archive includes `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images` and `test_labels`. Original class indices are preserved.

## Official and corrected partitions

| Split | Official images | Retained images | Exact exclusions |
| --- | ---: | ---: | ---: |
| Training | 4,708 | 4,682 | 26 |
| Validation | 524 | 524 | 0 |
| Test | 624 | 621 | 3 |
| **Total** | 5,856 | 5,827 | 29 |

The verified Phase 09B procedure screened 6,667 near-duplicate candidates, with 6,563 candidate pairs remaining after exact-image removal. No additional near-duplicate exclusion was made under the recorded review protocol. These are image-level counts and do not establish patient-level independence.

The authoritative retained membership is:

- `outputs/Phase09B/20261217T012006_336726Z/pneumoniamnist_corrected_manifest.csv`
- SHA-256: `2db93b663a6e0cdf35f77971f645779dd71290e03bf866e94c78933902abe21d`

Restore the exact original manifest from the approved evidence package. Do not regenerate random partitions. The class-level counts in [class_distributions.csv](../class_distributions.csv) reproduce the original Phase 09B count record; they do not substitute for the per-image membership CSV.

## Training-only normalization

The original 8-bit image values are divided by 255, then normalized channel-wise using the full-precision constants calculated on the corrected training subset.

- Mean: `[0.5716129472224534]`
- Standard deviation: `[0.17406662026514436]`
- Training image count: 4,682

The byte-identical [training_normalization_reference.json](../training_normalization_reference.json) is provided for inspection. The original training code loads the authoritative `outputs/Phase09B/20261217T012006_336726Z/06_training_normalization.json` file. Use the original file at that path during locked replay.

## Attribution

- [MedMNIST benchmark article](https://doi.org/10.1038/s41597-022-01721-8)
- [MedMNIST+ v3.0 source data release](https://doi.org/10.5281/zenodo.10519652)
- Original source publication or dataset: <https://doi.org/10.1016/j.cell.2018.02.010>

See the [main data README](../README.md) and [project data availability statement](../../DATA_AVAILABILITY.md) for acquisition, licensing and limitations.
