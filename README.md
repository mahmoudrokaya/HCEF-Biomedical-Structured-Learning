# OrganAMNIST — HCE-F biomedical data

## Dataset and source

- **Modality:** Grayscale axial computed tomography (CT)
- **Task:** Eleven anatomical organ classes
- **Image dimensions:** 64 × 64; 1 channel(s)
- **Source:** LiTS CT volumes and organ-localization annotations
- **Distribution:** [MedMNIST+ v3.0](https://doi.org/10.5281/zenodo.10519652)
- **Selected MedMNIST+ subset license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Download [organamnist_64.npz](https://zenodo.org/records/10519652/files/organamnist_64.npz?download=1) from the official record and retain it at `data/organamnist/organamnist_64.npz`. Alternatively, copy the already verified archive from your original experiment directory using `data/prepare_datasets.py --copy-from`.

The raw images are not stored in this GitHub directory. Do not resize, recompress, rename, re-split or edit the original archive.

## Data integrity

| Check | Expected value |
| --- | --- |
| MD5 (source record) | `2dcccc29b88e6da5a01161ef20cda288` |
| SHA-256 (locked HCE-F archive) | `7c39150fd57085477a9f0b7f1dcec76eae366f578f4e600653ddc15d46aab6e0` |

From the repository root, run:

```bash
python data/prepare_datasets.py --dataset organamnist
```

The archive includes `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images` and `test_labels`. Original class indices are preserved.

## Official and corrected partitions

| Split | Official images | Retained images | Exact exclusions |
| --- | ---: | ---: | ---: |
| Training | 34,561 | 34,561 | 0 |
| Validation | 6,491 | 6,491 | 0 |
| Test | 17,778 | 17,778 | 0 |
| **Total** | 58,830 | 58,830 | 0 |

The verified Phase 09B procedure screened 1,997 near-duplicate candidates, with 1,997 candidate pairs remaining after exact-image removal. No additional near-duplicate exclusion was made under the recorded review protocol. These are image-level counts and do not establish patient-level independence.

The authoritative retained membership is:

- `outputs/Phase09B/20261217T012006_336726Z/organamnist_corrected_manifest.csv`
- SHA-256: `65b509aeec5db4342d094d88b8bd6b50397f3c592c78e889802478dbdc1af884`

Restore the exact original manifest from the approved evidence package. Do not regenerate random partitions. The class-level counts in [class_distributions.csv](../class_distributions.csv) reproduce the original Phase 09B count record; they do not substitute for the per-image membership CSV.

## Training-only normalization

The original 8-bit image values are divided by 255, then normalized channel-wise using the full-precision constants calculated on the corrected training subset.

- Mean: `[0.4680533839927762]`
- Standard deviation: `[0.285758272314989]`
- Training image count: 34,561

The byte-identical [training_normalization_reference.json](../training_normalization_reference.json) is provided for inspection. The original training code loads the authoritative `outputs/Phase09B/20261217T012006_336726Z/06_training_normalization.json` file. Use the original file at that path during locked replay.

## Attribution

- [MedMNIST benchmark article](https://doi.org/10.1038/s41597-022-01721-8)
- [MedMNIST+ v3.0 source data release](https://doi.org/10.5281/zenodo.10519652)
- Original source publication or dataset: <https://doi.org/10.1016/j.media.2022.102680>
- Original source publication or dataset: <https://doi.org/10.1109/TMI.2019.2894854>

See the [main data README](../README.md) and [project data availability statement](../../DATA_AVAILABILITY.md) for acquisition, licensing and limitations.
