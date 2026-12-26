# PathMNIST — HCE-F biomedical data

## Dataset and source

- **Modality:** RGB colorectal histopathology
- **Task:** Nine tissue categories
- **Image dimensions:** 64 × 64; 3 channel(s)
- **Source:** NCT-CRC-HE-100K and associated validation cohort
- **Distribution:** [MedMNIST+ v3.0](https://doi.org/10.5281/zenodo.10519652)
- **Selected MedMNIST+ subset license:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Download [pathmnist_64.npz](https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1) from the official record and retain it at `data/pathmnist/pathmnist_64.npz`. Alternatively, copy the already verified archive from your original experiment directory using `data/prepare_datasets.py --copy-from`.

The raw images are not stored in this GitHub directory. Do not resize, recompress, rename, re-split or edit the original archive.

## Data integrity

| Check | Expected value |
| --- | --- |
| MD5 (source record) | `55aa9c1e0525abe5a6b9d8343a507616` |
| SHA-256 (locked HCE-F archive) | `1e7fc200dd5aac79f39f0da26178be801ffac8e6d59c8533e51acebae953745a` |

From the repository root, run:

```bash
python data/prepare_datasets.py --dataset pathmnist
```

The archive includes `train_images`, `train_labels`, `val_images`, `val_labels`, `test_images` and `test_labels`. Original class indices are preserved.

## Official and corrected partitions

| Split | Official images | Retained images | Exact exclusions |
| --- | ---: | ---: | ---: |
| Training | 89,996 | 89,996 | 0 |
| Validation | 10,004 | 10,004 | 0 |
| Test | 7,180 | 7,180 | 0 |
| **Total** | 107,180 | 107,180 | 0 |

The verified Phase 09B procedure screened 8 near-duplicate candidates, with 8 candidate pairs remaining after exact-image removal. No additional near-duplicate exclusion was made under the recorded review protocol. These are image-level counts and do not establish patient-level independence.

The authoritative retained membership is:

- `outputs/Phase09B/20261217T012006_336726Z/pathmnist_corrected_manifest.csv`
- SHA-256: `da50cdbc633c3c4c2c7cea5c93cfc985884df9f7c7f19b984b21ebe5fc00b0f2`

Restore the exact original manifest from the approved evidence package. Do not regenerate random partitions. The class-level counts in [class_distributions.csv](../class_distributions.csv) reproduce the original Phase 09B count record; they do not substitute for the per-image membership CSV.

## Training-only normalization

The original 8-bit image values are divided by 255, then normalized channel-wise using the full-precision constants calculated on the corrected training subset.

- Mean: `[0.7405170996854137, 0.5329512983054051, 0.7057961740024428]`
- Standard deviation: `[0.14041489323219183, 0.19524476629074058, 0.13876110300491504]`
- Training image count: 89,996

The byte-identical [training_normalization_reference.json](../training_normalization_reference.json) is provided for inspection. The original training code loads the authoritative `outputs/Phase09B/20261217T012006_336726Z/06_training_normalization.json` file. Use the original file at that path during locked replay.

## Attribution

- [MedMNIST benchmark article](https://doi.org/10.1038/s41597-022-01721-8)
- [MedMNIST+ v3.0 source data release](https://doi.org/10.5281/zenodo.10519652)
- Original source publication or dataset: <https://doi.org/10.5281/zenodo.1214456>
- Original source publication or dataset: <https://doi.org/10.1371/journal.pmed.1002730>

See the [main data README](../README.md) and [project data availability statement](../../DATA_AVAILABILITY.md) for acquisition, licensing and limitations.
