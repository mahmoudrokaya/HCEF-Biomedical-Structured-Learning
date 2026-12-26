# Biomedical data directory — HCE-F v1.0.0

This directory supports the independent biomedical classification experiments reported in **HCEF-Biomedical-Structured-Learning**. It contains data provenance, executable acquisition and integrity checks, and verified reference metadata. It does not redistribute the original medical images or make new patient-level validation claims.

See the repository's [DATA_AVAILABILITY.md](../DATA_AVAILABILITY.md) and [REPRODUCIBILITY.md](../REPRODUCIBILITY.md) for the complete scientific and archival procedures.

## 1. Contents

```text
data/
├── README.md
├── dataset_inventory.json
├── DATASET_MANIFEST.sha256
├── class_distributions.csv
├── training_normalization_reference.json
├── prepare_datasets.py
├── PACKAGE.sha256
├── pathmnist/
│   └── README.md
├── organamnist/
│   └── README.md
└── pneumoniamnist/
    └── README.md
```

| File | Purpose |
| --- | --- |
| `dataset_inventory.json` | Machine-readable version, DOI, archive URLs, original and corrected counts, checksums, normalization, audit scope and original paths |
| `DATASET_MANIFEST.sha256` | Expected SHA-256 of the three external official NPZ archives; paths relative to repository root |
| `class_distributions.csv` | Byte-identical reference copy of the archived Phase 09B class-count table (official and exact-deduplicated protocols) |
| `training_normalization_reference.json` | Byte-identical reference copy of original full-precision training normalization |
| `prepare_datasets.py` | Standard-library Python 3.10+ utility: verify, download or copy exact archives; optionally verify corrected records |
| `PACKAGE.sha256` | Checksums of the documentation, code and metadata contained in this data package, excluding itself; paths relative to repository root |
| Dataset READMEs | Specific download links, checksums, dimensions, corrected splits, source attribution and expected local paths |

The expected original images and per-image corrected manifests are **not** included in this documentation package. They remain separate research artifacts.

## 2. Source and experimental membership

All three datasets use the official **MedMNIST+ v3.0, 64 × 64** archives. The official version is available through [Zenodo DOI 10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652). The datasets are modeled independently.

| Dataset | Channels | Classes | Original images | Corrected train | Corrected validation | Corrected test | Corrected total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [PathMNIST](pathmnist/README.md) | 3 | 9 | 107,180 | 89,996 | 10,004 | 7,180 | 107,180 |
| [OrganAMNIST](organamnist/README.md) | 1 | 11 | 58,830 | 34,561 | 6,491 | 17,778 | 58,830 |
| [PneumoniaMNIST](pneumoniamnist/README.md) | 1 | 2 | 5,856 | 4,682 | 524 | 621 | 5,827 |
| **Total** | — | — | **171,866** | **129,239** | **17,019** | **25,579** | **171,837** |

The Phase 09B exact-image remediation excluded 29 PneumoniaMNIST records (26 training, three test). No exclusion was necessary for PathMNIST or OrganAMNIST. The near-duplicate screen considered 8,672 candidate pairs; no near-duplicate exclusion was made under the recorded review procedure. The original downloaded NPZ files were not rewritten.

These numbers count images, not unique patients, slides, scans or encounters. This limited image-level screen does not establish absence of all near duplicates or patient-level independence.

## 3. Prepare the original archives

Place this entire `data/` directory in the repository root. All commands below are run **from the repository root** (not from inside `data/`).

### Option A — Reuse your original files

If the original experiments are already available on a local workstation, verify and copy their unchanged source archives. For the original research workstation, the documented directory is:

```powershell
python data/prepare_datasets.py --copy-from "D:\48\481\New Papers\HCEF\Final_Paper\Biomedical\Experiments"
```

This expects the original files beneath the old experiment root's `data/` folder and copies only the three exact verified archives. The original files are not modified.

### Option B — Download from the official MedMNIST+ record

```bash
python data/prepare_datasets.py --download
```

| Dataset | Direct link | Destination |
| --- | --- | --- |
| PathMNIST | [pathmnist_64.npz](https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1) | `data/pathmnist/pathmnist_64.npz` |
| OrganAMNIST | [organamnist_64.npz](https://zenodo.org/records/10519652/files/organamnist_64.npz?download=1) | `data/organamnist/organamnist_64.npz` |
| PneumoniaMNIST | [pneumoniamnist_64.npz](https://zenodo.org/records/10519652/files/pneumoniamnist_64.npz?download=1) | `data/pneumoniamnist/pneumoniamnist_64.npz` |

The downloader uses the Python standard library, validates both MD5 and SHA-256, and installs only checksum-matching archives. Existing correctly hashed files are skipped; existing mismatched files are rejected instead of overwritten. Failed downloads are removed from the temporary location. Run one acquisition process at a time in the same repository.

Manual browser download to the paths above is also supported. Never replace the required 64 × 64 archives with resized images, another resolution or a re-exported NPZ.

### Option C — Verify existing files without downloading

```bash
python data/prepare_datasets.py
```

For a single dataset:

```bash
python data/prepare_datasets.py --dataset pneumoniamnist
```

This default action is read-only. It checks the reference files and exact original data archive digests. It does not by itself verify per-image corrected membership or train a model.

For users of Git Bash or Linux, an independent raw archive check is:

```bash
sha256sum -c data/DATASET_MANIFEST.sha256
```

The expected official filenames and original byte-level checksums are also in each dataset README.

## 4. Restore the original corrected experiment records

The original study uses a separate retained-image manifest for each dataset. These authoritative per-image records must be restored from the corresponding original experiment evidence or the approved biomedical Zenodo deposit, once published, under:

```text
outputs/Phase09B/20261217T012006_336726Z/
├── 03_class_distributions.csv
├── 05_readiness.csv
├── 06_training_normalization.json
├── pathmnist_corrected_manifest.csv
├── organamnist_corrected_manifest.csv
└── pneumoniamnist_corrected_manifest.csv
```

The full Phase 09B evidence also includes the original candidate, exclusion, review-queue and summary files documented in the root data availability statement. This package does not recreate or substitute for them.

After restoration:

```bash
python data/prepare_datasets.py --check-manifests
```

The additional check verifies original Phase 09B file hashes, corrected manifest membership counts, index and label ranges, uniqueness of image hashes, and the recorded readiness conditions for the requested dataset(s). It does not rescore candidate pairs, compare source-image pixels or establish patient disjointness.

The original full-precision training normalization and class-count data are included here as **byte-identical reference copies** for convenient inspection. Their SHA-256 values are recorded in the inventory. The actual Phase 12–13 code still requires the original paths under `outputs/Phase09B/`. Do not replace the per-image manifests with these summary tables, or recompute normalization on validation and test data.

## 5. Package integrity and GitHub policy

Verify the package itself independently of the external archives:

```bash
sha256sum -c data/PACKAGE.sha256
```

This checksum file covers only the files distributed in this data documentation package. It does not include itself or the external NPZ archives. The root repository's final `MANIFEST.sha256` is a separate release inventory and must be regenerated after all approved materials are assembled.

The root `.gitignore` intentionally excludes raw medical data and large binary arrays while leaving this documentation, helper code and lightweight metadata trackable. Preserve the original data on the research workstation and obtain it from the official source as necessary.

## 6. Attribution and limitations

- Dataset collection: Yang et al. (2024), [MedMNIST+ v3.0, Zenodo](https://doi.org/10.5281/zenodo.10519652).
- Benchmark publication: Yang et al. (2023), [MedMNIST v2, Scientific Data 10, 41](https://doi.org/10.1038/s41597-022-01721-8).
- Official project: <https://medmnist.com/>.
- The selected MedMNIST+ subsets are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Cite the dataset collection and the original source publications listed in each dataset README.
- HCE-F's own license applies to eligible project materials; third-party data and their upstream rights are not transferred to the project.

The experiments are independent image-level benchmarks. The package does not create new clinical data, establish a clinical deployment claim, or provide evidence of patient-level external validation. See the root license and data availability statement for complete attribution and restrictions.
