"""
Phase 11B: Phase11A Results Collection
Biomedical Training Engine and Computational Pilot Assessment

Requirements:
    Python 3.9+
    NumPy

Existing experimental files are read-only.
No model training or test-set scoring is performed.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import zipfile

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(
    r"D:\48\481\New Papers\HCEF\Final_Paper"
    r"\Biomedical\Experiments"
)

P09 = "20261217T012006_336726Z"
P10 = "20261217T060729_157026Z"

# Dataset:
# corrected training count,
# corrected validation count,
# training batches per epoch

DATA = {
    "pathmnist": (89996, 10004, 1407),
    "organamnist": (34561, 6491, 541),
    "pneumoniamnist": (4682, 524, 74),
}

MODELS = ("A6", "B1", "B2", "B3", "B4")

EXPECTED = {
    (dataset, model)
    for dataset in DATA
    for model in MODELS
}

# Maximum size of each metadata file included in the archive.
LIMIT = 20 * 1024**2

# Phase09B corrected manifest reference hashes.

PIN = {
    "pathmnist":
        "da50cdbc633c3c4c2c7cea5c93cfc985884df9f7c7f19b984b21ebe5fc00b0f2",

    "organamnist":
        "65b509aeec5db4342d094d88b8bd6b50397f3c592c78e889802478dbdc1af884",

    "pneumoniamnist":
        "2db93b663a6e0cdf35f77971f645779dd71290e03bf866e94c78933902abe21d",
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def sha(path):
    """Calculate SHA256 without loading the complete file."""

    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024**2), b""
        ):
            h.update(block)

    return h.hexdigest()


def readj(path):
    """Read a small JSON report."""

    if path.stat().st_size > LIMIT:
        raise ValueError(
            f"JSON exceeds size limit: {path}"
        )

    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )


def readc(path):
    """Read CSV metadata."""

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def writec(path, rows):
    """Write a CSV report with automatically detected columns."""

    fields = sorted({
        key
        for row in rows
        for key in row
    }) or ["empty"]

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()

        for row in rows:

            writer.writerow({
                key: (
                    json.dumps(value)
                    if isinstance(value, (dict, list))
                    else value
                )
                for key, value in row.items()
            })


def writej(path, obj):
    """Write a formatted JSON report."""

    path.write_text(
        json.dumps(
            obj,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )


def finite(value):
    """Check whether a numerical result is finite."""

    try:
        return math.isfinite(float(value))

    except (TypeError, ValueError):
        return False


def false_value(value):
    """Recognize an explicitly false audit flag."""

    return str(value).strip().lower() == "false"


# ============================================================
# 3. MAIN INVESTIGATION
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT
    )

    args = parser.parse_args()

    outputs = args.root / "Outputs"

    if not outputs.exists():
        outputs = args.root / "outputs"

    source = outputs / "Phase11A"

    if not source.is_dir():
        raise SystemExit(
            f"Missing Phase11A folder: {source}"
        )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    destination = (
        outputs
        / "Phase11A_Collection"
        / timestamp
    )

    destination.mkdir(parents=True)

    errors = []
    inventory = []
    catalog = []
    manifests = []
    samples = []
    candidates = []
    epochs = []
    estimates = []
    groups_report = []

    verified = {}
    groups = defaultdict(dict)

    print("=" * 65)
    print("PHASE 11B: PHASE11A RESULTS COLLECTION")
    print("=" * 65)
    print("Source:", source)
    print("Destination:", destination)
    print()

    def error(where, exc):

        errors.append({
            "location": str(where),
            "error": str(exc)
        })

    def copy_small(path, relative):

        try:

            if (
                path.is_file()
                and path.stat().st_size <= LIMIT
            ):

                target = (
                    destination
                    / "evidence"
                    / relative
                )

                target.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                shutil.copy2(path, target)

            elif path.exists():

                error(
                    path,
                    "Excluded: exceeds metadata size limit"
                )

        except Exception as exc:
            error(path, exc)

    # ========================================================
    # 4. VERIFY PHASE09B CORRECTED MANIFESTS
    # ========================================================

    print("Verifying Phase09B manifests...")

    for dataset, (nt, nv, _) in DATA.items():

        try:

            matches = list(
                (
                    outputs
                    / "Phase09B"
                    / P09
                ).rglob(
                    f"{dataset}_corrected_manifest.csv"
                )
            )

            if len(matches) != 1:

                raise ValueError(
                    "Expected one corrected manifest; "
                    f"found {len(matches)}"
                )

            path = matches[0]

            digest = sha(path)
            rows = readc(path)

            train = [
                row
                for row in rows
                if row["split"].lower() == "train"
            ]

            val = [
                row
                for row in rows
                if row["split"].lower()
                in ("val", "validation")
            ]

            ids = np.array(
                [int(row["index"]) for row in train],
                dtype=np.int64
            )

            labels = np.array(
                [int(row["label"]) for row in train],
                dtype=np.int64
            )

            if (
                digest != PIN[dataset]
                or len(ids) != nt
                or len(val) != nv
                or len(np.unique(ids)) != nt
                or ids.min() < 0
                or labels.min() < 0
            ):

                raise ValueError(
                    "Manifest identity/count/index check failed"
                )

            lookup = np.full(
                int(ids.max()) + 1,
                -1,
                dtype=np.int64
            )

            lookup[ids] = labels

            verified[dataset] = lookup

            manifests.append({
                "dataset": dataset,
                "sha256": digest,
                "train": nt,
                "val": nv,
                "status": "PASS",
                "path": str(path)
            })

            print(
                f"  {dataset}: PASS "
                f"({nt:,} train, {nv:,} validation)"
            )

        except Exception as exc:

            error(dataset, exc)

            manifests.append({
                "dataset": dataset,
                "status": "FAIL",
                "error": str(exc)
            })

            print(f"  {dataset}: FAIL - {exc}")

    # ========================================================
    # 5. VERIFY PHASE10B PROTOCOL
    # ========================================================

    phase10b = outputs / "Phase10B" / P10

    summaries = list(
        phase10b.glob("*summary.json")
    )

    phase10b_hashes = set()

    for path in summaries:

        try:

            report = readj(path)

            if (
                report.get("status")
                == "PROTOCOL_DRAFT_READY"

                and report.get("checks_passed")
                == report.get("checks_total")
                == 43
            ):

                phase10b_hashes.add(sha(path))

            copy_small(
                path,
                Path("Phase10B") / path.name
            )

        except Exception as exc:

            error(path, exc)

    # ========================================================
    # 6. EXPLORE ALL PHASE11A EXECUTIONS
    # ========================================================

    run_folders = sorted(
        path
        for path in source.iterdir()
        if path.is_dir()
    )

    for run in run_folders:

        print()
        print(
            "Inspecting:",
            run.name,
            flush=True
        )

        counts = Counter()
        sizes = Counter()

        # File inventory uses filesystem metadata only.
        # Model checkpoints are never deserialized.

        for folder, _, files in os.walk(
            run,
            onerror=lambda exc: error(run, exc)
        ):

            for name in files:

                path = Path(folder) / name

                try:

                    extension = (
                        path.suffix.lower()
                        or "(none)"
                    )

                    counts[extension] += 1

                    sizes[extension] += (
                        path.stat().st_size
                    )

                except OSError as exc:

                    error(path, exc)

        inventory.extend({
            "run": run.name,
            "extension": extension,
            "files": number,
            "bytes": sizes[extension]
        }
            for extension, number in counts.items()
        )

        # Preserve original small execution reports.

        for path in run.iterdir():

            if (
                path.is_file()
                and path.suffix.lower()
                in (".csv", ".json", ".txt", ".log")
            ):

                copy_small(
                    path,
                    Path(run.name) / path.name
                )

        # Read execution metadata.

        try:

            cfg = readj(
                run / "01_run_config.json"
            )

            env = readj(
                run / "02_environment.json"
            )

        except Exception as exc:

            error(run, exc)

            cfg = {}
            env = {}

        try:

            audit = readc(
                run / "03_dataset_audit.csv"
            )

        except Exception as exc:

            error(run, exc)
            audit = []

        try:

            summary = readj(
                run / "09_summary.json"
            )

        except Exception:

            summary = {}

        mode = cfg.get(
            "mode",
            "UNKNOWN"
        )

        # Separate executions with different provenance.

        key_fields = (
            "source_sha256",
            "phase10b_summary_sha256",
            "normalization_sha256",
            "seed",
            "epochs",
            "warmup",
            "device",
            "threads",
            "torch",
            "torchvision",
        )

        provenance = {
            key: cfg.get(key)
            for key in key_fields
        }

        provenance["gpu"] = {
            key: value
            for key, value in env.items()
            if any(
                text in key.lower()
                for text in (
                    "gpu_name",
                    "cuda_version",
                    "cudnn_version",
                    "device_name",
                    "torch_version",
                    "gpu_total_memory"
                )
            )
        }

        group = hashlib.sha256(
            json.dumps(
                provenance,
                sort_keys=True,
                default=str
            ).encode()
        ).hexdigest()[:16]

        catalog.append({
            "run": run.name,
            "mode": mode,
            "group": group,
            "bytes": sum(sizes.values()),
            "summary_status": summary.get("status"),
            **provenance
        })

        # ====================================================
        # 7. DISCOVER INDIVIDUAL MODEL HISTORIES
        # ====================================================

        histories = sorted(
            run.rglob("history.json")
        )

        for history_path in histories:

            copy_small(
                history_path,
                history_path.relative_to(source)
            )

            row = {
                "run": run.name,
                "path": str(
                    history_path.relative_to(source)
                ),
                "group": group
            }

            reasons = []
            logs = {}

            try:

                history = readj(history_path)

                if isinstance(history, dict):

                    history = history.get(
                        "history",
                        history.get(
                            "epochs",
                            history.get("records")
                        )
                    )

                if (
                    not isinstance(history, list)
                    or not history
                ):

                    raise ValueError(
                        "Empty or unrecognized history"
                    )

                dataset = str(
                    history[0]["dataset"]
                ).lower()

                model = str(
                    history[0]["variant"]
                ).upper()

                row.update({
                    "dataset": dataset,
                    "variant": model,
                    "epochs": len(history)
                })

                print(
                    f"  {dataset:18s} "
                    f"{model:4s} "
                    f"epochs={len(history)}"
                )

                if mode != "BIOMEDICAL_PILOT":

                    raise ValueError(
                        "Not a biomedical pilot"
                    )

                if (dataset, model) not in EXPECTED:

                    raise ValueError(
                        "Outside the approved pilot matrix"
                    )

                nt, nv, steps = DATA[dataset]

                if dataset not in verified:

                    reasons.append(
                        "Unverified manifest"
                    )

                if (
                    not false_value(
                        cfg.get("test_scoring_performed")
                    )
                    or str(
                        summary.get(
                            "test_scoring_performed",
                            False
                        )
                    ).lower() == "true"
                ):

                    reasons.append(
                        "No explicit test protection flag "
                        "or conflicting test-scoring status"
                    )

                if (
                    cfg.get("phase10b_summary_sha256")
                    not in phase10b_hashes
                ):

                    reasons.append(
                        "Phase10B summary hash not verified"
                    )

                if not all(
                    cfg.get(key)
                    for key in (
                        "source_sha256",
                        "normalization_sha256"
                    )
                ):

                    reasons.append(
                        "Incomplete provenance"
                    )

                if (
                    int(cfg.get("seed", -1)) != 481

                    or int(cfg.get("epochs", -1)) != 7

                    or int(
                        cfg.get(
                            "warmup",
                            cfg.get("warmup_epochs", -1)
                        )
                    ) != 5
                ):

                    reasons.append(
                        "Unexpected pilot schedule"
                    )

                dataset_audit = [
                    record
                    for record in audit
                    if record.get(
                        "dataset", ""
                    ).lower() == dataset
                ]

                if not any(

                    record.get(
                        "status", ""
                    ).upper() == "PASS"

                    and false_value(
                        record.get("test_arrays_loaded")
                    )

                    and record.get(
                        "manifest_sha256"
                    ) == PIN[dataset]

                    for record in dataset_audit
                ):

                    reasons.append(
                        "Dataset audit unavailable or failed"
                    )

                if [
                    int(record["epoch"])
                    for record in history
                ] != list(range(1, 8)):

                    reasons.append(
                        "Incomplete epoch history"
                    )

                # ============================================
                # 8. VERIFY INDIVIDUAL EPOCHS
                # ============================================

                for record in history:

                    epoch = int(record["epoch"])

                    if (
                        str(
                            record.get("dataset")
                        ).lower() != dataset

                        or str(
                            record.get("variant")
                        ).upper() != model

                        or int(
                            record.get("seed", -1)
                        ) != 481

                        or int(
                            record.get("steps", -1)
                        ) != steps

                        or int(
                            record.get("batch", -1)
                        ) != 64
                    ):

                        reasons.append(
                            f"Epoch {epoch}: "
                            "identity/steps/batch mismatch"
                        )

                    # Verify prototype refresh policy.

                    bank = model in ("A6", "B4")

                    expected_beta = int(
                        bank and epoch >= 6
                    )

                    expected_prototype_images = (
                        nt
                        if bank and epoch >= 5
                        else 0
                    )

                    if (
                        float(
                            record.get("beta", -1)
                        ) != expected_beta

                        or int(
                            record.get(
                                "prototype_images",
                                -1
                            )
                        ) != expected_prototype_images
                    ):

                        reasons.append(
                            f"Epoch {epoch}: "
                            "prototype/beta mismatch"
                        )

                    # Verify the main numerical metrics.

                    required_metrics = (
                        "loss",
                        "auc",
                        "accuracy",
                        "balanced_accuracy",
                        "macro_f1",
                        "macro_ap",
                        "nll",
                        "brier",
                        "ece",
                        "train_seconds",
                        "val_seconds",
                        "prototype_seconds"
                    )

                    for metric in required_metrics:

                        if not finite(
                            record.get(metric)
                        ):

                            reasons.append(
                                f"Epoch {epoch}: "
                                f"missing/nonfinite {metric}"
                            )

                    # ========================================
                    # 9. SAMPLE-LEVEL LEAKAGE AUDIT
                    # ========================================

                    sample_path = (
                        history_path.parent
                        / f"epoch_{epoch:03d}_train_ids.npy"
                    )

                    sample_report = {
                        "run": run.name,
                        "dataset": dataset,
                        "variant": model,
                        "epoch": epoch
                    }

                    try:

                        # Memory-map only the sample IDs.

                        sampled = np.load(
                            sample_path,
                            mmap_mode="r",
                            allow_pickle=False
                        )

                        if (
                            sampled.dtype.kind not in "iu"

                            or sampled.size != steps * 64
                        ):

                            raise ValueError(
                                "Unexpected sampler log "
                                "dtype/count"
                            )

                        sampled = sampled.reshape(
                            steps,
                            64
                        )

                        lookup = verified[dataset]

                        if (
                            int(sampled.min()) < 0

                            or int(sampled.max())
                            >= len(lookup)
                        ):

                            raise ValueError(
                                "Index outside corrected "
                                "train manifest"
                            )

                        sampled_labels = lookup[sampled]

                        if np.any(sampled_labels < 0):

                            raise ValueError(
                                "Nontraining index detected"
                            )

                        if np.any(

                            np.diff(
                                np.sort(
                                    sampled,
                                    axis=1
                                ),
                                axis=1
                            ) == 0
                        ):

                            raise ValueError(
                                "Within-batch duplicate index"
                            )

                        quotas = np.stack([

                            (
                                sampled_labels == label
                            ).sum(axis=1)

                            for label in np.unique(
                                lookup[lookup >= 0]
                            )
                        ])

                        sample_report.update({

                            "draws":
                                int(sampled.size),

                            "unique_ids":
                                int(np.unique(sampled).size),

                            "min_class_per_batch":
                                int(quotas.min()),

                            "max_class_per_batch":
                                int(quotas.max())
                        })

                        logs[epoch] = sha(sample_path)

                        sample_report.update({
                            "sha256": logs[epoch],
                            "status": "PASS"
                        })

                    except Exception as exc:

                        sample_report.update({
                            "status": "FAIL",
                            "error": str(exc)
                        })

                        reasons.append(
                            f"Epoch {epoch}: "
                            "sampler verification failed"
                        )

                    samples.append(sample_report)

                # ============================================
                # 10. CHECKPOINT INVENTORY
                # ============================================

                for name in (
                    "last.pt",
                    "best_validation.pt"
                ):

                    path = history_path.parent / name

                    row[name + "_bytes"] = (
                        path.stat().st_size
                        if path.is_file()
                        else 0
                    )

                    if not row[name + "_bytes"]:

                        reasons.append(
                            f"Missing checkpoint: {name}"
                        )

                # ============================================
                # 11. SELECT VALID MODEL EXECUTIONS
                # ============================================

                if not reasons:

                    best = max(
                        history,
                        key=lambda record: float(
                            record["auc"]
                        )
                    )

                    row.update({

                        "best_auc":
                            float(best["auc"]),

                        "best_auc_epoch":
                            int(best["epoch"]),

                        "final_auc":
                            float(history[-1]["auc"]),

                        "final_macro_f1":
                            float(history[-1]["macro_f1"]),

                        "peak_cuda_allocated_bytes":
                            max(
                                int(
                                    record.get(
                                        "peak_cuda_allocated_bytes",
                                        0
                                    ) or 0
                                )
                                for record in history
                            ),

                        "active_parameters":
                            history[-1].get(
                                "active_parameters"
                            )
                    })

                    pair = (
                        dataset,
                        model
                    )

                    if (
                        pair not in groups[group]

                        or run.name >
                        groups[group][pair][0]["run"]
                    ):

                        groups[group][pair] = (
                            row,
                            history,
                            logs
                        )

            except Exception as exc:

                reasons.append(str(exc))

            row.update({

                "status":
                    "PASS" if not reasons else "REVIEW",

                "reasons":
                    "; ".join(dict.fromkeys(reasons))
            })

            candidates.append(row)

    # ========================================================
    # 12. PROVENANCE GROUP ANALYSIS
    # ========================================================

    # Never combine incompatible provenance groups.

    for group, pairs in groups.items():

        groups_report.append({

            "group": group,

            "complete_pairs": len(pairs),

            "missing":
                sorted(EXPECTED - set(pairs))
        })

    selected_group = max(
        groups,
        key=lambda group: (
            len(groups[group]),
            group
        ),
        default=None
    )

    selected = groups.get(
        selected_group,
        {}
    )

    coverage = []
    results = []
    sampler_conflicts = []

    # ========================================================
    # 13. PERFORMANCE AND COMPUTATIONAL ANALYSIS
    # ========================================================

    for dataset, model in sorted(EXPECTED):

        coverage.append({

            "dataset": dataset,

            "variant": model,

            "status":
                "COMPLETE"
                if (dataset, model) in selected
                else "MISSING"
        })

        if (dataset, model) not in selected:
            continue

        row, history, logs = selected[
            dataset, model
        ]

        results.append(row)

        epochs.extend(
            dict(
                record,
                source_run=row["run"]
            )
            for record in history
        )

        times = [

            float(record["train_seconds"])
            + float(record["val_seconds"])

            for record in history
        ]

        prototype_times = [

            float(record["prototype_seconds"])

            for record in history

            if int(record["epoch"]) >= 5
        ]

        mean_epoch_time = (
            sum(times) / len(times)
        )

        bank = model in ("A6", "B4")

        mean_prototype_time = (

            sum(prototype_times)
            / len(prototype_times)

            if bank
            else 0
        )

        # A 50-epoch estimate for a 5-epoch warm-up,
        # including 46 prototype refreshes where applicable.

        estimated_hours = (

            50 * mean_epoch_time

            + 46 * mean_prototype_time

        ) / 3600

        estimates.append({

            "dataset": dataset,

            "variant": model,

            "mean_epoch_seconds":
                mean_epoch_time,

            "mean_refresh_seconds":
                mean_prototype_time,

            "estimated_50_epoch_hours":
                estimated_hours,

            "pilot_observed_seconds":

                sum(times)

                + sum(
                    float(record["prototype_seconds"])
                    for record in history
                )
        })

    # ========================================================
    # 14. CROSS-CONFIGURATION SAMPLER COMPARISON
    # ========================================================

    for dataset in DATA:

        for epoch in range(1, 8):

            hashes = {

                logs.get(epoch)

                for (
                    ds, _
                ), (
                    _, _, logs
                ) in selected.items()

                if ds == dataset
            }

            if len(hashes) > 1:

                sampler_conflicts.append({

                    "dataset": dataset,

                    "epoch": epoch,

                    "different_hashes": len(hashes)
                })

    # ========================================================
    # 15. GENERATE ALL REPORTS
    # ========================================================

    reports = {

        "01_file_inventory":
            inventory,

        "02_run_catalog":
            catalog,

        "03_manifest_verification":
            manifests,

        "04_model_candidates":
            candidates,

        "05_sampler_audit":
            samples,

        "06_pilot_coverage":
            coverage,

        "07_selected_models":
            results,

        "08_selected_epoch_metrics":
            epochs,

        "09_runtime_estimates":
            estimates,

        "10_provenance_groups":
            groups_report,

        "11_sampler_conflicts":
            sampler_conflicts,

        "12_errors":
            errors
    }

    for name, rows in reports.items():

        writec(
            destination / (name + ".csv"),
            rows
        )

    # ========================================================
    # 16. FINAL READINESS SUMMARY
    # ========================================================

    ready = (
        len(selected) == 15
        and not sampler_conflicts
    )

    report = {

        "status":

            "PILOT_REVIEW_READY"
            if ready
            else "PILOT_REVIEW_REQUIRED",

        "expected_runs": 15,

        "selected_runs": len(selected),

        "expected_epochs": 105,

        "selected_epochs": len(epochs),

        "selected_group": selected_group,

        "excluded_checkpoint_bytes": sum(

            row["bytes"]

            for row in inventory

            if row["extension"] in (".pt", ".pth")
        ),

        "sampler_conflicts":
            len(sampler_conflicts),

        "errors":
            len(errors),

        "checkpoint_contents_verified":
            False,

        "test_scoring_performed":
            False,

        "patient_independence_verified":
            False,

        "full_training_authorized":
            False
    }

    writej(
        destination / "13_summary.json",
        report
    )

    # ========================================================
    # 17. BUILD A COMPACT REVIEW PACKAGE
    # ========================================================

    archive = (
        destination
        / "Phase11A_Review_Package.zip"
    )

    with zipfile.ZipFile(

        archive,
        "w",
        zipfile.ZIP_DEFLATED,
        compresslevel=6

    ) as package:

        for path in sorted(
            destination.rglob("*")
        ):

            if (
                path.is_file()
                and path != archive
            ):

                package.write(
                    path,
                    path.relative_to(destination)
                )

    # Verify that the generated ZIP is readable.

    with zipfile.ZipFile(archive) as package:

        if package.testzip() is not None:

            raise RuntimeError(
                "ZIP integrity check failed"
            )

    # ========================================================
    # 18. DISPLAY EXECUTION SUMMARY
    # ========================================================

    print()
    print("=" * 65)
    print("PHASE11A COLLECTION SUMMARY")
    print("=" * 65)

    print(
        json.dumps(
            report,
            indent=2
        )
    )

    size_mb = (
        archive.stat().st_size
        / 1024**2
    )

    print()
    print("Upload the following file:")
    print(archive)
    print(f"Package size: {size_mb:.2f} MiB")
    print("=" * 65)


if __name__ == "__main__":
    main()