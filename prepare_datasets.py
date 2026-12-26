#!/usr/bin/env python3
"""Acquire or verify the exact MedMNIST+ archives for HCE-F v1.0.0.

Default: read-only verification. Download or copy only by explicit request.
No NPZ rewriting, split generation, model training or test scoring.
Python 3.10+; standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DATASETS = ("pathmnist", "organamnist", "pneumoniamnist")
SPLITS = ("train", "val", "test")
CHUNK = 1024 * 1024
SHA_PATTERN = re.compile(r"[0-9a-f]{64}")


def read_inventory():
    inv = json.loads((HERE / "dataset_inventory.json").read_text(encoding="utf-8"))
    if inv["source_dataset"]["doi"] != "10.5281/zenodo.10519652":
        raise ValueError("Unexpected source dataset version")
    if inv["release"] != "v1.0.0" or set(inv["datasets"]) != set(DATASETS):
        raise ValueError("Unexpected inventory or release")
    expected = {
        item["archive"]["relative_path"]: item["archive"]["sha256"]
        for item in inv["datasets"].values()
    }
    lines = (HERE / "DATASET_MANIFEST.sha256").read_text(encoding="ascii").splitlines()
    rows = [(line.split("  ", 1)[1], line.split("  ", 1)[0]) for line in lines if line]
    if len(rows) != 3 or dict(rows) != expected:
        raise ValueError("Dataset inventory and source-checksum manifest disagree")
    for name, item in inv["datasets"].items():
        archive = item["archive"]
        if archive["relative_path"] != f"data/{name}/{name}_64.npz":
            raise ValueError("Unexpected archive path")
        if archive["download_url"] != f"https://zenodo.org/records/10519652/files/{name}_64.npz?download=1":
            raise ValueError("Unexpected download source")
    return inv


def file_digests(path, include_md5=False):
    sha = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False) if include_md5 else None
    if not path.is_file():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(CHUNK), b""):
            sha.update(block)
            if md5 is not None:
                md5.update(block)
    return sha.hexdigest(), md5.hexdigest() if md5 is not None else None


def verify(path, expected_sha, expected_md5=None):
    actual_sha, actual_md5 = file_digests(path, expected_md5 is not None)
    if actual_sha != expected_sha or (expected_md5 is not None and actual_md5 != expected_md5):
        raise ValueError(
            f"Checksum mismatch: {path}\n"
            f"  expected SHA-256: {expected_sha}\n"
            f"  observed SHA-256: {actual_sha}\n"
            "The existing file has not been modified. Restore the exact original bytes."
        )


def verify_archive(path, archive):
    verify(path, archive["sha256"], archive["md5"])


def acquire(root, name, item, download=False, copy_from=None):
    archive = item["archive"]
    relative = Path(archive["relative_path"])
    destination = root / relative
    if destination.is_symlink():
        raise ValueError(f"Refusing a symbolic-link destination: {destination}")
    if destination.exists():
        verify_archive(destination, archive)
        print(f"VERIFIED (existing): {relative.as_posix()}")
        return
    if not download and copy_from is None:
        raise FileNotFoundError(
            f"Missing {destination}. Use --download or --copy-from EXPERIMENT_ROOT."
        )
    local_source = copy_from / relative if copy_from is not None else None
    if local_source is not None:
        # Verify source before copying it; never alter your original experiment archive.
        verify_archive(local_source, archive)
    if root not in destination.parent.resolve().parents:
        raise ValueError(f"Destination must remain inside repository root: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".part",
                                         dir=destination.parent)
    os.close(handle)
    temporary = Path(temp_name)
    try:
        if local_source is not None:
            print(f"COPYING: {local_source}")
            with local_source.open("rb") as source, temporary.open("wb") as target:
                shutil.copyfileobj(source, target, length=CHUNK)
        else:
            print(f"DOWNLOADING: {archive['download_url']}", flush=True)
            request = Request(archive["download_url"], headers={"User-Agent": "HCEF-Biomedical-Data/1.0"})
            with urlopen(request, timeout=120) as response, temporary.open("wb") as target:
                total = 0
                interval = 100 * CHUNK
                next_update = interval
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    target.write(block)
                    total += len(block)
                    if total >= next_update:
                        print(f"  {total / CHUNK:.0f} MiB downloaded", flush=True)
                        next_update += interval
        verify_archive(temporary, archive)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Destination appeared during acquisition: {destination}")
        # Same-directory rename after validation. Do not run multiple acquisition
        # processes in the same repository concurrently.
        temporary.replace(destination)
        print(f"VERIFIED AND STORED: {relative.as_posix()}")
    finally:
        if temporary.exists():
            temporary.unlink()


def check_reference_files(inv):
    for key in ("training_normalization", "class_distributions"):
        spec = inv["phase09b"][key]
        verify(HERE.parent / spec["reference_copy"], spec["sha256"])
    print("VERIFIED: packaged class-distribution and normalization reference copies")


def review_manifests(root, inv, names):
    info = inv["phase09b"]
    for key in ("training_normalization", "readiness", "class_distributions"):
        spec = info[key]
        verify(root / spec["relative_path"], spec["sha256"])
    readiness_path = root / info["readiness"]["relative_path"]
    with readiness_path.open(encoding="utf-8-sig", newline="") as f:
        readiness = list(csv.DictReader(f))
    for name in names:
        item = inv["datasets"][name]
        spec = item["corrected_manifest"]
        path = root / spec["relative_path"]
        verify(path, spec["sha256"])
        states = [r for r in readiness if r["dataset"] == name]
        if len(states) != 1:
            raise ValueError(f"Invalid readiness record: {name}")
        state = states[0]
        if (state["decision"] != "CONDITIONAL_IMAGE_BENCHMARK" or
                state["manifest_sha256"] != spec["sha256"] or
                any(int(state[key]) != 0 for key in
                    ("high", "possible", "not_adjudicated", "exact_label_conflict_groups"))):
            raise ValueError(f"Readiness checks failed: {name}")
        counts = {s: 0 for s in SPLITS}
        ids, image_hashes = set(), set()
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                split, index, label = row["split"], int(row["index"]), int(row["label"])
                h = row["image_sha256"]
                if (row["dataset"] != name or split not in counts or
                        not 0 <= index < item["official_counts"][split] or
                        not 0 <= label < item["classes"] or not SHA_PATTERN.fullmatch(h) or
                        (split, index) in ids or h in image_hashes):
                    raise ValueError(f"Invalid or duplicate manifest record: {path}")
                ids.add((split, index))
                image_hashes.add(h)
                counts[split] += 1
        if any(counts[s] != item["corrected_counts"][s] for s in SPLITS):
            raise ValueError(f"Corrected membership counts mismatch: {name}")
        print(f"VERIFIED: {name} Phase 09B manifest, {counts}")
    print("VERIFIED: original Phase 09B checksums, membership and readiness; "
          "patient independence is not established.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent,
                        help="Repository root (defaults to the parent of data/)")
    parser.add_argument("--dataset", choices=("all", *DATASETS), default="all",
                        help="Dataset to prepare (default: all)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--download", action="store_true",
                      help="Download missing original archives from the official record")
    mode.add_argument("--copy-from", type=Path, metavar="EXPERIMENT_ROOT",
                      help="Copy original archives from another Experiments-style root")
    parser.add_argument("--check-manifests", action="store_true",
                        help="Also verify original Phase 09B records under outputs/")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"Repository root does not exist: {root}")
    copy_from = args.copy_from.resolve() if args.copy_from is not None else None
    if copy_from is not None and not copy_from.is_dir():
        parser.error(f"Original experiments directory does not exist: {copy_from}")
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    try:
        inv = read_inventory()
        check_reference_files(inv)
        for name in names:
            acquire(root, name, inv["datasets"][name], args.download, copy_from)
        if args.check_manifests:
            review_manifests(root, inv, names)
        print(f"SUCCESS: {len(names)} original data archive(s) verified.")
        if not args.check_manifests:
            print("The original corrected membership records were not verified. "
                  "Restore Phase 09B and use --check-manifests for that additional check.")
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"DATA PREPARATION FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
