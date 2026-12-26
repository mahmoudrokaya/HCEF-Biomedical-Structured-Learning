
"""
Phase 09
Biomedical Dataset Acquisition, Integrity Verification
and Leakage-Safe Preparation.

Approved acquisition:
    PathMNIST 64x64
    OrganAMNIST 64x64
    PneumoniaMNIST 64x64

BreakHis is conditional and is not downloaded.
"""

import argparse
import csv
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import tempfile
import time
import unittest
import zipfile

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"D:\48\481\New Papers\HCEF\Final_Paper"
    r"\Biomedical\Experiments"
)

RECORD = "https://zenodo.org/records/10519652"

API = "https://zenodo.org/api/records/10519652"

SPLITS = ("train", "val", "test")

SIZE = 64

BLOCK = 256

CAP = 5000


# Dataset specification:
# Channels, classes, train/validation/test counts, MD5

DATA = {

    "pathmnist": (
        3,
        9,
        (89996, 10004, 7180),
        "55aa9c1e0525abe5a6b9d8343a507616"
    ),

    "organamnist": (
        1,
        11,
        (34561, 6491, 17778),
        "2dcccc29b88e6da5a01161ef20cda288"
    ),

    "pneumoniamnist": (
        1,
        2,
        (4708, 524, 624),
        "8f4eceb4ccffa70c672198ea285246c6"
    )
}


GROUP_NOTES = {

    "pathmnist": (
        "Source-separated test per dataset paper; "
        "patient-level train/val independence not established."
    ),

    "organamnist": (
        "Documented scan partition (115/16/70); "
        "NPZ does not expose scan identifiers."
    ),

    "pneumoniamnist": (
        "Official source partition; "
        "NPZ does not expose patient identifiers."
    )
}


# ============================================================
# 2. CONDITIONAL BREAKHIS INVESTIGATION
# ============================================================

BREAKHIS = """# Conditional BreakHis investigation

Official source:
https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/

Original paper:
https://doi.org/10.1109/TBME.2015.2496264

No BreakHis archive was acquired.

Source states non-commercial research use;
verify terms and archive access separately.

Introductory total conflicts with table total 7909
(2480 benign, 5429 malignant) from 82 patients.

After separate approval:

1. Inventory all image filenames.
2. Reconcile image counts and patient identifiers
   with source and fold definitions.
3. Verify all magnifications:
   40x, 100x, 200x and 400x.
4. Group all images of each patient across
   magnifications into the same partition.
5. Use outer patient-grouped folds.
6. Use inner grouped validation.
7. Binary classification is the primary task.
8. Investigate 8 subtypes only if sufficient
   patient-level representation exists.

The test fold must never be used for fitting,
prototype calculation, hyperparameter selection
or calibration.

Report patient-level metrics and grouped uncertainty.

Do not claim patient independence until identifiers
and partitions have been validated.
"""


# ============================================================
# 3. ARCHIVE CHECKSUM VERIFICATION
# ============================================================

def hashes(path):

    md5 = hashlib.md5()
    sha = hashlib.sha256()

    with Path(path).open("rb") as f:

        for b in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            md5.update(b)
            sha.update(b)

    return md5.hexdigest(), sha.hexdigest()


def valid(path, md5, size=None):

    return (

        path.is_file()

        and (
            size is None
            or path.stat().st_size == size
        )

        and hashes(path)[0] == md5

    )


# ============================================================
# 4. OFFICIAL REPOSITORY METADATA
# ============================================================

def metadata(opener=urlopen):

    req = Request(

        API,

        headers={
            "Accept": "application/json",
            "User-Agent": "HCEF-Phase09"
        }
    )

    with opener(req, timeout=60) as r:

        b = r.read(
            2 * 1024 * 1024 + 1
        )

    if len(b) > 2 * 1024 * 1024:

        raise ValueError(
            "Metadata too large"
        )

    j = json.loads(b)

    if str(j.get("id")) != "10519652":

        raise ValueError(
            "Wrong Zenodo release"
        )

    records = {

        f["key"]: f

        for f in j["files"]
    }

    result = {}

    for key, (_, _, _, md5) in DATA.items():

        name = key + "_64.npz"

        f = records[name]

        if (

            f["checksum"] != "md5:" + md5

            or not isinstance(f["size"], int)

            or f["size"] < 1

        ):

            raise ValueError(

                "Unexpected archive metadata: "
                + name
            )

        result[key] = f["size"]

    return result


# ============================================================
# 5. CONTROLLED AND RESUMABLE ACQUISITION
# ============================================================

def acquire(
    url,
    dest,
    md5,
    size,
    opener=urlopen,
    retries=4
):

    """
    Resume only verified HTTP range responses.

    Never overwrite an existing final archive.

    Promote .part files only after checksum verification.
    """

    dest = Path(dest)

    if dest.exists():

        if not valid(dest, md5, size):

            raise ValueError(

                "Existing archive invalid; "
                "move it manually: " + str(dest)
            )

        return "EXISTING_VERIFIED"

    dest.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    part = dest.with_name(
        dest.name + ".part"
    )

    for attempt in range(retries):

        # Handle a complete partial download.

        if (

            part.exists()

            and part.stat().st_size == size

        ):

            if not valid(part, md5, size):

                raise ValueError(

                    "Complete partial has invalid MD5; "
                    "move it manually: " + str(part)
                )

            os.replace(part, dest)

            return "ACQUIRED_VERIFIED"

        start = (

            part.stat().st_size

            if part.exists()

            else 0
        )

        if start > size:

            raise ValueError(

                "Partial exceeds expected size; "
                "move it manually"
            )

        # Disk space check.

        if (

            shutil.disk_usage(dest.parent).free

            < size - start + 16 * 1024**2

        ):

            raise OSError(
                "Insufficient free disk space"
            )

        headers = {

            "User-Agent": "HCEF-Phase09",

            "Accept-Encoding": "identity"
        }

        if start:

            headers["Range"] = f"bytes={start}-"

        try:

            req = Request(
                url,
                headers=headers
            )

            with opener(
                req,
                timeout=60
            ) as r:

                if (

                    hasattr(r, "geturl")

                    and not r.geturl().startswith(
                        "https://"
                    )

                ):

                    raise ValueError(
                        "Non-HTTPS response"
                    )

                status = r.status

                if (

                    r.headers.get(
                        "Content-Encoding",
                        "identity"
                    ).lower() != "identity"

                ):

                    raise ValueError(
                        "Unexpected content encoding"
                    )

                if status == 206:

                    m = re.fullmatch(

                        r"bytes (\d+)-(\d+)/(\d+)",

                        r.headers.get(
                            "Content-Range",
                            ""
                        )
                    )

                    if (

                        not m

                        or tuple(
                            map(int, m.groups())
                        ) != (
                            start,
                            size - 1,
                            size
                        )

                    ):

                        raise ValueError(
                            "Invalid Content-Range"
                        )

                    mode = "ab"

                elif status == 200:

                    # Server ignored Range.
                    # Restart instead of appending.

                    start = 0

                    mode = "wb"

                else:

                    raise OSError(
                        f"HTTP status {status}"
                    )

                length = r.headers.get(
                    "Content-Length"
                )

                if (

                    length is not None

                    and int(length) != size - start

                ):

                    raise ValueError(
                        "Unexpected response length"
                    )

                with part.open(mode) as f:

                    done = start

                    while True:

                        b = r.read(1024 * 1024)

                        if not b:
                            break

                        if done + len(b) > size:

                            raise ValueError(

                                "Response exceeds "
                                "expected size"
                            )

                        f.write(b)

                        done += len(b)

                if done != size:

                    raise OSError(
                        "Incomplete response"
                    )

            # Final checksum verification.

            if not valid(part, md5, size):

                raise ValueError(

                    "Downloaded archive MD5 mismatch; "
                    "partial retained"
                )

            os.replace(part, dest)

            return "ACQUIRED_VERIFIED"

        except (
            OSError,
            TimeoutError,
            http.client.HTTPException
        ) as e:

            if attempt == retries - 1:

                raise

            print(

                "Retry:",

                dest.name,

                str(e),

                flush=True
            )

            time.sleep(
                min(2**attempt, 8)
            )

    raise RuntimeError(
        "Acquisition incomplete"
    )


# ============================================================
# 6. CSV REPORT WRITER
# ============================================================

def csv_out(path, fields, rows):

    with Path(path).open(

        "w",

        encoding="utf-8",

        newline=""

    ) as f:

        w = csv.DictWriter(

            f,

            fieldnames=fields
        )

        w.writeheader()

        w.writerows(rows)


# ============================================================
# 7. PERCEPTUAL IMAGE HASHING
# ============================================================

def dhashes(images):

    """
    8x9 block-mean luminance representation.

    Generate a 64-bit horizontal difference hash
    for each image.
    """

    x = images.astype(np.float32)

    if x.ndim == 4:

        x = (

            x[..., 0] * 0.299

            + x[..., 1] * 0.587

            + x[..., 2] * 0.114
        )

    y = np.linspace(
        0, SIZE, 9, dtype=int
    )

    z = np.linspace(
        0, SIZE, 10, dtype=int
    )

    q = np.add.reduceat(

        x,

        y[:-1],

        axis=1
    )

    q = np.add.reduceat(

        q,

        z[:-1],

        axis=2
    )

    q /= (

        np.diff(y)[None, :, None]

        * np.diff(z)[None, None, :]
    )

    bits = (

        q[:, :, 1:] > q[:, :, :-1]

    ).reshape(-1, 64)

    return [

        int.from_bytes(
            b.tobytes(),
            "big"
        )

        for b in np.packbits(
            bits,
            axis=1
        )
    ]


# ============================================================
# 8. SAFE NPY EXTRACTION
# ============================================================

def extract_array(
    z,
    name,
    path,
    limit
):

    info = z.getinfo(name)

    if info.file_size > limit:

        raise ValueError(

            "Unexpected array byte size: " + name
        )

    with z.open(info) as inp, path.open("wb") as out:

        shutil.copyfileobj(

            inp,

            out,

            1024 * 1024
        )

    # Memory-mapped loading avoids decoding the
    # entire collection into RAM.

    return np.load(

        path,

        mmap_mode="r",

        allow_pickle=False
    )


# ============================================================
# 9. NPZ STRUCTURE AND NUMERICAL VALIDATION
# ============================================================

def inspect_npz(
    archive,
    key,
    spec,
    out
):

    ch, k, counts, _ = spec

    records = []

    distributions = []

    sample = {}

    expected = {

        s + "_" + a + ".npy"

        for s in SPLITS

        for a in (
            "images",
            "labels"
        )
    }

    with zipfile.ZipFile(archive) as z:

        if (

            set(z.namelist()) != expected

            or len(z.namelist()) != 6

        ):

            raise ValueError(

                "Unexpected or duplicate NPZ members"
            )

        for split, n in zip(
            SPLITS,
            counts
        ):

            print(

                key,

                split,

                "validating",

                n,

                "samples",

                flush=True
            )

            # Extract only one partition at a time.

            if (

                shutil.disk_usage(out).free

                < n * (
                    SIZE * SIZE * ch + 8
                ) + 2 * 1024**2

            ):

                raise OSError(

                    "Insufficient temporary disk space"
                )

            with tempfile.TemporaryDirectory(
                dir=out
            ) as t:

                p = Path(t)

                x = y = None

                try:

                    x = extract_array(

                        z,

                        split + "_images.npy",

                        p / "x.npy",

                        n * SIZE * SIZE * ch + 65536
                    )

                    y = extract_array(

                        z,

                        split + "_labels.npy",

                        p / "y.npy",

                        n * 8 + 65536
                    )

                    # Validate expected image dimensions.

                    shape = (

                        (n, SIZE, SIZE, 3)

                        if ch == 3

                        else (n, SIZE, SIZE)
                    )

                    if (

                        x.shape != shape

                        or x.dtype != np.uint8

                    ):

                        raise ValueError(

                            f"{split}: invalid image "
                            f"shape/dtype {x.shape}/{x.dtype}"
                        )

                    # Validate label structure.

                    if (

                        y.shape not in (
                            (n,),
                            (n, 1)
                        )

                        or y.dtype.kind not in "iu"

                    ):

                        raise ValueError(

                            f"{split}: invalid label "
                            f"shape/dtype {y.shape}/{y.dtype}"
                        )

                    labels = np.asarray(y).reshape(-1)

                    if (

                        np.any(labels < 0)

                        or np.any(labels >= k)

                    ):

                        raise ValueError(

                            split + ": labels out of range"
                        )

                    # Calculate class distributions.

                    hist = np.bincount(

                        labels.astype(np.int64),

                        minlength=k
                    )

                    for c, num in enumerate(hist):

                        distributions.append(

                            dict(

                                dataset=key,

                                split=split,

                                label=c,

                                count=int(num),

                                fraction=round(
                                    int(num) / n,
                                    8
                                )
                            )
                        )

                    if np.any(hist == 0):

                        raise ValueError(

                            split + ": absent class"
                        )

                    # Calculate image fingerprints
                    # in small batches.

                    for begin in range(
                        0,
                        n,
                        BLOCK
                    ):

                        batch = x[
                            begin:begin + BLOCK
                        ]

                        dh = dhashes(batch)

                        for j, img in enumerate(batch):

                            ix = begin + j

                            label = int(labels[ix])

                            sha = hashlib.sha256(

                                img.tobytes()

                            ).hexdigest()

                            records.append(

                                (
                                    split,
                                    ix,
                                    label,
                                    sha,
                                    dh[j]
                                )
                            )

                            # Training images only
                            # for example visualizations.

                            if (

                                split == "train"

                                and label not in sample

                            ):

                                sample[label] = img.copy()

                        del batch

                    del labels

                finally:

                    # Explicitly close memory maps.
                    # Required for Windows temporary
                    # directory cleanup.

                    if x is not None:

                        x._mmap.close()

                    if y is not None:

                        y._mmap.close()

                    del x, y


    # --------------------------------------------------------
    # Generate reproducible sample manifest.
    #
    # Preserve original archive indices.
    # No reshuffling or automatic duplicate removal.
    # --------------------------------------------------------

    fields = [

        "dataset",

        "split",

        "index",

        "label",

        "image_sha256",

        "dhash64",

        "group_id"
    ]

    csv_out(

        out / f"{key}_split_manifest.csv",

        fields,

        (

            dict(

                dataset=key,

                split=s,

                index=i,

                label=c,

                image_sha256=h,

                dhash64=f"{d:016x}",

                group_id="UNKNOWN"
            )

            for s, i, c, h, d in records
        )
    )


    # --------------------------------------------------------
    # Generate training examples.
    # --------------------------------------------------------

    canvas = Image.new(

        "RGB",

        (
            min(k, 6) * 92,

            ((k + 5) // 6) * 90
        ),

        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for c, img in sorted(sample.items()):

        x0 = (c % 6) * 92 + 10

        y0 = (c // 6) * 90

        canvas.paste(

            Image.fromarray(img).convert("RGB"),

            (x0, y0)
        )

        draw.text(

            (x0, y0 + 65),

            f"Class {c}",

            fill="black"
        )

    canvas.save(

        out / f"{key}_training_examples.png"
    )

    return records, distributions


# ============================================================
# 10. EXACT DUPLICATE DETECTION
# ============================================================

def exact_groups(records):

    groups = defaultdict(list)

    for s, i, c, h, d in records:

        groups[h].append(
            (s, i, c)
        )

    for h, members in groups.items():

        if len(members) > 1:

            sets = Counter(

                s

                for s, _, _ in members
            )

            yield dict(

                image_sha256=h,

                images=len(members),

                train=sets["train"],

                val=sets["val"],

                test=sets["test"],

                cross_split=len(sets) > 1,

                label_conflict=(

                    len(
                        {c for _, _, c in members}
                    ) > 1
                ),

                members=json.dumps(

                    members,

                    separators=(",", ":")
                )
            )


# ============================================================
# 11. NEAR-DUPLICATE CANDIDATE DETECTION
# ============================================================

def bands(h):

    return tuple(

        (
            i,

            (h >> (16 * i)) & 65535
        )

        for i in range(4)
    )


def near_audit(
    records,
    cap=CAP,
    example_limit=200
):

    """
    Cross-split dHash Hamming-distance investigation.

    Complete for Hamming distance <= 3 unless the
    candidate cap is reached.

    Near matches require scientific inspection.
    They are not automatically declared duplicates.
    """

    index = defaultdict(list)

    examples = []

    skipped = 0

    compared = 0

    matches = 0

    conflicts = 0

    for split in SPLITS:

        current = [

            i

            for i, r in enumerate(records)

            if r[0] == split
        ]

        for i in current:

            s, ix, c, sha, h = records[i]

            buckets = [

                index.get(b, [])

                for b in bands(h)
            ]

            # Bound computational work.
            # Explicitly report skipped queries.

            if sum(map(len, buckets)) > cap:

                skipped += 1

                continue

            candidates = set(

                j

                for b in buckets

                for j in b
            )

            for j in candidates:

                ps, pi, pc, ph, pd = records[j]

                # Exact duplicates are handled
                # by the previous investigation.

                if sha == ph:

                    continue

                compared += 1

                dist = (h ^ pd).bit_count()

                if dist <= 3:

                    matches += 1

                    conflicts += int(c != pc)

                    if len(examples) < example_limit:

                        examples.append(

                            dict(

                                split_a=ps,

                                index_a=pi,

                                label_a=pc,

                                split_b=s,

                                index_b=ix,

                                label_b=c,

                                distance=dist
                            )
                        )

        # Add this complete partition to the index
        # only after its cross-split comparisons.

        for i in current:

            for b in bands(records[i][4]):

                index[b].append(i)

    return (

        dict(

            compared_pairs=compared,

            near_pairs=matches,

            label_conflicting_pairs=conflicts,

            skipped_queries=skipped,

            complete_for_dhash_radius_3=(
                skipped == 0
            ),

            threshold=3,

            candidate_cap=cap,

            examples_saved=len(examples)
        ),

        examples
    )


# ============================================================
# 12. MAIN PHASE 09 EXECUTION
# ============================================================

def main_run(
    root,
    download=False,
    cap=CAP
):

    root = Path(root)

    if not root.is_dir():

        raise FileNotFoundError(root)

    # Preserve previous runs by using timestamped output.

    out = (

        root

        / "outputs"

        / "Phase09"

        / datetime.now(
            timezone.utc
        ).strftime("%Y%m%dT%H%M%S_%fZ")
    )

    out.mkdir(

        parents=True,

        exist_ok=False
    )

    (out / "10_breakhis_plan.md").write_text(

        BREAKHIS,

        encoding="utf-8"
    )

    acq = []

    integrity = []

    classes = []

    exact = []

    near = []

    examples = []

    groups = []

    readiness = []

    sizes = {}

    api_error = ""

    if download:

        try:

            sizes = metadata()

        except Exception as e:

            api_error = str(e)


    # --------------------------------------------------------
    # Process approved datasets only.
    # --------------------------------------------------------

    for key, spec in DATA.items():

        print("=" * 60)

        print(
            "Processing:",
            key,
            flush=True
        )

        md5 = spec[3]

        archive = (

            root

            / "data"

            / key

            / (key + "_64.npz")
        )

        url = (

            RECORD

            + "/files/"

            + archive.name

            + "?download=1"
        )

        status = "NOT_AVAILABLE"

        err = ""

        cross = 0

        conflict = 0

        near_info = {}

        digest = ""

        sha = ""

        acquired = False

        try:

            # Existing archives are reused only
            # after integrity verification.

            if archive.exists():

                if not valid(

                    archive,

                    md5,

                    sizes.get(key)
                ):

                    raise ValueError(

                        "Existing archive "
                        "checksum/size mismatch"
                    )

                status = "EXISTING_VERIFIED"

            elif download:

                if key not in sizes:

                    raise ValueError(

                        "Metadata unavailable: "
                        + api_error
                    )

                status = acquire(

                    url,

                    archive,

                    md5,

                    sizes[key]
                )

            else:

                raise FileNotFoundError(

                    "Use --download to acquire "
                    "approved archive"
                )

            acquired = True

            digest, sha = hashes(archive)

            # Validate dataset.

            records, dist = inspect_npz(

                archive,

                key,

                spec,

                out
            )

            classes.extend(dist)

            # Exact duplicate investigation.

            g = list(
                exact_groups(records)
            )

            cross = sum(

                r["cross_split"]

                for r in g
            )

            conflict = sum(

                r["label_conflict"]

                for r in g
            )

            exact.extend(

                dict(
                    dataset=key,
                    **r
                )

                for r in g
            )

            # Near-duplicate investigation.

            near_info, pairs = near_audit(

                records,

                cap
            )

            examples.extend(

                dict(
                    dataset=key,
                    **r
                )

                for r in pairs
            )

            # Scientific readiness assessment.

            if cross or conflict:

                decision = (

                    "BLOCKED_EXACT_DUPLICATE_REVIEW"
                )

            elif (

                near_info["near_pairs"]

                or near_info["skipped_queries"]

            ):

                decision = (

                    "CONDITIONAL_NEAR_DUPLICATE_REVIEW"
                )

            else:

                decision = (

                    "CONDITIONAL_IMAGE_BENCHMARK"
                )

            integrity.append(

                dict(

                    dataset=key,

                    status="PASS",

                    samples=len(records),

                    expected=sum(spec[2]),

                    md5=digest,

                    sha256=sha,

                    manifest_sha256=hashes(

                        out / f"{key}_split_manifest.csv"

                    )[1],

                    error=""
                )
            )

        except Exception as e:

            print(

                key,

                "FAILED:",

                e,

                flush=True
            )

            err = str(e)

            decision = "BLOCKED_VALIDATION"

            integrity.append(

                dict(

                    dataset=key,

                    status="FAIL",

                    samples="",

                    expected=sum(spec[2]),

                    md5=digest,

                    sha256=sha,

                    manifest_sha256="",

                    error=err
                )
            )


        # Acquisition report

        acq.append(

            dict(

                dataset=key,

                status=(

                    status

                    if acquired

                    else "FAILED_OR_MISSING"
                ),

                archive=str(archive),

                url=url,

                expected_md5=md5,

                expected_bytes=sizes.get(
                    key,
                    ""
                ),

                actual_bytes=(

                    archive.stat().st_size

                    if archive.exists()

                    else ""
                ),

                error=(

                    ""

                    if acquired

                    else err
                )
            )
        )


        # Perceptual audit summary

        near.append(

            dict(

                dataset=key,

                status=(

                    "COMPLETE_OR_CAPPED"

                    if near_info

                    else "NOT_RUN"
                ),

                **near_info
            )
        )


        # Group independence investigation

        groups.append(

            dict(

                dataset=key,

                group_audit=(
                    "NOT_VERIFIABLE_FROM_NPZ"
                ),

                evidence=GROUP_NOTES[key],

                patient_independence_claim=(
                    "NOT_ALLOWED"
                )
            )
        )


        # Final readiness status

        readiness.append(

            dict(

                dataset=key,

                decision=decision,

                cross_split_exact_groups=cross,

                exact_label_conflict_groups=conflict,

                near_pairs=near_info.get(
                    "near_pairs",
                    ""
                ),

                near_skipped=near_info.get(
                    "skipped_queries",
                    ""
                ),

                error=err
            )
        )


    # ========================================================
    # 13. REPORT GENERATION
    # ========================================================

    reports = [

        (
            "01_acquisition.csv",

            "dataset status archive url expected_md5 "
            "expected_bytes actual_bytes error",

            acq
        ),

        (
            "02_integrity.csv",

            "dataset status samples expected md5 "
            "sha256 manifest_sha256 error",

            integrity
        ),

        (
            "03_class_distribution.csv",

            "dataset split label count fraction",

            classes
        ),

        (
            "04_exact_duplicate_groups.csv",

            "dataset image_sha256 images train val test "
            "cross_split label_conflict members",

            exact
        ),

        (
            "05_near_duplicate_checks.csv",

            "dataset status compared_pairs near_pairs "
            "label_conflicting_pairs skipped_queries "
            "complete_for_dhash_radius_3 threshold "
            "candidate_cap examples_saved",

            near
        ),

        (
            "06_near_duplicate_examples.csv",

            "dataset split_a index_a label_a "
            "split_b index_b label_b distance",

            examples
        ),

        (
            "07_group_audit.csv",

            "dataset group_audit evidence "
            "patient_independence_claim",

            groups
        ),

        (
            "08_readiness.csv",

            "dataset decision cross_split_exact_groups "
            "exact_label_conflict_groups near_pairs "
            "near_skipped error",

            readiness
        )
    ]

    for name, fields, rows in reports:

        csv_out(

            out / name,

            fields.split(),

            rows
        )

    summary = dict(

        phase="09",

        approved=list(DATA),

        size=SIZE,

        download_requested=download,

        api_error=api_error,

        readiness=readiness,

        training_runs=0,

        breakhis_downloaded=False,

        split_policy=(

            "Official NPZ membership preserved; "
            "no automatic exclusions"
        ),

        limitation=(

            "dHash flags candidates, not proof of "
            "duplication; patient independence unknown."
        ),

        near_audit=(

            "Within dataset across splits only, capped; "
            "no general duplicate-free claim."
        )
    )

    (out / "09_summary.json").write_text(

        json.dumps(

            summary,

            indent=2
        ),

        encoding="utf-8"
    )

    print("=" * 65)

    print("PHASE 09 SUMMARY")

    print("=" * 65)

    print("Reports:", out)

    return summary


# ============================================================
# 14. AUTOMATED VALIDATION TESTS
# ============================================================

class Tests(unittest.TestCase):

    def test_exact(self):

        r = [

            ("train", 0, 0, "a", 0),

            ("test", 0, 1, "a", 0),

            ("val", 0, 0, "b", 1)
        ]

        g = list(
            exact_groups(r)
        )

        self.assertTrue(

            g[0]["cross_split"]

            and g[0]["label_conflict"]
        )


    def test_near(self):

        r = [

            ("train", 0, 0, "a", 0),

            ("test", 0, 0, "b", 7),

            ("test", 1, 0, "c", 15)
        ]

        s, _ = near_audit(r)

        self.assertEqual(

            s["near_pairs"],

            1
        )

        self.assertTrue(

            s["complete_for_dhash_radius_3"]
        )

        s, _ = near_audit(

            r,

            cap=1
        )

        self.assertGreater(

            s["skipped_queries"],

            0
        )


    def test_dhash(self):

        a = np.zeros(

            (2, 64, 64),

            np.uint8
        )

        self.assertEqual(

            dhashes(a),

            [0, 0]
        )


    def test_npz(self):

        with tempfile.TemporaryDirectory() as t:

            p = Path(t)

            f = p / "fixture.npz"

            arr = {}

            for s in SPLITS:

                arr[s + "_images"] = np.zeros(

                    (2, 64, 64),

                    np.uint8
                )

                arr[s + "_labels"] = np.array(

                    [
                        [0],
                        [1]
                    ],

                    np.uint8
                )

            np.savez_compressed(

                f,

                **arr
            )

            r, c = inspect_npz(

                f,

                "fixture",

                (
                    1,
                    2,
                    (2, 2, 2),
                    ""
                ),

                p
            )

            self.assertEqual(

                len(r),

                6
            )

            self.assertEqual(

                len(c),

                6
            )

            # Invalid label test.

            arr["test_labels"] = np.array(

                [0, 2]
            )

            np.savez_compressed(

                f,

                **arr
            )

            with self.assertRaises(ValueError):

                inspect_npz(

                    f,

                    "bad",

                    (
                        1,
                        2,
                        (2, 2, 2),
                        ""
                    ),

                    p
                )


    def test_resume(self):

        blob = b"abcdefgh"

        md = hashlib.md5(blob).hexdigest()

        class Response(io.BytesIO):

            status = 206

            headers = {

                "Content-Range": "bytes 3-7/8",

                "Content-Length": "5"
            }

            def geturl(self):

                return "https://example.invalid/file"

        with tempfile.TemporaryDirectory() as t:

            dest = Path(t) / "a.npz"

            dest.with_name(

                "a.npz.part"

            ).write_bytes(blob[:3])

            def fake(req, timeout):

                self.assertEqual(

                    req.get_header("Range"),

                    "bytes=3-"
                )

                return Response(blob[3:])

            self.assertEqual(

                acquire(

                    "https://example.invalid/file",

                    dest,

                    md,

                    8,

                    fake
                ),

                "ACQUIRED_VERIFIED"
            )

            self.assertEqual(

                dest.read_bytes(),

                blob
            )

            self.assertEqual(

                acquire(

                    "https://example.invalid/file",

                    dest,

                    md,

                    8,

                    fake
                ),

                "EXISTING_VERIFIED"
            )


    def test_bad_range_and_md5(self):

        class R(io.BytesIO):

            status = 206

            headers = {

                "Content-Range": "bytes 2-7/8"
            }

        with tempfile.TemporaryDirectory() as t:

            dest = Path(t) / "a.npz"

            part = dest.with_name(
                "a.npz.part"
            )

            part.write_bytes(b"abc")

            with self.assertRaises(ValueError):

                acquire(

                    "https://example.invalid/a",

                    dest,

                    "0" * 32,

                    8,

                    lambda *a, **k: R(b"defgh")
                )

            self.assertEqual(

                part.read_bytes(),

                b"abc"
            )

            part.write_bytes(
                b"abcdefgh"
            )

            with self.assertRaises(ValueError):

                acquire(

                    "https://example.invalid/a",

                    dest,

                    "0" * 32,

                    8
                )

            self.assertFalse(dest.exists())


    def test_restart(self):

        blob = b"abcdefgh"

        md = hashlib.md5(blob).hexdigest()

        class R(io.BytesIO):

            status = 200

            headers = {

                "Content-Length": "8"
            }

        with tempfile.TemporaryDirectory() as t:

            dest = Path(t) / "a.npz"

            dest.with_name(

                "a.npz.part"

            ).write_bytes(b"abc")

            acquire(

                "https://example.invalid/a",

                dest,

                md,

                8,

                lambda *a, **k: R(blob)
            )

            self.assertEqual(

                dest.read_bytes(),

                blob
            )


    def test_rgb(self):

        a = np.zeros(

            (2, 64, 64, 3),

            np.uint8
        )

        self.assertEqual(

            dhashes(a),

            [0, 0]
        )

        a[:] = np.arange(

            64,

            dtype=np.uint8

        )[None, None, :, None]

        self.assertEqual(

            dhashes(a),

            [
                2**64 - 1,

                2**64 - 1
            ]
        )


    def test_missing(self):

        with tempfile.TemporaryDirectory() as t:

            s = main_run(
                Path(t)
            )

            self.assertTrue(

                all(

                    x["decision"]
                    == "BLOCKED_VALIDATION"

                    for x in s["readiness"]
                )
            )

            self.assertFalse(

                (Path(t) / "data").exists()
            )


# ============================================================
# 15. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    p = argparse.ArgumentParser(

        description=__doc__
    )

    p.add_argument(

        "--root",

        type=Path
    )

    p.add_argument(

        "--download",

        action="store_true",

        help=(
            "Acquire ONLY the three approved "
            "64px archives"
        )
    )

    p.add_argument(

        "--near-cap",

        type=int,

        default=CAP
    )

    p.add_argument(

        "--self-test",

        action="store_true"
    )

    a = p.parse_args()

    if a.self_test:

        result = unittest.TextTestRunner(

            verbosity=2

        ).run(

            unittest.defaultTestLoader

            .loadTestsFromTestCase(Tests)
        )

        raise SystemExit(

            0

            if result.wasSuccessful()

            else 1
        )

    if a.near_cap < 1:

        p.error(

            "--near-cap must be positive"
        )

    here = Path(__file__).resolve().parent

    root = (

        a.root

        or (

            here.parent

            if here.name.lower() == "code"

            else ROOT
        )
    )

    s = main_run(

        root,

        a.download,

        a.near_cap
    )

    raise SystemExit(

        1

        if any(

            x["decision"].startswith("BLOCKED")

            for x in s["readiness"]
        )

        else 0
    )
