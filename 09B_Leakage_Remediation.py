
"""
Phase 09B
Advanced Duplicate Adjudication, Leakage Remediation
and Final Experimental Preparation.

Original datasets remain unchanged.
Confirmed exact copies are excluded through manifests only.
Perceptual matches require further review.
"""

import argparse
import csv
import hashlib
import json
import math
import shutil
import tempfile
import unittest
import zipfile

from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(
    r"D:\48\481\New Papers\HCEF\Final_Paper"
    r"\Biomedical\Experiments"
)

SPLITS = ("train", "val", "test")

PRIORITY = {
    "test": 0,
    "val": 1,
    "train": 2
}

# Channels, classes, expected split counts,
# official MD5 checksum, expected near-duplicate candidates.

DATA = {

    "pathmnist": (
        3,
        9,
        (89996, 10004, 7180),
        "55aa9c1e0525abe5a6b9d8343a507616",
        8
    ),

    "organamnist": (
        1,
        11,
        (34561, 6491, 17778),
        "2dcccc29b88e6da5a01161ef20cda288",
        1997
    ),

    "pneumoniamnist": (
        1,
        2,
        (4708, 524, 624),
        "8f4eceb4ccffa70c672198ea285246c6",
        6667
    )
}


FIELDS = (
    "dataset split index label "
    "image_sha256 dhash64 group_id"
).split()


PAIR_FIELDS = (
    "dataset pair_id "
    "split_a index_a label_a "
    "split_b index_b label_b "
    "hamming same_label retained_both "
    "ssim nmae nrmse pearson psnr_db "
    "similarity_flag"
).split()


# Fixed before any real image comparisons.
# These are screening thresholds, not proof of duplication.

HIGH = (0.98, 0.02, 0.98)

MEDIUM = (0.90, 0.08, 0.90)


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def digest(path, algo="sha256"):

    h = hashlib.new(algo)

    with Path(path).open("rb") as f:

        for b in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(b)

    return h.hexdigest()


def read_csv(path):

    with Path(path).open(

        encoding="utf-8-sig",

        newline=""

    ) as f:

        return list(
            csv.DictReader(f)
        )


def write_csv(path, fields, rows):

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


def write_json(path, value):

    Path(path).write_text(

        json.dumps(

            value,

            indent=2,

            allow_nan=False
        ),

        encoding="utf-8"
    )


# ============================================================
# 3. VALIDATE PHASE 09 MANIFESTS
# ============================================================

def validate_manifest(
    path,
    key,
    spec,
    expected_sha
):

    if digest(path) != expected_sha:

        raise ValueError(

            "Phase09 manifest SHA-256 mismatch: "

            + key
        )

    ch, k, counts, md5, expected = spec

    r = read_csv(path)

    seen = set()

    for x in r:

        if (

            x["dataset"] != key

            or x["split"] not in SPLITS

        ):

            raise ValueError(

                "Invalid manifest dataset/split"
            )

        x["index"] = int(x["index"])

        x["label"] = int(x["label"])

        if not 0 <= x["label"] < k:

            raise ValueError("Invalid label")

        if not 0 <= x["index"] < counts[
            SPLITS.index(x["split"])
        ]:

            raise ValueError("Invalid index")

        sample_id = (
            x["split"],
            x["index"]
        )

        if sample_id in seen:

            raise ValueError(

                "Repeated sample index"
            )

        seen.add(sample_id)

        if (

            len(x["image_sha256"]) != 64

            or len(x["dhash64"]) != 16

        ):

            raise ValueError(

                "Invalid hash length"
            )

        int(x["image_sha256"], 16)

        int(x["dhash64"], 16)

    if len(r) != sum(counts):

        raise ValueError(

            "Manifest count mismatch"
        )

    return sorted(

        r,

        key=lambda x: (

            SPLITS.index(x["split"]),

            x["index"]
        )
    )


# ============================================================
# 4. RECONSTRUCT ALL NEAR-DUPLICATE CANDIDATES
# ============================================================

def bands(h):

    return [

        (
            j,

            (h >> (16 * j)) & 65535
        )

        for j in range(4)
    ]


def candidates(rows):

    """
    Four non-overlapping 16-bit bands.

    A Hamming distance <= 3 implies that at least
    one of these four bands must be identical.

    No candidate cap is applied in Phase 09B.
    """

    index = defaultdict(list)

    for split in SPLITS:

        current = [

            r

            for r in rows

            if r["split"] == split
        ]

        for b in current:

            h = int(
                b["dhash64"],
                16
            )

            ids = set(

                i

                for band in bands(h)

                for i in index.get(
                    band,
                    []
                )
            )

            for i in sorted(ids):

                a = rows[i]

                # Exact duplicate pairs are processed
                # separately by exact_remediation().

                if (

                    a["image_sha256"]

                    == b["image_sha256"]

                ):

                    continue

                distance = (

                    int(a["dhash64"], 16) ^ h

                ).bit_count()

                if distance <= 3:

                    yield a, b, distance

        # Add the full current partition after
        # comparing it with all earlier partitions.

        for i, r in enumerate(rows):

            if r["split"] == split:

                for band in bands(

                    int(r["dhash64"], 16)
                ):

                    index[band].append(i)


# ============================================================
# 5. DETERMINISTIC EXACT-DUPLICATE REMEDIATION
# ============================================================

def ident(r):

    return (
        r["split"],
        r["index"]
    )


def exact_remediation(rows):

    groups = defaultdict(list)

    for r in rows:

        groups[
            r["image_sha256"]
        ].append(r)

    removed = set()

    audit = []

    conflicting = 0

    for h, members in groups.items():

        if len(members) < 2:

            continue

        # Exact matches with different labels must
        # remain unresolved until reviewed.

        if len(

            {r["label"] for r in members}

        ) != 1:

            conflicting += 1

            for r in members:

                audit.append(

                    dict(

                        dataset=r["dataset"],

                        image_sha256=h,

                        split=r["split"],

                        index=r["index"],

                        label=r["label"],

                        action="REVIEW_LABEL_CONFLICT",

                        keep_split="",

                        keep_index=""
                    )
                )

            continue

        # Preserve the higher-priority partition.
        # Within a partition, keep the lowest index.

        canonical = min(

            members,

            key=lambda r: (

                PRIORITY[r["split"]],

                r["index"]
            )
        )

        for r in members:

            keep = (

                ident(r)

                == ident(canonical)
            )

            if not keep:

                removed.add(
                    ident(r)
                )

            audit.append(

                dict(

                    dataset=r["dataset"],

                    image_sha256=h,

                    split=r["split"],

                    index=r["index"],

                    label=r["label"],

                    action=(

                        "KEEP"

                        if keep

                        else "EXCLUDE_EXACT_COPY"
                    ),

                    keep_split=canonical["split"],

                    keep_index=canonical["index"]
                )
            )

    kept = [

        r

        for r in rows

        if ident(r) not in removed
    ]

    return (

        kept,

        removed,

        audit,

        conflicting
    )


# ============================================================
# 6. LOCAL MEAN CALCULATION
# ============================================================

def boxmean(x, w=7):

    """
    Valid-window uniform local mean
    using a padded integral image.
    """

    p = np.pad(

        x,

        (
            (1, 0),
            (1, 0),
            (0, 0)
        ),

        mode="constant"
    )

    p = p.cumsum(0).cumsum(1)

    return (

        p[w:, w:]

        - p[:-w, w:]

        - p[w:, :-w]

        + p[:-w, :-w]

    ) / (w * w)


# ============================================================
# 7. COMPLEMENTARY IMAGE SIMILARITY VERIFICATION
# ============================================================

def similarity(a, b):

    """
    Aligned-image similarity metrics.

    SSIM:
        Uniform 7x7 local windows.
        Population covariance.
        Data range = 1.
        Valid spatial support.
        Average across image channels.

    Additional metrics:
        Normalized MAE
        Normalized RMSE
        Pearson correlation
        PSNR
    """

    x = a.astype(np.float64) / 255.0

    y = b.astype(np.float64) / 255.0

    if x.ndim == 2:

        x = x[..., None]

        y = y[..., None]

    if (

        x.shape != y.shape

        or min(x.shape[:2]) < 7

    ):

        raise ValueError(

            "Image shape mismatch"
        )

    # Local statistics.

    mx = boxmean(x)

    my = boxmean(y)

    vx = np.maximum(

        boxmean(x * x) - mx * mx,

        0
    )

    vy = np.maximum(

        boxmean(y * y) - my * my,

        0
    )

    cov = (

        boxmean(x * y)

        - mx * my
    )

    c1 = 0.01**2

    c2 = 0.03**2

    numerator = (

        (2 * mx * my + c1)

        * (2 * cov + c2)
    )

    denominator = (

        (mx * mx + my * my + c1)

        * (vx + vy + c2)
    )

    ssim = float(

        np.mean(
            numerator / denominator
        )
    )

    # Normalized pixel differences.

    d = x - y

    mae = float(

        np.mean(
            np.abs(d)
        )
    )

    rmse = float(

        np.sqrt(
            np.mean(d * d)
        )
    )

    # Pearson correlation.

    u = x.ravel() - x.mean()

    v = y.ravel() - y.mean()

    den = float(

        np.sqrt(

            np.sum(u * u)

            * np.sum(v * v)
        )
    )

    if den > 1e-12:

        pearson = float(

            np.clip(

                np.sum(u * v) / den,

                -1,

                1
            )
        )

    else:

        # Correlation is undefined for constant images.
        # Use a conservative deterministic convention.

        pearson = (

            1.0

            if np.array_equal(a, b)

            else 0.0
        )

    ssim = float(

        np.clip(
            ssim,
            -1,
            1
        )
    )

    # Predefined screening categories.

    if (

        ssim >= HIGH[0]

        and mae <= HIGH[1]

        and pearson >= HIGH[2]

    ):

        flag = "HIGH_SIMILARITY_REVIEW"

    elif (

        ssim >= MEDIUM[0]

        and mae <= MEDIUM[1]

        and pearson >= MEDIUM[2]

    ):

        flag = "POSSIBLE_SIMILARITY_REVIEW"

    else:

        flag = "LOW_SIMILARITY_UNCONFIRMED"

    return dict(

        ssim=ssim,

        nmae=mae,

        nrmse=rmse,

        pearson=pearson,

        psnr_db=(

            ""

            if rmse == 0

            else -20 * math.log10(rmse)
        ),

        similarity_flag=flag
    )


# ============================================================
# 8. MEMORY-MAPPED IMAGE ACCESS
# ============================================================

@contextmanager
def mapped_arrays(
    archive,
    spec,
    scratch
):

    ch, k, counts, md5, expected = spec

    needed = (

        sum(counts)

        * (64 * 64 * ch + 8)

        + 1024**2
    )

    if shutil.disk_usage(scratch).free < needed:

        raise OSError(

            "Insufficient temporary disk space"
        )

    arrays = {}

    with tempfile.TemporaryDirectory(

        dir=scratch

    ) as td:

        try:

            with zipfile.ZipFile(archive) as z:

                expected_names = {

                    s + "_" + t + ".npy"

                    for s in SPLITS

                    for t in (
                        "images",
                        "labels"
                    )
                }

                if (

                    len(z.namelist()) != 6

                    or set(z.namelist()) != expected_names

                ):

                    raise ValueError(
                        "Unexpected NPZ members"
                    )

                for s, n in zip(

                    SPLITS,

                    counts
                ):

                    for t, limit in (

                        (
                            "images",

                            n * 64 * 64 * ch + 65536
                        ),

                        (
                            "labels",

                            n * 8 + 65536
                        )

                    ):

                        name = s + "_" + t + ".npy"

                        dest = Path(td) / name

                        if z.getinfo(name).file_size > limit:

                            raise ValueError(

                                "Unexpected member size"
                            )

                        with z.open(name) as f, dest.open(

                            "wb"

                        ) as g:

                            shutil.copyfileobj(

                                f,

                                g,

                                1024**2
                            )

                        a = np.load(

                            dest,

                            mmap_mode="r",

                            allow_pickle=False
                        )

                        arrays[(s, t)] = a

                        if t == "images":

                            expected_shape = (

                                (n, 64, 64, 3)

                                if ch == 3

                                else (n, 64, 64)
                            )

                            if (

                                a.dtype != np.uint8

                                or a.shape != expected_shape

                            ):

                                raise ValueError(

                                    "Unexpected image "
                                    "shape or dtype"
                                )

                        elif (

                            a.dtype.kind not in "iu"

                            or a.shape not in (

                                (n,),

                                (n, 1)
                            )

                        ):

                            raise ValueError(

                                "Unexpected label "
                                "shape or dtype"
                            )

            yield arrays

        finally:

            # Required for Windows temporary-file cleanup.

            for a in arrays.values():

                a._mmap.close()


# ============================================================
# 9. VERIFY MANIFEST-TO-IMAGE CORRESPONDENCE
# ============================================================

def verify_images(
    rows,
    arrays
):

    for r in rows:

        s = r["split"]

        i = r["index"]

        x = arrays[(s, "images")][i]

        y = int(

            np.asarray(

                arrays[(s, "labels")][i]

            ).item()
        )

        image_sha = hashlib.sha256(

            x.tobytes()

        ).hexdigest()

        if (

            y != r["label"]

            or image_sha != r["image_sha256"]

        ):

            raise ValueError(

                "Manifest/image correspondence failure: "

                + f"{s}/{i}"
            )


# ============================================================
# 10. TRAINING-ONLY NORMALIZATION STATISTICS
# ============================================================

def training_stats(
    rows,
    arrays,
    ch
):

    ids = [

        r["index"]

        for r in rows

        if r["split"] == "train"
    ]

    if not ids:

        raise ValueError(

            "No training samples"
        )

    sums = np.zeros(ch)

    squares = np.zeros(ch)

    n = 0

    for start in range(

        0,

        len(ids),

        128
    ):

        x = arrays[("train", "images")][

            ids[start:start + 128]

        ].astype(np.float64) / 255

        x = x.reshape(
            -1,
            ch
        )

        sums += x.sum(axis=0)

        squares += (x * x).sum(axis=0)

        n += len(x)

    mu = sums / n

    sd = np.sqrt(

        np.maximum(

            squares / n - mu * mu,

            0
        )
    )

    return dict(

        mean=mu.tolist(),

        std=sd.tolist(),

        train_images=len(ids),

        warning=(

            "Provisional exact-deduplicated training set; "

            "recompute if review changes it."
        )
    )


# ============================================================
# 11. SIDE-BY-SIDE COMPARISON FIGURES
# ============================================================

def montage(
    out,
    key,
    rows,
    arrays,
    limit
):

    # Highest SSIM first.
    # Clinical class labels are not shown in figures.

    ranked = sorted(

        rows,

        key=lambda r: (

            -r["ssim"],

            r["nmae"],

            r["pair_id"]
        )

    )[:limit]

    for page in range(

        0,

        len(ranked),

        8
    ):

        subset = ranked[page:page + 8]

        im = Image.new(

            "RGB",

            (
                640,

                100 * len(subset)
            ),

            "white"
        )

        draw = ImageDraw.Draw(im)

        for j, r in enumerate(subset):

            a = arrays[

                (
                    r["split_a"],

                    "images"
                )

            ][r["index_a"]]

            b = arrays[

                (
                    r["split_b"],

                    "images"
                )

            ][r["index_b"]]

            d = np.abs(

                a.astype(np.int16)

                - b.astype(np.int16)

            ).astype(np.uint8)

            y = j * 100

            for col, x in enumerate(

                (a, b, d)

            ):

                im.paste(

                    Image.fromarray(x)

                    .convert("RGB")

                    .resize((96, 96)),

                    (
                        col * 100,

                        y
                    )
                )

            draw.text(

                (310, y + 4),

                r["pair_id"],

                fill="black"
            )

            draw.text(

                (310, y + 24),

                f"SSIM {r['ssim']:.4f} | "

                f"nMAE {r['nmae']:.4f}",

                fill="black"
            )

            draw.text(

                (310, y + 44),

                f"{r['split_a']}:{r['index_a']} / "

                f"{r['split_b']}:{r['index_b']}",

                fill="black"
            )

            draw.text(

                (310, y + 64),

                "A / B / absolute difference",

                fill="black"
            )

        im.save(

            out /

            f"{key}_comparison_{page // 8 + 1:03d}.png"
        )


# ============================================================
# 12. MAIN PHASE 09B EXECUTION
# ============================================================

def run(
    root,
    p09=None,
    manifest_only=False,
    montage_limit=48
):

    root = Path(root)

    if not root.is_dir():

        raise FileNotFoundError(root)

    # Automatically select the latest completed
    # Phase 09 execution, unless explicitly specified.

    if p09 is None:

        choices = sorted(

            p

            for p in (

                root / "outputs" / "Phase09"

            ).glob("*")

            if (p / "09_summary.json").is_file()
        )

        if not choices:

            raise FileNotFoundError(

                "No Phase09 run found"
            )

        p09 = choices[-1]

    p09 = Path(p09)

    integrity = {

        x["dataset"]: x

        for x in read_csv(

            p09 / "02_integrity.csv"
        )
    }

    phase09 = {

        x["dataset"]: x

        for x in read_csv(

            p09 / "05_near_duplicate_checks.csv"
        )
    }

    # Separate output folder for each execution.

    out = (

        root

        / "outputs"

        / "Phase09B"

        / datetime.now(

            timezone.utc

        ).strftime("%Y%m%dT%H%M%S_%fZ")
    )

    out.mkdir(parents=True)

    pairs_all = []

    audit_all = []

    distributions = []

    summaries = []

    norms = {}


    # --------------------------------------------------------
    # Dataset-level investigation
    # --------------------------------------------------------

    for key, spec in DATA.items():

        print("=" * 60)

        print(

            "Processing",

            key,

            flush=True
        )

        # Confirm Phase 09 integrity prerequisites.

        if (

            integrity[key]["status"] != "PASS"

            or integrity[key]["md5"] != spec[3]

        ):

            raise ValueError(

                "Phase09 integrity prerequisite failed: "

                + key
            )

        rows = validate_manifest(

            p09 / f"{key}_split_manifest.csv",

            key,

            spec,

            integrity[key]["manifest_sha256"]
        )

        # Reconstruct every Phase 09 candidate.

        pending = list(
            candidates(rows)
        )

        expected = spec[4]

        if (

            len(pending) != expected

            or len(pending) != int(

                phase09[key]["near_pairs"]
            )

        ):

            raise ValueError(

                f"{key}: candidate reconstruction "

                f"mismatch {len(pending)} vs {expected}"
            )

        # Resolve confirmed exact duplicate groups.

        kept, removed, audit, conflicting = (

            exact_remediation(rows)
        )

        audit_all.extend(audit)

        # Verify exact cleanup consistency.

        _, residual, _, residual_conflicts = (

            exact_remediation(kept)
        )

        if (

            residual

            or residual_conflicts != conflicting

        ):

            raise AssertionError(

                "Exact cleanup inconsistency"
            )

        # Write corrected manifest.
        # Original NPZ archives are not modified.

        write_csv(

            out / f"{key}_corrected_manifest.csv",

            FIELDS,

            kept
        )

        # Compare original and corrected class distributions.

        for protocol, items in (

            ("OFFICIAL", rows),

            ("EXACT_DEDUP", kept)

        ):

            c = Counter(

                (
                    r["split"],

                    r["label"]
                )

                for r in items
            )

            for s in SPLITS:

                for label in range(spec[1]):

                    distributions.append(

                        dict(

                            dataset=key,

                            protocol=protocol,

                            split=s,

                            label=label,

                            count=c[s, label]
                        )
                    )

        # Initialize complete candidate inventory.

        pairs = []

        for n, (a, b, h) in enumerate(

            pending,

            1
        ):

            pairs.append(

                dict(

                    dataset=key,

                    pair_id=f"{key}-{n:05d}",

                    split_a=a["split"],

                    index_a=a["index"],

                    label_a=a["label"],

                    split_b=b["split"],

                    index_b=b["index"],

                    label_b=b["label"],

                    hamming=h,

                    same_label=(

                        a["label"] == b["label"]
                    ),

                    retained_both=(

                        ident(a) not in removed

                        and ident(b) not in removed
                    ),

                    similarity_flag=(

                        "NOT_IMAGE_ADJUDICATED"
                    )
                )
            )


        # ----------------------------------------------------
        # Full image-based complementary verification.
        #
        # Manifest-only mode deliberately skips this step.
        # ----------------------------------------------------

        if not manifest_only:

            archive = (

                root

                / "data"

                / key

                / (key + "_64.npz")
            )

            if (

                digest(archive, "md5") != spec[3]

                or digest(archive) != integrity[key]["sha256"]

            ):

                raise ValueError(

                    "Archive checksum mismatch: " + key
                )

            with mapped_arrays(

                archive,

                spec,

                out

            ) as arrays:

                # Verify all original image records.

                verify_images(

                    rows,

                    arrays
                )

                # Score every original candidate pair.

                for i, r in enumerate(

                    pairs,

                    1
                ):

                    a = arrays[

                        (
                            r["split_a"],

                            "images"
                        )

                    ][r["index_a"]]

                    b = arrays[

                        (
                            r["split_b"],

                            "images"
                        )

                    ][r["index_b"]]

                    r.update(

                        similarity(a, b)
                    )

                    if i % 1000 == 0:

                        print(

                            key,

                            "similarity",

                            i,

                            "/",

                            len(pairs),

                            flush=True
                        )

                # Training-only statistics.

                norms[key] = training_stats(

                    kept,

                    arrays,

                    spec[0]
                )

                # Representative side-by-side figures.

                montage(

                    out,

                    key,

                    [

                        r

                        for r in pairs

                        if r["retained_both"]
                    ],

                    arrays,

                    montage_limit
                )

        pairs_all.extend(pairs)

        # Count candidate categories only when both
        # endpoints remain in the corrected manifest.

        flags = Counter(

            r["similarity_flag"]

            for r in pairs

            if r["retained_both"]
        )

        # Readiness classification is conservative.

        if manifest_only:

            status = "MANIFEST_ONLY_NOT_READY"

        elif conflicting:

            status = "BLOCKED_EXACT_LABEL_CONFLICT"

        elif (

            flags["HIGH_SIMILARITY_REVIEW"]

            + flags["POSSIBLE_SIMILARITY_REVIEW"]

        ):

            status = "PENDING_NEAR_REVIEW"

        else:

            status = "CONDITIONAL_IMAGE_BENCHMARK"

        counts = Counter(

            r["split"]

            for r in kept
        )

        summaries.append(

            dict(

                dataset=key,

                original=len(rows),

                corrected=len(kept),

                excluded=len(removed),

                train=counts["train"],

                val=counts["val"],

                test=counts["test"],

                exact_label_conflict_groups=conflicting,

                candidates=len(pairs),

                retained_candidates=sum(

                    r["retained_both"]

                    for r in pairs
                ),

                high=flags["HIGH_SIMILARITY_REVIEW"],

                possible=flags["POSSIBLE_SIMILARITY_REVIEW"],

                low_unconfirmed=flags[

                    "LOW_SIMILARITY_UNCONFIRMED"
                ],

                not_adjudicated=flags[

                    "NOT_IMAGE_ADJUDICATED"
                ],

                decision=status,

                manifest_sha256=digest(

                    out / f"{key}_corrected_manifest.csv"
                )
            )
        )


    # ========================================================
    # 13. GENERATE PHASE 09B REPORTS
    # ========================================================

    write_csv(

        out / "01_all_candidates.csv",

        PAIR_FIELDS,

        pairs_all
    )

    write_csv(

        out / "02_exact_remediation.csv",

        (

            "dataset image_sha256 split index label "

            "action keep_split keep_index"

        ).split(),

        audit_all
    )

    write_csv(

        out / "03_class_distributions.csv",

        (

            "dataset protocol split label count"

        ).split(),

        distributions
    )

    # Review queue includes only candidates
    # remaining in the corrected manifest.

    queue = [

        r

        for r in pairs_all

        if r["retained_both"]

        and r["similarity_flag"] in (

            "HIGH_SIMILARITY_REVIEW",

            "POSSIBLE_SIMILARITY_REVIEW",

            "NOT_IMAGE_ADJUDICATED"
        )
    ]

    write_csv(

        out / "04_review_queue.csv",

        PAIR_FIELDS + ["review_decision"],

        (

            dict(

                r,

                review_decision="PENDING"
            )

            for r in queue
        )
    )

    write_csv(

        out / "05_readiness.csv",

        list(summaries[0]),

        summaries
    )

    write_json(

        out / "06_training_normalization.json",

        norms
    )

    summary = dict(

        phase="09B",

        phase09_source=str(p09),

        manifest_only=manifest_only,

        candidates=len(pairs_all),

        expected_candidates=sum(

            x[4]

            for x in DATA.values()
        ),

        exact_exclusions=sum(

            x["excluded"]

            for x in summaries
        ),

        review_queue=len(queue),

        high_threshold=HIGH,

        possible_threshold=MEDIUM,

        metrics=(

            "Aligned uniform-window SSIM 7x7 "

            "population covariance; "

            "nMAE/nRMSE range 0-1; Pearson; PSNR"
        ),

        near_exclusions=0,

        patient_independence_verified=False,

        original_archives_changed=False,

        limitations=(

            "Candidate search limited to dHash radius 3. "

            "Thresholds are provisional triage, not proof; "

            "no automatic near exclusions. "

            "Training stats must be recomputed after review."
        ),

        datasets=summaries
    )

    write_json(

        out / "07_summary.json",

        summary
    )

    print("=" * 65)

    print("PHASE 09B SUMMARY")

    print("=" * 65)

    print(

        json.dumps(

            summary,

            indent=2
        )
    )

    print(

        "Reports:",

        out
    )

    return summary


# ============================================================
# 14. AUTOMATED VALIDATION TESTS
# ============================================================

class Tests(unittest.TestCase):

    def r(
        self,
        s,
        i,
        h,
        d,
        label=0
    ):

        return dict(

            dataset="fixture",

            split=s,

            index=i,

            label=label,

            image_sha256=h,

            dhash64=f"{d:016x}",

            group_id="UNKNOWN"
        )


    def test_candidate(self):

        r = [

            self.r("train", 0, "a", 0),

            self.r("train", 1, "b", 7),

            self.r("val", 0, "c", 3),

            self.r("test", 0, "d", 15)
        ]

        expected = {

            (
                ident(a),

                ident(b)
            )

            for a in r

            for b in r

            if SPLITS.index(a["split"])

            < SPLITS.index(b["split"])

            and a["image_sha256"] != b["image_sha256"]

            and (

                int(a["dhash64"], 16)

                ^ int(b["dhash64"], 16)

            ).bit_count() <= 3
        }

        actual = {

            (
                ident(a),

                ident(b)
            )

            for a, b, h in candidates(r)
        }

        self.assertEqual(

            actual,

            expected
        )


    def test_exact_remediation(self):

        r = [

            self.r("train", 0, "a", 0),

            self.r("train", 1, "a", 0),

            self.r("val", 0, "a", 0),

            self.r("test", 0, "b", 0),

            self.r("test", 1, "b", 0)
        ]

        kept, removed, audit, c = (

            exact_remediation(r)
        )

        self.assertEqual(

            removed,

            {
                ("train", 0),

                ("train", 1),

                ("test", 1)
            }
        )

        self.assertEqual(c, 0)


    def test_conflict(self):

        r = [

            self.r("train", 0, "a", 0),

            self.r("val", 0, "a", 0, 1)
        ]

        self.assertEqual(

            exact_remediation(r)[1],

            set()
        )

        self.assertEqual(

            exact_remediation(r)[3],

            1
        )


    def test_similarity(self):

        rng = np.random.default_rng(42)

        x = rng.integers(

            0,

            256,

            (64, 64, 3),

            dtype=np.uint8
        )

        same = similarity(x, x)

        self.assertAlmostEqual(

            same["ssim"],

            1
        )

        self.assertEqual(

            same["nmae"],

            0
        )

        y = np.clip(

            x.astype(np.int16) + 1,

            0,

            255

        ).astype(np.uint8)

        self.assertEqual(

            similarity(x, y)["similarity_flag"],

            "HIGH_SIMILARITY_REVIEW"
        )

        z = rng.integers(

            0,

            256,

            x.shape,

            dtype=np.uint8
        )

        self.assertEqual(

            similarity(x, z)["similarity_flag"],

            "LOW_SIMILARITY_UNCONFIRMED"
        )


    def test_constant(self):

        x = np.zeros(

            (64, 64),

            np.uint8
        )

        self.assertEqual(

            similarity(x, x)["pearson"],

            1
        )

        self.assertEqual(

            similarity(x, x + 1)["pearson"],

            0
        )


    def test_training_stats(self):

        r = [

            self.r("train", 0, "a", 0),

            self.r("test", 0, "b", 0)
        ]

        a = np.stack(

            [

                np.full(

                    (64, 64),

                    51,

                    np.uint8
                ),

                np.full(

                    (64, 64),

                    255,

                    np.uint8
                )
            ]
        )

        result = training_stats(

            r,

            {
                ("train", "images"): a
            },

            1
        )

        self.assertAlmostEqual(

            result["mean"][0],

            0.2
        )


    def test_full_fixture(self):

        with tempfile.TemporaryDirectory() as t:

            root = Path(t)

            p = (

                root

                / "outputs"

                / "Phase09"

                / "fixture"
            )

            p.mkdir(parents=True)

            folder = root / "data" / "fixture"

            folder.mkdir(parents=True)

            archive = folder / "fixture_64.npz"

            x = np.tile(

                np.arange(
                    64,
                    dtype=np.uint8
                ),

                (64, 1)
            )

            y = x + 1

            z = np.flip(

                x,

                axis=1

            ).copy()

            images = {

                "train": np.stack([x, y]),

                "val": np.stack([x]),

                "test": np.stack([z])
            }

            d = {}

            rows = []

            for s, a in images.items():

                d[s + "_images"] = a

                d[s + "_labels"] = np.zeros(

                    (len(a), 1),

                    np.uint8
                )

                for i, img in enumerate(a):

                    h = hashlib.sha256(

                        img.tobytes()

                    ).hexdigest()

                    rows.append(

                        self.r(

                            s,

                            i,

                            h,

                            0

                            if s != "test"

                            else 2**64 - 1
                        )
                    )

            np.savez_compressed(

                archive,

                **d
            )

            md = digest(

                archive,

                "md5"
            )

            manifest = p / "fixture_split_manifest.csv"

            write_csv(

                manifest,

                FIELDS,

                rows
            )

            write_csv(

                p / "02_integrity.csv",

                [

                    "dataset",

                    "status",

                    "md5",

                    "sha256",

                    "manifest_sha256"
                ],

                [

                    dict(

                        dataset="fixture",

                        status="PASS",

                        md5=md,

                        sha256=digest(archive),

                        manifest_sha256=digest(manifest)
                    )
                ]
            )

            write_csv(

                p / "05_near_duplicate_checks.csv",

                [
                    "dataset",

                    "near_pairs"
                ],

                [

                    dict(

                        dataset="fixture",

                        near_pairs=1
                    )
                ]
            )

            with patch(

                __name__ + ".DATA",

                {

                    "fixture": (

                        1,

                        1,

                        (2, 1, 1),

                        md,

                        1
                    )
                }
            ):

                report = run(

                    root,

                    p,

                    False,

                    1
                )

            self.assertEqual(

                report["candidates"],

                1
            )

            self.assertEqual(

                report["exact_exclusions"],

                1
            )

            self.assertEqual(

                report["datasets"][0]["high"],

                1
            )

            # Ensure the original archive is unchanged.

            self.assertEqual(

                digest(archive, "md5"),

                md
            )


    def test_mapped_arrays(self):

        with tempfile.TemporaryDirectory() as t:

            p = Path(t)

            f = p / "fixture.npz"

            d = {}

            for s in SPLITS:

                d[s + "_images"] = np.zeros(

                    (1, 64, 64),

                    np.uint8
                )

                d[s + "_labels"] = np.array(

                    [[0]],

                    np.uint8
                )

            np.savez_compressed(

                f,

                **d
            )

            with mapped_arrays(

                f,

                (
                    1,

                    1,

                    (1, 1, 1),

                    "",

                    0
                ),

                p

            ) as a:

                r = [

                    self.r(

                        s,

                        0,

                        hashlib.sha256(

                            a[s, "images"][0].tobytes()

                        ).hexdigest(),

                        0
                    )

                    for s in SPLITS
                ]

                verify_images(

                    r,

                    a
                )

                r[0]["label"] = 1

                with self.assertRaises(ValueError):

                    verify_images(

                        r,

                        a
                    )


# ============================================================
# 15. COMMAND-LINE EXECUTION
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

        "--phase09-dir",

        type=Path
    )

    p.add_argument(

        "--manifest-only",

        action="store_true"
    )

    p.add_argument(

        "--montage-limit",

        type=int,

        default=48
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

    if a.montage_limit < 0:

        p.error(

            "montage limit must be nonnegative"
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

    run(

        root,

        a.phase09_dir,

        a.manifest_only,

        a.montage_limit
    )
