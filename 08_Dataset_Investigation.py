
import argparse
import csv
import json
import hashlib
import tempfile
import unittest

from pathlib import Path
from datetime import datetime, timezone
from urllib.request import (
    Request,
    build_opener,
    HTTPRedirectHandler
)


# ============================================================
# PHASE 08
# BIOMEDICAL DATASET INVESTIGATION
# Contribution-Oriented Dataset Selection
# ============================================================

ROOT = Path(
    r"D:\48\481\New Papers\HCEF\Final_Paper"
    r"\Biomedical\Experiments"
)

DATE = "2026-12-17"

MED = "https://medmnist.com/"
ZEN = "https://zenodo.org/records/10519652"
API = "https://zenodo.org/api/records/10519652"

INFO = (
    "https://github.com/MedMNIST/MedMNIST/"
    "blob/main/medmnist/info.py"
)

PAPER = "https://doi.org/10.1038/s41597-022-01721-8"

ISIC = "https://challenge.isic-archive.com/data/"

BREAK = (
    "https://web.inf.ufpr.br/vri/databases/"
    "breast-cancer-histopathological-database-breakhis/"
)

SI = (
    "https://www.mdpi.com/journal/bioengineering/"
    "special_issues/9F9WM6TX5C"
)

SI2 = (
    "https://www.mdpi.com/journal/bioengineering/"
    "special_issues/1x6253mzxg"
)


# ============================================================
# 1. CONTRIBUTION-ORIENTED EVALUATION CRITERIA
# ============================================================

CRITERIA = [
    "tensor",
    "contrastive",
    "ensemble",
    "calibration",
    "biomedical",
    "split_integrity",
    "feasibility"
]

WEIGHTS = [18, 16, 14, 12, 10, 18, 12]

BY = "CC BY 4.0"
NC = "CC BY-NC 4.0"


# ============================================================
# 2. DATASET METADATA
#
# Fields:
# Name, modality, classes, train, validation, test,
# channels, license, suitability ratings, selection role,
# leakage and methodological concerns.
# ============================================================

DATA = [

    (
        "PathMNIST",
        "Colorectal histology",
        9,
        89996, 10004, 7180,
        3,
        BY,
        [5, 5, 5, 4, 5, 4, 3],
        "PRIMARY",
        "Test from different clinical center; "
        "train/validation patient independence not verified."
    ),

    (
        "OrganAMNIST",
        "Axial CT organ crops",
        11,
        34561, 6491, 17778,
        1,
        BY,
        [4, 5, 4, 4, 5, 4, 4],
        "PRIMARY",
        "Official scan partition 115/16/70; "
        "independent group audit unavailable in NPZ."
    ),

    (
        "PneumoniaMNIST",
        "Pediatric chest radiography",
        2,
        4708, 524, 624,
        1,
        BY,
        [4, 3, 4, 4, 5, 2, 5],
        "PRIMARY",
        "Official source split; patient IDs not available "
        "in standard NPZ."
    ),

    (
        "BloodMNIST",
        "Blood cell microscopy",
        8,
        11959, 1712, 3421,
        3,
        BY,
        [5, 5, 4, 4, 4, 1, 5],
        "RESERVE",
        "Donor independence not established; "
        "normal cell types, not diagnosis."
    ),

    (
        "DermaMNIST",
        "Dermoscopy",
        7,
        7007, 1003, 2005,
        3,
        NC,
        [5, 4, 4, 4, 5, 1, 5],
        "RESERVE",
        "Image split, repeated lesions possible; "
        "HAM10000 overlaps ISIC 2019."
    ),

    (
        "BreastMNIST",
        "Breast ultrasound",
        2,
        546, 78, 156,
        1,
        BY,
        [4, 2, 3, 2, 5, 1, 5],
        "RESERVE",
        "Small evaluation sample; "
        "patient independence unknown."
    ),

    (
        "ISIC 2019",
        "Dermoscopy",
        8,
        25331, None, 8238,
        3,
        NC,
        [5, 5, 5, 5, 5, 3, 1],
        "DEFER",
        "HAM10000 overlap with DermaMNIST; "
        "group lesions and account for unknown test class."
    ),

    (
        "BreakHis",
        "Breast histology",
        2,
        None, None, None,
        3,
        "Non-commercial research; cite source",
        [5, 4, 5, 4, 5, 5, 2],
        "CONDITIONAL_EXTENSION",
        "82 patients; 7909 images from class totals; "
        "provider introduction conflicts; group all "
        "magnifications by patient."
    )
]


# ============================================================
# 3. ARCHIVE SIZES
# Rounded decimal MB at resolutions 28, 64, 128 and 224.
# ============================================================

SIZES = {

    "PathMNIST":
        [205.6, 1100, 4300, 12600],

    "OrganAMNIST":
        [38.2, 200.4, 707.9, 1800],

    "PneumoniaMNIST":
        [4.2, 20.6, 75.5, 214.4],

    "BloodMNIST":
        [35.5, 156.3, 569.1, 1500],

    "DermaMNIST":
        [19.7, 100.1, 372.6, 1100],

    "BreastMNIST":
        [0.5596, 2.8, 11, 30.9]
}


# Official 64-pixel archive checksums.

MD5 = dict(zip(SIZES, [

    "55aa9c1e0525abe5a6b9d8343a507616",
    "2dcccc29b88e6da5a01161ef20cda288",
    "8f4eceb4ccffa70c672198ea285246c6",
    "2b94928a2ae4916078ca51e05b6b800b",
    "b70a2f5635c6199aeaa28c31d7202e1f",
    "742edef2a1fd1524b2efff4bd7ba9364"

]))


# ============================================================
# 4. OFFICIAL SOURCES
# ============================================================

SOURCES = [

    ("MedMNIST project", MED),

    ("Dataset paper", PAPER),

    ("Official metadata", INFO),

    ("MedMNIST+ release", ZEN),

    ("Zenodo API", API),

    ("ISIC Challenge", ISIC),

    ("BreakHis", BREAK),

    (
        "BreakHis paper",
        "https://doi.org/10.1109/TBME.2015.2496264"
    ),

    (
        "Invitation URL (confirm title)",
        SI
    ),

    (
        "Title-matching issue (different editors)",
        SI2
    )
]


# Only these metadata URLs may be accessed.
# Dataset archive URLs are deliberately excluded.

ALLOWED = {
    MED,
    API,
    ISIC,
    BREAK,
    SI,
    SI2
}


# ============================================================
# 5. REQUIRED OUTPUT REPORTS
# ============================================================

NAMES = [

    "01_dataset_inventory.csv",

    "02_official_source_verification.csv",

    "03_contribution_oriented_ranking.csv",

    "04_contribution_coverage_matrix.csv",

    "05_split_leakage_risk.csv",

    "06_resource_requirements.csv",

    "07_dataset_selection.csv",

    "08_experimental_protocol.md",

    "09_summary.json"
]


# ============================================================
# 6. SAFE METADATA ACQUISITION
#
# No image archives.
# No redirects.
# Maximum metadata response: 2 MB.
# ============================================================

class NoRedirect(HTTPRedirectHandler):

    def redirect_request(self, *args, **kwargs):

        raise ValueError("Redirect blocked")


def fetch(url, timeout=8):

    if url not in ALLOWED:

        raise ValueError(
            "Only approved metadata URLs allowed"
        )

    req = Request(
        url,
        headers={
            "User-Agent": "HCEF-Phase08 metadata only",
            "Accept": (
                "application/json"
                if url == API
                else "text/html"
            )
        }
    )

    with build_opener(NoRedirect()).open(
        req,
        timeout=timeout
    ) as r:

        expected_type = (
            "application/json"
            if url == API
            else "text/html"
        )

        if (
            r.headers.get_content_type()
            != expected_type
        ):

            raise ValueError(
                "Unexpected response type"
            )

        b = r.read(2097153)

        if len(b) > 2097152:

            raise ValueError(
                "Metadata size limit exceeded"
            )

        return b


# ============================================================
# 7. SOURCE VERIFICATION
# ============================================================

def sources(online, timeout):

    rows = []
    files = {}

    for name, url in SOURCES:

        row = dict(
            source=name,
            url=url,
            snapshot_date=DATE,
            status="SNAPSHOT_ONLY",
            detail="",
            sha256=""
        )

        if online and url in ALLOWED:

            try:

                b = fetch(url, timeout)

                row.update(

                    status="REACHABLE_METADATA_ONLY",

                    sha256=hashlib.sha256(
                        b
                    ).hexdigest()
                )

                if url == API:

                    j = json.loads(b)

                    if str(j.get("id")) != "10519652":

                        raise ValueError(
                            "Unexpected record"
                        )

                    files = {

                        f["key"]: f

                        for f in j.get("files", [])

                        if isinstance(
                            f.get("size"),
                            int
                        )

                        and f["size"] > 0
                    }

                    if not files:

                        raise ValueError(
                            "Empty file metadata"
                        )

                    row.update(

                        status="FILE_METADATA_PARSED",

                        detail=str(len(files))
                    )

            except Exception as e:

                row.update(

                    status="CHECK_FAILED",

                    detail=str(e)
                )

        rows.append(row)

    return rows, files


# ============================================================
# 8. CONTRIBUTION-ORIENTED RANKING
# ============================================================

def score(d, w=WEIGHTS):

    return round(

        sum(
            a * b / 5
            for a, b in zip(d[8], w)
        ),

        2
    )


def ranked(w=WEIGHTS):

    return sorted(

        DATA,

        key=lambda d: (
            -score(d, w),
            d[0]
        )
    )


# ============================================================
# 9. REPORT WRITER
# ============================================================

def write(path, payload):

    with path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as f:

        if isinstance(payload, str):

            f.write(payload)

        else:

            fields = list(

                dict.fromkeys(

                    k

                    for r in payload

                    for k in r
                )
            )

            writer = csv.DictWriter(

                f,

                fieldnames=fields
            )

            writer.writeheader()

            writer.writerows(payload)


# ============================================================
# 10. CONTRIBUTION-ORIENTED EXPERIMENTAL PROTOCOL
# ============================================================

PROTOCOL = """# Phase 08 proposed experimental protocol

No archive downloads or training.

Primary datasets:
- PathMNIST
- OrganAMNIST
- PneumoniaMNIST

Conditional:
- BreakHis after patient-group verification and approval.

## Phase 09 prerequisites

Verify archive checksums, licenses, counts, group IDs
and exact/near duplicates.

Freeze original partitions and train-only preprocessing.

Do not claim patient independence when IDs are unavailable.

DermaMNIST and ISIC 2019 share HAM10000 source material.

## Resolution policy

28px: implementation smoke tests.

Native 64px: primary experiments.

128px: matched resolution study, if justified.

## Experimental design

E1: Dense vs mode-wise tensor residual with matched
representation widths.

E2: Mean vs bilinear descriptor.

E3: CE vs supervised contrastive objective, using
matched training budgets.

E4: Linear, MLP and cosine heads vs static/uniform
probability ensembles and prototype-JS fusion.

E5: Ablate fused NLL, head NLL, SupCon and Brier.
Use training-only prior-epoch prototypes.

E6: Validation-only hyperparameter sensitivity.

E7: Accuracy, balanced accuracy, macro F1,
macro ROC-AUC (binary AUC for binary tasks),
NLL, Brier, ECE and reliability diagrams.

E8: Prespecified corruption, resolution and
conditional magnification robustness.

E9: Parameters, memory, throughput, runtime
and hardware.

## Statistical protocol

Use seeds 42, 123 and 2026.

Use group-aware paired inference where valid IDs exist.

Otherwise, report descriptive benchmark metrics
without patient-level inference.

No segmentation or clinical deployment claims.

Confirm the Special Issue invitation title and URL
with the editorial office.
"""


# ============================================================
# 11. MAIN REPORT GENERATION
# ============================================================

def generate(root, online=False, timeout=8):

    root = Path(root)

    if not root.is_dir():

        raise FileNotFoundError(root)

    out = root / "outputs" / "Phase08"

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    src, files = sources(
        online,
        timeout
    )

    inv = []
    ranking = []
    coverage = []
    risk = []
    resources = []
    selection = []


    # --------------------------------------------------------
    # Ranking sensitivity
    # --------------------------------------------------------

    sensitivity_weights = {

        "balanced":
            [100 / 7] * 7,

        "integrity":
            [15, 12, 10, 12, 10, 30, 11],

        "efficiency":
            [14, 12, 10, 10, 10, 14, 30]
    }

    sensitivity = {

        key: {

            d[0]: i

            for i, d in enumerate(
                ranked(weights),
                1
            )

        }

        for key, weights
        in sensitivity_weights.items()
    }


    # --------------------------------------------------------
    # Dataset-level investigation
    # --------------------------------------------------------

    for i, d in enumerate(ranked(), 1):

        (
            n, m, k,
            tr, va, te,
            ch, lic, rs,
            role, warning
        ) = d

        total = (

            7909

            if n == "BreakHis"

            else sum(
                x or 0
                for x in (tr, va, te)
            )
        )

        source = (

            MED

            if n in SIZES

            else ISIC

            if n == "ISIC 2019"

            else BREAK
        )


        # Report 01: Dataset inventory

        inv.append(

            dict(

                dataset=n,
                modality=m,
                classes=k,
                train=tr,
                val=va,
                test=te,
                total=total,
                channels=ch,
                license=lic,
                source=source,

                patients=(
                    82
                    if n == "BreakHis"
                    else "UNKNOWN"
                ),

                note=(

                    "8 subtypes optional"

                    if n == "BreakHis"

                    else "unknown test class also"

                    if n == "ISIC 2019"

                    else ""
                )
            )
        )


        # Report 03: Contribution-oriented ranking

        ranking.append(

            dict(

                rank=i,

                dataset=n,

                weighted_score=score(d),

                **dict(zip(CRITERIA, rs)),

                **{

                    a + "_rank": v[n]

                    for a, v in sensitivity.items()
                },

                role=role
            )
        )


        # Report 04: Contribution coverage

        coverage.append(

            dict(

                dataset=n,

                tensor_residual=rs[0],

                bilinear=rs[0],

                supcon=rs[1],

                heterogeneous_heads=rs[2],

                prototype_JS=rs[2],

                Brier=rs[3],

                relevance=rs[4],

                note=(
                    "Planning judgments; shared scores "
                    "not independent evidence"
                )
            )
        )


        # Report 05: Leakage and independence

        risk.append(

            dict(

                dataset=n,

                risk=warning,

                control=(
                    "Group audit if IDs available; "
                    "freeze split; audit duplicates; "
                    "train-only fitting"
                ),

                independence=(
                    "NOT independently verified"
                ),

                source=source
            )
        )


        # Report 07: Dataset selection

        selection.append(

            dict(

                dataset=n,

                role=role,

                proposed_size=(
                    64
                    if n in SIZES
                    else 128
                ),

                approval="PENDING",

                downloaded=False,

                source=source,

                future_directory=str(

                    root / "data" /

                    n.lower().replace(" ", "_")
                )
            )
        )


        # Report 06: Computational resources

        if n in SIZES:

            for size, mb in zip(

                [28, 64, 128, 224],

                SIZES[n]
            ):

                key = (

                    n.lower()

                    + (
                        ""
                        if size == 28
                        else "_" + str(size)
                    )

                    + ".npz"
                )

                f = files.get(key, {})

                resources.append(

                    dict(

                        dataset=n,

                        size=size,

                        archive=key,

                        archive_MB=(

                            round(
                                f["size"] / 1e6,
                                3
                            )

                            if f

                            else mb
                        ),

                        evidence=(

                            "API exact bytes"

                            if f

                            else "Rounded official snapshot"
                        ),

                        checksum=f.get(

                            "checksum",

                            "md5:" + MD5[n]

                            if size == 64

                            else ""
                        ),

                        decoded_uint8_MB=round(

                            total * ch * size**2 / 1e6,

                            2
                        ),

                        decoded_float32_MB=round(

                            total * ch * size**2 * 4 / 1e6,

                            2
                        ),

                        source=ZEN,

                        downloaded=False
                    )
                )

        else:

            resources.append(

                dict(

                    dataset=n,

                    size=128,

                    archive="Native image collection",

                    archive_MB=(

                        12700

                        if n == "ISIC 2019"

                        else None
                    ),

                    evidence=(

                        "Rounded official train+test JPEG sizes"

                        if n == "ISIC 2019"

                        else "UNKNOWN"
                    ),

                    checksum="",

                    decoded_uint8_MB=round(

                        total * ch * 128**2 / 1e6,

                        2
                    ),

                    decoded_float32_MB=round(

                        total * ch * 128**2 * 4 / 1e6,

                        2
                    ),

                    source=source,

                    downloaded=False
                )
            )


    # --------------------------------------------------------
    # Report 09: Investigation summary
    # --------------------------------------------------------

    primary = [

        d[0]

        for d in ranked()

        if d[9] == "PRIMARY"
    ]

    summary = dict(

        phase="08",

        snapshot_date=DATE,

        generated_utc=datetime.now(
            timezone.utc
        ).isoformat(),

        datasets=len(DATA),

        primary=primary,

        conditional=["BreakHis"],

        weights=dict(

            zip(
                CRITERIA,
                WEIGHTS
            )
        ),

        ranking=ranking,

        approval_status="PENDING",

        downloaded_dataset_archives=0,

        training_runs=0,

        primary_64_archive_MB_approx=round(

            sum(

                r["archive_MB"]

                for r in resources

                if r["dataset"] in primary

                and r["size"] == 64
            ),

            2
        ),

        source_checks={

            r["source"]: r["status"]

            for r in src
        },

        reports=NAMES,

        limitations=[

            "Scores are subjective, not results",

            "No images inspected",

            "Patient independence not independently verified",

            "Confirm different Special Issue title/URL with editor"
        ]
    )


    # --------------------------------------------------------
    # Write all nine reports
    # --------------------------------------------------------

    payloads = [

        inv,

        src,

        ranking,

        coverage,

        risk,

        resources,

        selection,

        PROTOCOL,

        json.dumps(
            summary,
            indent=2
        )
    ]

    for name, payload in zip(

        NAMES,
        payloads
    ):

        write(
            out / name,
            payload
        )


    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print("=" * 65)

    print("PHASE 08: BIOMEDICAL DATASET INVESTIGATION")

    print("=" * 65)

    print(
        "Candidates:",
        len(DATA)
    )

    print(
        "Reports:",
        len(NAMES)
    )

    print(
        "Primary datasets:",
        ", ".join(primary)
    )

    print(
        "Conditional dataset:",
        "BreakHis"
    )

    print("\nDataset ranking:")

    for row in ranking:

        print(

            f"{row['rank']:2d}. "

            f"{row['dataset']:20s} "

            f"{row['weighted_score']:6.2f} "

            f"{row['role']}"
        )

    print(
        "\nEstimated primary 64px storage:",
        summary["primary_64_archive_MB_approx"],
        "MB"
    )

    print(
        "\nOutput:",
        out
    )

    print(
        "No dataset archives downloaded."
    )

    print(
        "Dataset acquisition requires approval."
    )

    return summary


# ============================================================
# 12. AUTOMATED VALIDATION TESTS
# ============================================================

class Tests(unittest.TestCase):

    def test_weights(self):

        self.assertEqual(
            sum(WEIGHTS),
            100
        )

    def test_count(self):

        self.assertEqual(

            len(
                {d[0] for d in DATA}
            ),

            8
        )

    def test_rank(self):

        self.assertEqual(

            ranked()[0][0],

            "PathMNIST"
        )

    def test_score(self):

        self.assertEqual(

            score(ranked()[0]),

            89.2
        )

    def test_primary(self):

        self.assertEqual(

            sum(
                d[9] == "PRIMARY"
                for d in DATA
            ),

            3
        )

    def test_archive_block(self):

        with self.assertRaises(ValueError):

            fetch(

                ZEN +

                "/files/pathmnist.npz"
            )

    def test_reports(self):

        with tempfile.TemporaryDirectory() as t:

            s = generate(Path(t))

            out = (

                Path(t)

                / "outputs"

                / "Phase08"
            )

            self.assertEqual(

                len(list(out.iterdir())),

                9
            )

            self.assertEqual(

                s["downloaded_dataset_archives"],

                0
            )

            self.assertFalse(

                (Path(t) / "data").exists()
            )


# ============================================================
# 13. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    ap = argparse.ArgumentParser(

        description=(
            "Phase 08 - Biomedical Dataset Investigation"
        )
    )

    ap.add_argument(
        "--root",
        type=Path
    )

    ap.add_argument(
        "--online",
        action="store_true"
    )

    ap.add_argument(
        "--timeout",
        type=int,
        default=8
    )

    ap.add_argument(
        "--self-test",
        action="store_true"
    )

    a = ap.parse_args()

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

    if not 1 <= a.timeout <= 30:

        ap.error(

            "timeout must be 1-30 seconds"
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

    generate(

        root,

        a.online,

        a.timeout
    )
