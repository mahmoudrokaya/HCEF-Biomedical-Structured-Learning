"""
Phase 11D
Prototype Geometry, Ensemble Diversity and
Contribution-Oriented Mechanism Investigation.

Validation and gradient probes only.
No optimization, dataset acquisition or test scoring.
"""

import argparse
import hashlib
import importlib.util
import math
import zipfile
import traceback

from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
from collections import defaultdict


# ============================================================
# 1. VERIFIED REFERENCES
# ============================================================

H = (
    '52964398292d2ecfa851d78c1a1b143663'
    '471500bb6acccfe334dd39ff1b9c28'
)

P = (
    '52505d6d59d6b5f3c70c2981dd662eb0'
    'dec8ecef1add1c2a3fc74034bcc57ca8'
)

N = (
    'b2d567e1dbc6ecd616b9458dd3af85c3'
    '11174c600e719ddbbc8b6cc38f73f196'
)

PLAN = {

    'pneumoniamnist': [
        'B2',
        'A6',
        'B1',
        'B4'
    ],

    'organamnist': [
        'A6',
        'B4'
    ],

    'pathmnist': [
        'A6'
    ]
}

GRID = [
    0,
    .25,
    .5,
    1,
    2,
    4,
    8,
    16
]

FILES = [
    'last',
    'best_validation'
]

R = defaultdict(list)


def check(ok, msg):

    if not ok:

        raise ValueError(msg)


# ============================================================
# 2. AUTOMATIC PHASE11C DISCOVERY
# ============================================================

def discover():

    expected = {

        (name, variant, epoch)

        for name, variants in PLAN.items()

        for variant in variants

        for epoch in range(1, 21)
    }

    candidates = sorted(

        (base / 'Phase11C').glob(
            '*/summary.json'
        ),

        reverse=True
    )

    for file in candidates:

        q = file.parent

        try:

            s = a.readj(file)

            if s['mode'] != mode:

                continue

            c = a.readj(
                q / 'config.json'
            )

            pc = c['pilot_config']

            accepted = (

                ['SYNTHETIC_ONLY']

                if synthetic

                else [

                    'REVIEW_READY',

                    'REVIEW_REQUIRED'
                ]
            )

            check(

                s['status'] in accepted

                and s['errors'] == 0

                and s['diagnostic_epochs'] == 140

                and not a.readc(
                    q / 'errors.csv'
                )

                and s['test_scoring_performed']
                is False

                and s['full_training_authorized']
                is False,

                'status'
            )

            check(

                c['mode'] == mode

                and c['plan'] == PLAN

                and c['pilot']
                == '20261217T143035_594086Z'

                and pc['seed'] == 481

                and pc['warmup'] == 5,

                'configuration'
            )

            if not synthetic:

                check(

                    pc['mode']
                    == 'BIOMEDICAL_PILOT'

                    and pc['source_sha256'] == H

                    and pc['phase10b_summary_sha256']
                    == P

                    and pc['normalization_sha256']
                    == N

                    and pc['test_scoring_performed']
                    is False,

                    'provenance'
                )

            rows = a.readc(
                q / 'epochs.csv'
            )

            index = {

                (

                    row['dataset'],

                    row['variant'],

                    int(row['epoch'])

                ): row

                for row in rows
            }

            check(

                len(rows) == 140

                and set(index) == expected,

                'coverage'
            )

            # Verify all original diagnostic runs.

            for name, variants in PLAN.items():

                for variant in variants:

                    folder = (
                        q
                        / name
                        / variant
                    )

                    for checkpoint in FILES:

                        check(

                            (
                                folder
                                / (checkpoint + '.pt')
                            ).stat().st_size > 0,

                            'empty checkpoint'
                        )

                    history = a.readj(

                        folder / 'history.json'
                    )

                    check(

                        len(history) == 20,

                        'history'
                    )

                    for i, record in enumerate(
                        history, 1
                    ):

                        row = index[
                            name, variant, i
                        ]

                        check(

                            record['epoch'] == i

                            and record['dataset']
                            == name

                            and record['variant']
                            == variant

                            and record['seed'] == 481

                            and record['auc']
                            == float(row['auc'])

                            and record['macro_f1']
                            == float(row['macro_f1'])

                            and record['beta']
                            == int(

                                variant in (
                                    'A6',
                                    'B4'
                                )

                                and i > 5
                            ),

                            'history mismatch'
                        )

            return q, c

        except Exception as exc:

            R['skipped'].append(

                dict(

                    run=q.name,

                    reason=str(exc)
                )
            )

    raise ValueError(

        'No complete matching Phase11C execution'
    )


# ============================================================
# 3. NUMERICAL DISTRIBUTION STATISTICS
# ============================================================

def stats(x):

    x = (

        x.detach()

        .double()

        .cpu()

        .numpy()

        .ravel()
    )

    check(

        np.isfinite(x).all(),

        'nonfinite distribution'
    )

    return dict(

        mean=float(x.mean()),

        sd=float(x.std()),

        p05=float(
            np.quantile(x, .05)
        ),

        median=float(
            np.median(x)
        ),

        p95=float(
            np.quantile(x, .95)
        )
    )


# ============================================================
# 4. EXTRACT ORIGINAL ARCHITECTURAL COMPONENTS
# ============================================================

def parts(m, x, v):

    if v == 'A6':

        cache = []

        # Capture learned fusion logits without modifying
        # the established mathematical architecture.

        hook = m.adapt.register_forward_hook(

            lambda module, inputs, output:
            cache.append(output)
        )

        try:

            o = m(
                x,
                beta=1.
            )

        finally:

            hook.remove()

        p, h, q, w, r, js = o

        logits = cache[0]

    else:

        # Compact Phase10 architecture.

        o = m(x)

        p = o['p']

        h = o['heads']

        q = o['z']

        w = o['weights']

        r = (

            q @ m.prototypes.T

            / b10.CFG[
                'prototype_temperature'
            ]

        ).softmax(1)

        js = (

            b10.js(

                h,

                r[:, None, :]

            )

            / math.log(2)
        )

        # B4 has no learned adaptive fusion logits.

        logits = t.zeros_like(js)

    return (

        p,

        h,

        q,

        w,

        r,

        js,

        logits,

        o
    )


# ============================================================
# 5. CONTROLLED FUSION RECONSTRUCTION
# ============================================================

def fuse(h, L, J, b, v):

    if v == 'A6':

        scores = L - b * J

    else:

        scores = b * (1 - J)

    w = scores.softmax(1)

    p = (

        h * w[:, :, None]

    ).sum(1)

    return p, w


# ============================================================
# 6. M14-M15: MULTI-BATCH GRADIENT INVESTIGATION
# ============================================================

def gradients(
    m,
    v,
    tag,
    train,
    k,
    batch
):

    # Identical balanced probe batches across models
    # and checkpoint types for a given dataset.

    ids = a.balanced(

        train,

        k,

        batch,

        args.batches,

        481,

        20
    )

    params = [

        parameter

        for parameter in m.parameters()

        if parameter.requires_grad
    ]

    def vector(loss):

        gradients_list = t.autograd.grad(

            loss,

            params,

            retain_graph=True,

            allow_unused=True
        )

        return t.cat([

            (

                t.zeros_like(parameter)

                if gradient is None

                else gradient

            ).flatten()

            for gradient, parameter in zip(

                gradients_list,

                params
            )
        ])

    loader = a.DataLoader(

        train,

        batch_sampler=ids
    )

    for i, (x, y, _) in enumerate(loader):

        x = x.to(d)

        y = y.to(d)

        p, h, q, w, r, J, L, o = parts(

            m,

            x,

            v
        )

        # ====================================================
        # A6 weighted objective decomposition
        # ====================================================

        if v == 'A6':

            terms = dict(

                fused=(

                    -p.gather(

                        1,

                        y[:, None]

                    )

                    .clamp_min(1e-30)

                    .log()

                    .mean()
                ),

                head=(

                    -.3 * h.gather(

                        2,

                        y[:, None, None].expand(

                            -1,

                            3,

                            1
                        )

                    )

                    .clamp_min(1e-30)

                    .log()

                    .mean()
                ),

                contrast=(

                    .2 * ref.supcon(q, y)
                ),

                brier=(

                    .1 * (

                        (

                            p

                            - a.F.one_hot(
                                y, k
                            )

                        ) ** 2

                    ).sum(1).mean()
                )
            )

            loss = m.objective(

                o,

                y
            )

        # ====================================================
        # B4 matched objective decomposition
        # ====================================================

        else:

            u = b10.objective(

                o,

                y
            )

            terms = dict(

                fused=u['fused'],

                head=.3 * u['head'],

                contrast=.2 * u['contrast'],

                brier=.1 * u['brier']
            )

            loss = (

                u['fused']

                + .3 * u['head']

                + .2 * u['contrast']

                + .1 * u['brier']
            )

        # Verify consistency with the original objective.

        t.testing.assert_close(

            sum(terms.values()),

            loss,

            atol=1e-6,

            rtol=1e-5
        )

        G = {

            key: vector(value)

            for key, value in terms.items()
        }

        total = vector(loss)

        # Prototype guidance disabled using the
        # original implementation.

        _, off = a.forward(

            pb,

            b10,

            m,

            v,

            x,

            y,

            0.
        )

        delta = (

            total - vector(off)

        ).norm()

        check(

            all(

                t.isfinite(g).all()

                for g in [

                    *G.values(),

                    total,

                    delta
                ]
            ),

            'gradient'
        )

        row = dict(

            tag,

            batch=i,

            total_norm=float(
                total.norm()
            ),

            delta_norm=float(delta),

            relative_delta=(

                float(
                    delta / total.norm()
                )

                if total.norm() > 0

                else None
            )
        )

        # Weighted objective magnitudes and norms.

        for key, g in G.items():

            row[key + '_norm'] = float(
                g.norm()
            )

            row[key + '_loss'] = float(
                terms[key].detach()
            )

        # Pairwise gradient alignment.
        # Undefined cosine similarities remain missing.

        for u, vv in combinations(G, 2):

            den = (

                G[u].norm()

                * G[vv].norm()
            )

            row[u + '_' + vv] = (

                float(

                    (G[u] @ G[vv])

                    / den
                )

                if den > 0

                else None
            )

        R['M14_M15_gradients'].append(row)


# ============================================================
# 7. CHECKPOINT RESTORATION
# ============================================================

def probe(
    n,
    v,
    label,
    ds
):

    folder = run / n / v

    path = folder / (label + '.pt')

    ck = t.load(

        path,

        map_location='cpu',

        weights_only=True
    )

    ch, k, _, mh, ah = b10.SPEC[n]

    batch = (
        2 * k
        if synthetic
        else 64
    )

    steps = (

        1

        if synthetic

        else math.ceil(

            len(ds['train']) / batch
        )
    )

    signature = dict(

        cfg['pilot_config'],

        dataset=n,

        variant=v,

        mode=mode,

        epochs=50,

        diagnostic_stop=20,

        batch=batch,

        steps=steps,

        manifest_sha256=mh,

        archive_sha256=ah,

        device=(

            'cpu'

            if synthetic

            else 'cuda'
        ),

        torch=cfg['torch'],

        torchvision=cfg['torchvision']
    )

    check(

        ck['signature'] == signature,

        'checkpoint signature'
    )

    hist = a.readj(

        folder / 'history.json'
    )

    row = (

        hist[-1]

        if label == 'last'

        else max(

            hist,

            key=lambda record:
            record['auc']
        )
    )

    check(

        ck['epoch'] == row['epoch'],

        'checkpoint epoch'
    )

    if label == 'last':

        check(

            ck['history'] == hist,

            'checkpoint history'
        )

    else:

        check(

            ck['beta'] == row['beta']

            and all(

                row[key] == value

                for key, value
                in ck['metrics'].items()
            ),

            'best metrics'
        )

    m = a.make_model(

        pb,

        b10,

        ref,

        v,

        ch,

        k

    ).to(d)

    m.load_state_dict(

        ck['model'],

        strict=True
    )

    m.eval()

    check(

        not any(

            module.training

            for module in m.modules()
        ),

        'eval mode'
    )

    native = (

        1

        if v == 'A6'

        else b10.CFG['fusion_beta']
    )

    tag = dict(

        dataset=n,

        model=v,

        checkpoint=label,

        epoch=row['epoch'],

        native_beta=native
    )

    bank = (

        m.bank

        if v == 'A6'

        else m.prototypes
    )

    ready = bool(

        m.bank_ready

        if v == 'A6'

        else m.ready
    )

    # Synthetic fixtures may have an early best checkpoint.
    # This exception is prohibited for biomedical executions.

    if (

        not ready

        and synthetic

        and row['epoch'] < 5
    ):

        a.refresh(

            pb,

            ref,

            m,

            v,

            a.Indexed(ds['train']),

            k,

            batch,

            d
        )

        tag['bank_origin'] = (
            'synthetic_training_refresh'
        )

    else:

        check(

            ready

            and row['epoch'] >= 5,

            'Missing fitted bank'
        )

        tag['bank_origin'] = 'saved'

    t.testing.assert_close(

        bank.norm(dim=1),

        t.ones(
            k,
            device=d
        ),

        atol=1e-5,

        rtol=1e-5
    )

    B = bank.cpu()

    # ========================================================
    # 8. M01: PROTOTYPE COSINE SIMILARITY MATRIX
    # ========================================================

    for i, cos in enumerate(

        B @ B.T
    ):

        R['M01_geometry'].append(

            dict(

                tag,

                cls=i,

                **{

                    f'cos_{j}': float(z)

                    for j, z in enumerate(cos)
                }
            )
        )

    # ========================================================
    # 9. VALIDATION COMPONENT EXTRACTION
    # ========================================================

    chunks = []

    with t.no_grad():

        for x, y in a.DataLoader(

            ds['val'],

            batch_size=batch,

            shuffle=False
        ):

            result = parts(

                m,

                x.to(d),

                v
            )

            chunks.append(

                [y]

                + [

                    z.cpu()

                    for z in result[:-1]
                ]
            )

    Y, p, h, q, w, r, J, L = [

        t.cat(sequence)

        for sequence in zip(*chunks)
    ]

    y = Y.numpy()

    basep, _ = fuse(

        h,

        L,

        J,

        0,

        v
    )

    reconstructed, weights = fuse(

        h,

        L,

        J,

        native,

        v
    )

    # Verify reconstructed fusion numerically.

    t.testing.assert_close(

        reconstructed,

        p,

        atol=2e-6,

        rtol=1e-5
    )

    t.testing.assert_close(

        weights,

        w,

        atol=2e-6,

        rtol=1e-5
    )

    actual = (

        p

        if row['beta']

        else basep
    )

    met = a.metrics(

        y,

        actual.numpy(),

        k
    )

    # ========================================================
    # 10. CHECKPOINT PREDICTION REPRODUCTION
    # ========================================================

    for key in (

        'accuracy',

        'balanced_accuracy',

        'macro_f1',

        'macro_ap',

        'auc',

        'ece',

        'brier',

        'nll'
    ):

        check(

            abs(

                met[key] - row[key]

            ) < 1e-5,

            'Replay ' + key
        )

    check(

        met['confusion']
        == row['confusion'],

        'Replay confusion'
    )

    replay = dict(

        tag,

        sha256=a.sha(path),

        saved_beta=native * row['beta'],

        params=sum(

            parameter.numel()

            for parameter in m.parameters()

            if parameter.requires_grad
        ),

        **met
    )

    R['replay'].append(replay)

    # ========================================================
    # 11. M02: WITHIN-CLASS EMBEDDING COMPACTNESS
    # ========================================================

    for c in range(k):

        z = q[Y == c]

        sim = z @ B.T

        other_classes = [

            i

            for i in range(k)

            if i != c
        ]

        margin = (

            sim[:, c]

            - sim[
                :, other_classes
            ].max(1).values
        )

        R['M02_compactness'].append(

            dict(

                tag,

                cls=c,

                n=len(z),

                mean_margin=float(
                    margin.mean()
                ),

                centroid_length=float(

                    z.mean(0).norm()
                ),

                **stats(

                    1 - sim[:, c]
                )
            )
        )

    # ========================================================
    # 12. M03-M04: INDIVIDUAL CLASSIFIER PERFORMANCE
    # ========================================================

    components = (

        'prototype',

        'linear',

        'mlp',

        'cosine'
    )

    for key, z in zip(

        components,

        [
            r,
            *h.unbind(1)
        ]
    ):

        R['M03_M04_heads'].append(

            dict(

                tag,

                component=key,

                **a.metrics(

                    y,

                    z.numpy(),

                    k
                )
            )
        )

    # ========================================================
    # 13. M05-M07: ENSEMBLE DIVERSITY
    # ========================================================

    pred = h.argmax(2)

    for i, j in combinations(
        range(3), 2
    ):

        u = pred[:, i]

        vv = pred[:, j]

        eu = (u != Y).float()

        ev = (vv != Y).float()

        corr = (

            float(

                np.corrcoef(

                    eu.numpy(),

                    ev.numpy()

                )[0, 1]
            )

            if eu.std() > 0
            and ev.std() > 0

            else None
        )

        R['M05_M07_pairs'].append(

            dict(

                tag,

                i=i,

                j=j,

                error_correlation=corr,

                disagreement=float(

                    (u != vv).float().mean()
                ),

                double_error=float(

                    (eu * ev).mean()
                ),

                js_bits=float(

                    ref.js(

                        h[:, i],

                        h[:, j]

                    ).mean()
                )
            )
        )

    # ========================================================
    # 14. M08-M09: FUSION LOGITS AND CORRECTIONS
    # ========================================================

    distributions = [

        ('learned', L),

        ('correction', -native * J),

        ('weight', w)
    ]

    for key, z in distributions:

        for i in range(3):

            R['M08_M09_logits'].append(

                dict(

                    tag,

                    term=key,

                    head=i,

                    **stats(z[:, i])
                )
            )

        # Centering removes common additive shifts
        # that cannot affect softmax relative weights.

        R['M08_M09_logits'].append(

            dict(

                tag,

                term=key,

                head='centered_all',

                **stats(

                    z

                    - z.mean(

                        1,

                        keepdim=True
                    )
                )
            )
        )

    # ========================================================
    # 15. M10-M13, M16-M17: CONTROLLED BETA SWEEP
    # ========================================================

    conf = basep.max(1).values

    pred0 = basep.argmax(1)

    for b in GRID:

        z, wt = fuse(

            h,

            L,

            J,

            b,

            v
        )

        entropy = -(

            wt

            * wt.clamp_min(
                1e-30
            ).log()

        ).sum(1)

        tv = (

            .5

            * (z - basep).abs().sum(1)
        )

        pred1 = z.argmax(1)

        R['M10_M13_M17_sweep'].append(

            dict(

                tag,

                beta=b,

                entropy_nats=float(

                    entropy.mean()
                ),

                effective_heads=float(

                    entropy.exp().mean()
                ),

                changed=int(

                    (pred0 != pred1).sum()
                ),

                mean_tv=float(
                    tv.mean()
                ),

                max_tv=float(
                    tv.max()
                ),

                **a.metrics(

                    y,

                    z.numpy(),

                    k
                )
            )
        )

        # Confidence groups are frozen at beta=0
        # to preserve paired sample comparisons.

        groups = [

            (
                'high',

                conf >= .9
            ),

            (
                'uncertain',

                conf < .9
            )
        ]

        for group, mask in groups:

            R['M16_confidence'].append(

                dict(

                    tag,

                    beta=b,

                    group=group,

                    n=int(mask.sum()),

                    changed=int(

                        (

                            (pred0 != pred1)

                            & mask

                        ).sum()
                    ),

                    fixed=int(

                        (

                            (pred0 != Y)

                            & (pred1 == Y)

                            & mask

                        ).sum()
                    ),

                    harmed=int(

                        (

                            (pred0 == Y)

                            & (pred1 != Y)

                            & mask

                        ).sum()
                    ),

                    mean_tv=(

                        float(
                            tv[mask].mean()
                        )

                        if mask.any()

                        else None
                    )
                )
            )

    # ========================================================
    # 16. MULTI-BATCH GRADIENT DIAGNOSTICS
    # ========================================================

    gradients(

        m,

        v,

        tag,

        a.Indexed(ds['train']),

        k,

        batch
    )

    return (

        replay,

        actual.argmax(1),

        Y
    )


# ============================================================
# 17. MAIN EXECUTION
# ============================================================

def main():

    global a, pb, b10, ref, t, np
    global base, args, mode, synthetic
    global run, cfg, d

    parser = argparse.ArgumentParser()

    parser.add_argument(

        '--root',

        type=Path,

        default=Path(
            __file__
        ).resolve().parent.parent
    )

    parser.add_argument(

        '--batches',

        type=int,

        default=8
    )

    parser.add_argument(

        '--fixture',

        action='store_true'
    )

    args = parser.parse_args()

    check(

        args.batches >= 2,

        'Use multiple gradient batches'
    )

    code = args.root / 'Code'

    base = args.root / 'outputs'

    synthetic = args.fixture

    mode = (

        'synthetic'

        if synthetic

        else 'diagnostic20'
    )

    # ========================================================
    # 18. VERIFY ORIGINAL IMPLEMENTATION SOURCES
    # ========================================================

    src = (

        code

        / '11A_Biomedical_Training_Pilot.py'
    )

    check(

        hashlib.sha256(

            src.read_bytes().replace(

                b'\r\n',

                b'\n'
            )

        ).hexdigest() == H,

        '11A hash'
    )

    spec = (

        importlib.util.spec_from_file_location(

            'pilot',

            src
        )
    )

    a = importlib.util.module_from_spec(
        spec
    )

    spec.loader.exec_module(a)

    t = a.t

    np = a.np

    a.seed_all(

        481,

        2
    )

    d = t.device(

        'cpu'

        if synthetic
        or not t.cuda.is_available()

        else 'cuda'
    )

    pb = a.load_module(

        code /
        '10B_Architecture_Protocol_Finalization.py',

        a.H10B,

        'pb'
    )

    b10 = a.load_module(

        code /
        '10_HCEF_Architecture_Implementation.py',

        a.H10,

        'b10'
    )

    ref = pb.load_ref(

        code /
        '07_Validate_Mathematics_verified.py'
    )

    p9 = (

        base

        / 'Phase09B'

        / a.RUN09B
    )

    # ========================================================
    # 19. NEW OUTPUT DIRECTORY
    # ========================================================

    out = (

        base

        / 'Phase11D'

        / datetime.now(

            timezone.utc

        ).strftime(

            '%Y%m%dT%H%M%S_%fZ'
        )
    )

    out.mkdir(
        parents=True
    )

    summary = dict(

        status='BLOCKED',

        mode=mode,

        device=str(d),

        torch=str(t.__version__),

        grid=GRID,

        batches=args.batches,

        script=a.sha(Path(__file__)),

        test_scoring_performed=False,

        training_performed=False,

        full_training_authorized=False
    )

    try:

        run, cfg = discover()

        summary.update(

            phase11c=run.name,

            config=cfg
        )

        print(

            'Selected',

            run,

            flush=True
        )

        if not synthetic:

            check(

                a.sha(

                    base

                    / 'Phase10B'

                    / a.RUN10B

                    / '12_summary.json'

                ) == P

                and a.sha(

                    p9

                    / '06_training_normalization.json'

                ) == N,

                'Upstream provenance'
            )

        # ====================================================
        # 20. DATASET INVESTIGATION
        # ====================================================

        for n, variants in PLAN.items():

            sp = b10.SPEC[n]

            if synthetic:

                ds = b10.synthetic(

                    *sp[:2],

                    2,

                    481,

                    out,

                    n
                )

            else:

                ds = b10.open_data(

                    args.root

                    / 'data'

                    / n

                    / f'{n}_64.npz',

                    sp,

                    *b10.manifest(

                        p9,

                        n,

                        sp
                    )
                )

            check(

                set(ds) == {

                    'train',

                    'val'
                }

                and all(

                    ds[s].split == s

                    for s in ds
                ),

                'Split guard'
            )

            for label in FILES:

                print(

                    n,

                    label,

                    flush=True
                )

                left, x, y = probe(

                    n,

                    'A6',

                    label,

                    ds
                )

                # ============================================
                # 21. M18: A6 VERSUS COMPACT B4
                # ============================================

                if 'B4' in variants:

                    right, z, yy = probe(

                        n,

                        'B4',

                        label,

                        ds
                    )

                    check(

                        t.equal(y, yy),

                        'Validation order'
                    )

                    delta = {

                        key: left[key] - right[key]

                        for key in (

                            'auc',

                            'accuracy',

                            'balanced_accuracy',

                            'macro_f1',

                            'nll',

                            'ece',

                            'brier'
                        )
                    }

                    R[
                        'M18_A6_minus_B4'
                    ].append(

                        dict(

                            dataset=n,

                            checkpoint=label,

                            epoch_A6=left['epoch'],

                            epoch_B4=right['epoch'],

                            params_ratio=(

                                left['params']

                                / right['params']
                            ),

                            A6_only_correct=int(

                                (

                                    (x == y)

                                    & (z != y)

                                ).sum()
                            ),

                            B4_only_correct=int(

                                (

                                    (x != y)

                                    & (z == y)

                                ).sum()
                            ),

                            **delta
                        )
                    )

            del ds

        # ====================================================
        # 22. VERIFY INVESTIGATION COVERAGE
        # ====================================================

        check(

            len(R['replay']) == 10

            and len(
                R['M10_M13_M17_sweep']
            ) == 80

            and len(
                R['M14_M15_gradients']
            ) == 10 * args.batches

            and len(
                R['M18_A6_minus_B4']
            ) == 4,

            'Coverage'
        )

        summary['status'] = (

            'SYNTHETIC_ONLY'

            if synthetic

            else 'MECHANISM_REVIEW_READY'
        )

    except Exception:

        summary['error'] = (
            traceback.format_exc()
        )

        print(
            summary['error']
        )

    # ========================================================
    # 23. SAVE ALL NUMERICAL REPORTS
    # ========================================================

    summary['rows'] = {

        key: len(value)

        for key, value in R.items()
    }

    for key, rows in R.items():

        a.writec(

            out / (key + '.csv'),

            rows
        )

    a.writej(

        out / 'summary.json',

        summary
    )

    # ========================================================
    # 24. GENERATE COMPACT REVIEW PACKAGE
    # ========================================================

    archive = (

        out

        / 'Phase11D_Review.zip'
    )

    with zipfile.ZipFile(

        archive,

        'w',

        zipfile.ZIP_DEFLATED

    ) as package:

        for file in out.iterdir():

            if file.suffix in (

                '.csv',

                '.json'
            ):

                package.write(

                    file,

                    file.name
                )

    with zipfile.ZipFile(
        archive
    ) as package:

        check(

            package.testzip() is None,

            'ZIP CRC'
        )

    print()

    print('=' * 65)

    print('PHASE 11D COMPLETED')

    print('=' * 65)

    print('Status:', summary['status'])

    print('Report counts:', summary['rows'])

    print('Review package:', archive)

    print('=' * 65)

    return int(

        summary['status'] == 'BLOCKED'
    )


if __name__ == '__main__':

    raise SystemExit(main())