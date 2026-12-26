"""HCE-F Phase 11C.
Place beside the verified Phase11A script.
Default execution: checkpoint audit.
"""

import argparse
import copy
import hashlib
import importlib.util
import math
import time
import traceback
import zipfile

from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# 1. VERIFIED EXPERIMENTAL REFERENCES
# ============================================================

PILOT = '20261217T143035_594086Z'

SOURCE = (
    '52964398292d2ecfa851d78c1a1b143663'
    '471500bb6acccfe334dd39ff1b9c28'
)

PROTOCOL = (
    '52505d6d59d6b5f3c70c2981dd662eb0'
    'dec8ecef1add1c2a3fc74034bcc57ca8'
)

NORM = (
    'b2d567e1dbc6ecd616b9458dd3af85c3'
    '11174c600e719ddbbc8b6cc38f73f196'
)

PLAN = {
    'pneumoniamnist': ['B2', 'A6', 'B1', 'B4'],
    'organamnist': ['A6', 'B4'],
    'pathmnist': ['A6']
}


# ============================================================
# 2. VALIDATION UTILITY
# ============================================================

def check(ok, msg):

    if not ok:
        raise ValueError(msg)


# ============================================================
# 3. CHECKPOINT DIAGNOSTIC INVESTIGATION
# ============================================================

def probe(folder, label, expected):

    # Restore a fresh model.
    # Original saved weights remain unchanged.

    ck = t.load(
        folder / (label + '.pt'),
        map_location='cpu',
        weights_only=True
    )

    check(
        ck['signature'] == expected,
        'Checkpoint signature mismatch'
    )

    ep = ck['epoch']

    if label == 'last':

        hist = a.readj(folder / 'history.json')

        check(
            stage != 'pilot' or ep == 7,
            'Pilot epoch'
        )

        check(
            hist == ck['history']
            and ep == len(hist),
            'History mismatch'
        )

        target = hist[-1]

        check(
            ck['scheduler']['last_epoch']
            == ep * steps,
            'Scheduler position'
        )

    else:

        target = ck['metrics']

        hist = a.readj(
            folder / 'history.json'
        )

        check(
            ep == max(
                hist,
                key=lambda r: r['auc']
            )['epoch']

            and all(
                hist[ep - 1][key] == val
                for key, val in target.items()
            ),

            'Best checkpoint mismatch'
        )

    beta = float(
        ck.get(
            'beta',
            target.get('beta', 0)
        )
    )

    check(
        beta == float(
            ep > 5 and v in ('A6', 'B4')
        ),
        'Unexpected beta'
    )

    # Reconstruct using the original training engine.

    m = a.make_model(
        pb,
        p10,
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

    if v in ('A6', 'B4'):

        check(
            bool(
                m.bank_ready
                if v == 'A6'
                else m.ready
            ) == (ep >= 5),

            'Bank readiness'
        )

    tag = dict(
        dataset=name,
        variant=v,
        checkpoint=label,
        epoch=ep,
        stage=stage
    )

    train = a.Indexed(ds['train'])
    val = a.Indexed(ds['val'])

    counts = np.bincount(
        [y for _, y in train.records],
        minlength=k
    )

    check(
        counts.min() > 0,
        'Missing training class'
    )

    # ========================================================
    # 4. PROTOTYPE NORMALIZATION AND COVERAGE
    # ========================================================

    if v in ('A6', 'B4') and ep >= 5:

        bank = (
            m.bank
            if v == 'A6'
            else m.prototypes
        )

        norms = bank.norm(dim=1)

        check(
            bank.shape[0] == k

            and t.allclose(
                norms,
                t.ones_like(norms),
                atol=1e-5
            ),

            'Invalid prototypes'
        )

        tag.update(
            bank_norms=norms.tolist(),
            class_counts=counts.tolist()
        )

    # ========================================================
    # 5. VALIDATION PROBABILITY INVESTIGATION
    # ========================================================

    @t.no_grad()
    def evaluate(model, kind, b):

        model.eval()

        check(
            not any(
                q.training
                for q in model.modules()
            ),

            'Evaluation mode'
        )

        ys = []
        ps = []
        zs = []

        for x, y, _ in a.DataLoader(
            val,
            batch_size=batch,
            shuffle=False
        ):

            x = x.to(d)

            if v in ('B1', 'B2'):

                z = model(x)

                zs.append(
                    z.cpu().numpy()
                )

                p = z.softmax(1)

            else:

                p, _ = a.forward(
                    pb,
                    p10,
                    model,
                    v,
                    x,
                    y.to(d),
                    b
                )

            ys.append(y.numpy())
            ps.append(p.cpu().numpy())

        y = np.concatenate(ys)
        p = np.concatenate(ps)

        met = a.metrics(y, p, k)

        pred = p.argmax(1)

        dist = np.bincount(
            pred,
            minlength=k
        )

        info = dict(
            tag,
            condition=kind,
            beta=b,
            predictions=dist.tolist(),
            missing_classes=int(
                (dist == 0).sum()
            ),
            **met
        )

        # Binary-class probability investigation.

        if k == 2:

            for c in range(2):

                info[f'p1_true{c}'] = (
                    np.quantile(
                        p[y == c, 1],
                        [0, .1, .5, .9, 1]
                    ).tolist()
                )

            if zs:

                z = np.concatenate(zs)

                info['margin_quantiles'] = (
                    np.quantile(
                        z[:, 1] - z[:, 0],
                        [0, .5, 1]
                    ).tolist()
                )

                # Retain B2 raw numerical predictions locally.
                # These arrays are excluded from the review ZIP.

                if v == 'B2':

                    np.savez_compressed(

                        folder_out /
                        f'{stage}_{label}_{ep}_{kind}.npz',

                        logits=z,
                        probabilities=p,
                        labels=y
                    )

        scores.append(info)

        return info

    # ========================================================
    # 6. CHECKPOINT PREDICTION EQUIVALENCE
    # ========================================================

    orig = evaluate(
        m,
        'original',
        beta
    )

    for key in (
        'auc',
        'accuracy',
        'balanced_accuracy',
        'macro_f1',
        'macro_ap',
        'nll',
        'ece',
        'brier'
    ):

        check(
            abs(orig[key] - target[key]) < 1e-5,
            'Replay mismatch: ' + key
        )

    check(
        orig['confusion']
        == target['confusion'],

        'Confusion mismatch'
    )

    # ========================================================
    # 7. FIXED-WEIGHT PROTOTYPE COMPARISON
    # ========================================================

    if v in ('A6', 'B4') and ep >= 5:

        evaluate(
            m,
            'toggle_beta',
            1 - beta
        )

    # ========================================================
    # 8. SAMPLER AND SEED VERIFICATION
    # ========================================================

    ids = a.balanced(
        train,
        k,
        batch,
        steps,
        481,
        ep
    )

    other = a.balanced(
        train,
        k,
        batch,
        1,
        482,
        ep
    )

    check(
        ids[0] != other[0],
        'Seed variation failed'
    )

    saved = np.load(
        folder /
        f'epoch_{ep:03d}_train_ids.npy',
        allow_pickle=False
    )

    check(
        np.array_equal(

            saved,

            [
                [
                    train.records[i][0]
                    for i in row
                ]
                for row in ids
            ]
        ),

        'Sampler mismatch'
    )

    x, y, _ = next(
        iter(
            a.DataLoader(
                train,
                batch_sampler=ids[:1]
            )
        )
    )

    x = x.to(d)
    y = y.to(d)

    # ========================================================
    # 9. MOBILENETV3 BATCH NORMALIZATION DIAGNOSIS
    # ========================================================

    if v == 'B2':

        # Disposable copy.
        # Never modify the original checkpoint.

        clone = copy.deepcopy(m).eval()

        bn = [
            q
            for q in clone.modules()
            if isinstance(
                q,
                t.nn.BatchNorm2d
            )
        ]

        check(
            bn,
            'No BatchNorm layers'
        )

        before = [
            q.running_mean.clone()
            for q in bn
        ]

        for q in bn:

            q.reset_running_stats()

            q.momentum = None

            q.train()

        # Re-estimate BN running statistics using
        # the training sampler only.

        with t.no_grad():

            for xx, _, _ in a.DataLoader(
                train,
                batch_sampler=ids
            ):

                clone(
                    xx.to(d)
                )

        shifts = [

            float(
                (
                    q.running_mean - u
                ).norm()
            )

            for q, u in zip(
                bn,
                before
            )
        ]

        bnrows.append(

            dict(
                tag,
                layers=len(bn),
                mean_shift=float(
                    np.mean(shifts)
                ),
                max_shift=max(shifts),
                batches=len(ids)
            )
        )

        evaluate(
            clone,
            'training_bn_refresh',
            0
        )

        # Training/evaluation mode difference.
        # This probe also includes dropout behavior.

        with t.no_grad():

            train_copy = (
                copy.deepcopy(m).train()
            )

            tag['train_eval_delta'] = float(

                (
                    train_copy(x).softmax(1)
                    - m(x).softmax(1)
                ).abs().mean()
            )

    # ========================================================
    # 10. INDIVIDUAL OBJECTIVE GRADIENT ANALYSIS
    # ========================================================

    # A fixed training batch is used.
    # Evaluation mode remains active.
    # No optimizer step is performed.

    params = [
        p
        for p in m.parameters()
        if p.requires_grad
    ]

    def grad(loss):

        g = t.autograd.grad(
            loss,
            params,
            retain_graph=True,
            allow_unused=True
        )

        return t.cat([

            (
                t.zeros_like(p)
                if u is None
                else u
            ).flatten()

            for p, u in zip(
                params,
                g
            )
        ])

    beta_values = (

        [0., 1.]

        if v in ('A6', 'B4')
        and ep >= 5

        else [beta]
    )

    for b in beta_values:

        if v == 'B4':

            m.ready.fill_(bool(b))

        _, loss = a.forward(
            pb,
            p10,
            m,
            v,
            x,
            y,
            b
        )

        terms = {
            'classification': loss
        }

        # Full HCE-F objective decomposition.

        if v == 'A6':

            o = m(
                x,
                beta=b
            )

            p, h, q = o[:3]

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
                            -1, 3, 1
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
                            p - a.F.one_hot(y, k)
                        ) ** 2
                    ).sum(1).mean()
                )
            )

        # Compact matched-objective baseline.

        if v == 'B4':

            m.ready.fill_(bool(b))

            l = p10.objective(
                m(x),
                y
            )

            terms = dict(

                fused=l['fused'],

                head=.3 * l['head'],

                contrast=.2 * l['contrast'],

                brier=.1 * l['brier']
            )

        # Verify decomposition against the original loss.

        t.testing.assert_close(

            sum(terms.values()),

            loss,

            atol=1e-5,

            rtol=1e-5
        )

        g = grad(loss)

        check(
            t.isfinite(g).all()
            and g.norm() > 0,

            'Invalid gradient'
        )

        record = dict(

            tag,

            beta=b,

            total=float(
                loss.detach()
            ),

            grad_norm=float(
                g.norm()
            )
        )

        # Classification-head verification.

        if v in ('B1', 'B2'):

            head = (
                m.fc
                if v == 'B1'
                else m.classifier[-1]
            )

            record['head_grad'] = float(

                t.autograd.grad(

                    loss,

                    head.weight,

                    retain_graph=True

                )[0].norm()
            )

            check(
                record['head_grad'] > 0,
                'Zero classification head gradient'
            )

        # Individual weighted objective terms.

        for key, value in terms.items():

            record[key] = float(
                value.detach()
            )

            record[key + '_grad'] = float(
                grad(value).norm()
            )

        # Gradient change caused by prototype activation.

        if b and v in ('A6', 'B4'):

            record['beta_gradient_change'] = float(
                (g - g0).norm()
            )

        g0 = g

        gradients.append(record)


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    global a, pb, p10, ref, t, np
    global d, name, v, ds, k, ch
    global steps, batch, stage, folder_out
    global scores, gradients, bnrows

    parser = argparse.ArgumentParser()

    parser.add_argument(

        '--root',

        type=Path,

        default=Path(
            __file__
        ).resolve().parent.parent
    )

    options = (
        parser.add_mutually_exclusive_group()
    )

    options.add_argument(
        '--train',
        action='store_true'
    )

    options.add_argument(
        '--self-test',
        action='store_true'
    )

    args = parser.parse_args()

    root = args.root

    code = root / 'Code'

    src = (
        code
        / '11A_Biomedical_Training_Pilot.py'
    )

    # ========================================================
    # 12. ORIGINAL ENGINE SOURCE VERIFICATION
    # ========================================================

    check(

        hashlib.sha256(

            src.read_bytes().replace(
                b'\r\n',
                b'\n'
            )

        ).hexdigest() == SOURCE,

        '11A source mismatch'
    )

    spec = (
        importlib.util.spec_from_file_location(
            'pilot',
            src
        )
    )

    a = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(a)

    t = a.t
    np = a.np

    pb = a.load_module(

        code /
        '10B_Architecture_Protocol_Finalization.py',

        a.H10B,

        'pb'
    )

    p10 = a.load_module(

        code /
        '10_HCEF_Architecture_Implementation.py',

        a.H10,

        'p10'
    )

    ref = pb.load_ref(

        code /
        '07_Validate_Mathematics_verified.py'
    )

    test = args.self_test

    d = t.device(
        'cpu'
        if test
        else 'cuda'
    )

    check(
        test or t.cuda.is_available(),
        'CUDA unavailable'
    )

    a.seed_all(
        481,
        2
    )

    # ========================================================
    # 13. PROJECT OUTPUT STRUCTURE
    # ========================================================

    base = root / 'outputs'

    old = (
        base
        / 'Phase11A'
        / PILOT
    )

    p9 = (
        base
        / 'Phase09B'
        / a.RUN09B
    )

    out = (

        base

        / 'Phase11C'

        / datetime.now(
            timezone.utc
        ).strftime(
            '%Y%m%dT%H%M%S_%fZ'
        )
    )

    out.mkdir(
        parents=True
    )

    print(
        out,
        flush=True
    )

    scores = []
    gradients = []
    bnrows = []
    epochs = []
    errors = []
    times = []

    mode = (

        'synthetic'

        if test

        else (
            'diagnostic20'
            if args.train
            else 'replay'
        )
    )

    cfg = dict(

        seed=481,

        threads=2,

        warmup=5,

        epochs=7,

        mode='synthetic'
    )

    def save():

        reports = [

            ('validation', scores),

            ('gradients', gradients),

            ('batchnorm', bnrows),

            ('epochs', epochs),

            ('errors', errors),

            ('timing', times)
        ]

        for filename, data in reports:

            a.writec(

                out / (filename + '.csv'),

                data
            )

    try:

        # ====================================================
        # 14. PHASE11A AND UPSTREAM EVIDENCE
        # ====================================================

        if not test:

            cfg = a.readj(
                old / '01_run_config.json'
            )

            s = a.readj(
                old / '09_summary.json'
            )

            check(

                s['status'] == 'PILOT_PASS'

                and s['passed_runs'] == 15

                and s['epoch_records'] == 105

                and s['test_scoring_performed']
                is False,

                'Pilot summary'
            )

            check(

                cfg['mode'] == 'BIOMEDICAL_PILOT'

                and cfg['seed'] == 481

                and cfg['epochs'] == 7

                and cfg['warmup'] == 5

                and cfg['source_sha256'] == SOURCE

                and cfg['device'] == 'cuda'

                and cfg['test_scoring_performed']
                is False,

                'Pilot config'
            )

            check(

                a.sha(
                    p9 /
                    '06_training_normalization.json'
                )

                == cfg['normalization_sha256']

                == NORM

                and a.sha(

                    base
                    / 'Phase10B'
                    / a.RUN10B
                    / '12_summary.json'
                )

                == cfg['phase10b_summary_sha256']

                == PROTOCOL,

                'Upstream hashes'
            )

        # Save current execution configuration.

        a.writej(

            out / 'config.json',

            dict(

                mode=mode,

                pilot=PILOT,

                plan=PLAN,

                source=a.sha(
                    Path(__file__)
                ),

                torch=str(
                    t.__version__
                ),

                torchvision=str(
                    a.torchvision.__version__
                ),

                device=(

                    'cpu'

                    if test

                    else t.cuda.get_device_name(d)
                ),

                pilot_config=cfg
            )
        )

        # ====================================================
        # 15. CONTROLLED DATASET LOADING
        # ====================================================

        stages = (

            ['fresh']

            if test

            else (
                ['pilot', 'fresh']
                if args.train
                else ['pilot']
            )
        )

        for stage in stages:

            for name, variants in PLAN.items():

                ch, k = pb.DATA[name][:2]

                sp = p10.SPEC[name]

                if test:

                    ds = p10.synthetic(

                        ch,

                        k,

                        2,

                        481,

                        out,

                        name
                    )

                else:

                    rec, mean, sd = p10.manifest(

                        p9,

                        name,

                        sp
                    )

                    ds = p10.open_data(

                        root
                        / 'data'
                        / name
                        / f'{name}_64.npz',

                        sp,

                        rec,

                        mean,

                        sd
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

                batch = (
                    2 * k
                    if test
                    else 64
                )

                steps = (

                    1

                    if test

                    else math.ceil(
                        len(ds['train']) / batch
                    )
                )

                settings = dict(

                    cfg,

                    batch=batch,

                    steps=steps,

                    manifest_sha256=sp[3],

                    archive_sha256=sp[4]
                )

                if stage == 'fresh':

                    settings.update(

                        epochs=50,

                        mode=mode,

                        diagnostic_stop=20
                    )

                # ============================================
                # 16. MODEL-SPECIFIC DIAGNOSTICS
                # ============================================

                for v in variants:

                    print(
                        stage,
                        name,
                        v,
                        flush=True
                    )

                    folder_out = (

                        out
                        / name
                        / v
                    )

                    folder_out.mkdir(

                        parents=True,

                        exist_ok=True
                    )

                    folder = (

                        old / name / v

                        if stage == 'pilot'

                        else folder_out
                    )

                    signature = dict(

                        settings,

                        dataset=name,

                        variant=v,

                        device=str(d),

                        torch=str(
                            t.__version__
                        ),

                        torchvision=str(
                            a.torchvision.__version__
                        )
                    )

                    if stage == 'pilot':

                        signature.update(

                            torch=cfg['torch'],

                            torchvision=cfg['torchvision']
                        )

                        probe(

                            folder,

                            'last',

                            signature
                        )

                        probe(

                            folder,

                            'best_validation',

                            signature
                        )

                    else:

                        # ====================================
                        # 17. EXTENDED DIAGNOSTIC TRAINING
                        # ====================================

                        for stop in (5, 6, 20):

                            start = time.perf_counter()

                            h, result = a.run(

                                pb,

                                p10,

                                ref,

                                name,

                                v,

                                ds,

                                folder,

                                settings,

                                d,

                                stop
                            )

                            check(

                                len(h) == stop

                                and result['status']
                                == 'PAUSED',

                                'Diagnostic stopping point'
                            )

                            times.append(

                                dict(

                                    dataset=name,

                                    variant=v,

                                    through_epoch=stop,

                                    segment_seconds=(

                                        time.perf_counter()
                                        - start
                                    )
                                )
                            )

                            # Verify the 50-epoch
                            # cosine learning-rate schedule.

                            for row in h:

                                epoch = row['epoch']

                                lr = .0005 * (

                                    1 + math.cos(

                                        math.pi
                                        * epoch
                                        / 50
                                    )
                                )

                                check(

                                    abs(
                                        row['lr'] - lr
                                    ) < 1e-9,

                                    'Learning rate'
                                )

                                bank = (
                                    v in ('A6', 'B4')
                                )

                                check(

                                    row['beta']

                                    == float(
                                        bank and epoch > 5
                                    )

                                    and row[
                                        'prototype_images'
                                    ]

                                    == (

                                        len(ds['train'])

                                        if bank
                                        and epoch >= 5

                                        else 0
                                    ),

                                    'Bank schedule'
                                )

                            # Avoid duplicate history rows
                            # after checkpoint recovery.

                            epochs.extend(

                                h[:5]

                                if stop == 5

                                else h[5:6]

                                if stop == 6

                                else h[6:]
                            )

                            probe(

                                folder,

                                'last',

                                signature
                            )

                            save()

                        probe(

                            folder,

                            'best_validation',

                            signature
                        )

                    save()

                del ds

    except Exception:

        errors.append(

            dict(
                traceback=traceback.format_exc()
            )
        )

        print(
            errors[-1]['traceback']
        )

    finally:

        # ====================================================
        # 18. SUMMARY AND REVIEW PACKAGE
        # ====================================================

        save()

        for row in epochs:

            row['missing_classes'] = int(

                (

                    np.array(
                        row['confusion']
                    ).sum(0) == 0

                ).sum()
            )

        save()

        flags = [

            row

            for row in scores

            if row['missing_classes']

            and row['condition'] == 'original'
        ]

        flags.extend(

            row

            for row in epochs

            if row['missing_classes']

            and row['epoch'] not in (5, 6, 20)
        )

        status = (

            'BLOCKED'

            if errors

            else 'SYNTHETIC_ONLY'

            if test

            else 'REVIEW_REQUIRED'

            if flags

            else 'REVIEW_READY'
        )

        summary = dict(

            status=status,

            mode=mode,

            diagnostic_epochs=len(epochs),

            errors=len(errors),

            missing_class_events=len(flags),

            test_scoring_performed=False,

            full_training_authorized=False,

            patient_independence_verified=False
        )

        a.writej(

            out / 'summary.json',

            summary
        )

        path = (

            out

            / 'Phase11C_Review.zip'
        )

        # Include only compact review reports.
        # Exclude checkpoints, datasets and raw ID arrays.

        with zipfile.ZipFile(

            path,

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

        with zipfile.ZipFile(path) as package:

            check(

                package.testzip() is None,

                'Review ZIP corrupt'
            )

        print(summary)
        print(path)

    return int(bool(errors))


if __name__ == '__main__':

    raise SystemExit(main())