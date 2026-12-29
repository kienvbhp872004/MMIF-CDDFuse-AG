# -*- coding: utf-8 -*-
"""Tinh lai toan bo metric tu anh fused DA LUU trong results_v2/<model>/Fusion/.

Muc dich: `results_v2/all_models_summary.csv` duoc sinh ngay 2026-04-23/24, tuc la
TRUOC khi sua bug PSNR/RMSE (2026-05-20). Ngoai ra thieu SCD va VIF nen khong so
sanh truc tiep duoc voi Table 5 cua paper CDDFuse.

Script nay KHONG chay lai inference — chi doc anh fused co san va tinh lai metric,
nen re va khong phu thuoc code cua tung model SOTA.

Usage:
    python dev/recompute_metrics_from_fused.py                 # tat ca model
    python dev/recompute_metrics_from_fused.py --models MFS-Fusion BSAFusion
"""
import argparse
import csv
import datetime
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import metric as M

MYDATA = (REPO / 'Havard-Medical-Image-Fusion-Datasets-main'
               / 'Havard-Medical-Image-Fusion-Datasets-main' / 'MyDatasets')
RESULTS = REPO / 'results_v2'
OUTROOT = RESULTS / '_rerun_2026-07'

MODAL_DIR = {'CT': 'CT-MRI', 'PET': 'PET-MRI', 'SPECT': 'SPECT-MRI'}

# Giu nguyen schema cua evaluate_cddfuse.py de moi thu trong _rerun_2026-07 dong nhat.
# LUU Y: cot 'MI' o day la mean_intensity (khong phai mutual information).
#        Mutual information nam o cot 'MI_mutual'. Xem PROGRESS_NEXT_PHASE.md.
NOREF = [('EN', M.entropy), ('VAR', M.variance), ('AG', M.average_gradient),
         ('SF', M.spatial_frequency), ('EI', M.edge_intensity)]

REF = [('NCIE', M.ncie), ('MI_mutual', M.mutual_information), ('NABF', M.nabf),
       ('FMI', M.fmi), ('CE', M.cross_entropy), ('SSIM', M.ssim), ('PSNR', M.psnr),
       ('RMSE', M.rmse), ('QG', M.qg_petrovic), ('QM', M.wavelet_qm),
       ('QC', M.piella_qc), ('QS', M.piella_qs), ('QCB', M.chen_blum),
       ('QCV', M.chen_varshney), ('QY', M.yang_ssim), ('QMI', M.mi_normalized),
       ('QSF', M.sf_relative), ('QNCIE', M.ncc_entropy), ('QTE', M.tsallis_entropy),
       ('SCD', M.scd), ('VIF', M.vif)]


def build_index():
    """filename stem -> (modal, mri_path, src_path) tu tap test 24 anh/modality.

    CANH BAO: mot so ten file ton tai o NHIEU modality (vd 21014.png co ca trong
    CT-MRI/test lan SPECT-MRI/test). Thu muc results_v2/<model>/Fusion/ luu phang
    theo ten file nen KHONG phan biet duoc anh nao thuoc modality nao. Nhung stem
    nhap nhang bi LOAI TRU dong nhat cho moi model de so sanh van cong bang.
    """
    per_modal = {}
    for modal, folder in MODAL_DIR.items():
        test = MYDATA / folder / 'test'
        mri_dir, src_dir = test / 'MRI', test / modal
        if not mri_dir.is_dir() or not src_dir.is_dir():
            print(f'  [WARN] thieu {test}')
            continue
        src = {f.stem: f for f in src_dir.iterdir() if f.suffix.lower() == '.png'}
        per_modal[modal] = {f.stem: (modal, f, src[f.stem])
                            for f in mri_dir.iterdir()
                            if f.suffix.lower() == '.png' and f.stem in src}

    seen, ambiguous = set(), set()
    for m in per_modal:
        for stem in per_modal[m]:
            if stem in seen:
                ambiguous.add(stem)
            seen.add(stem)

    idx = {}
    for m, d in per_modal.items():
        for stem, val in d.items():
            if stem not in ambiguous:
                idx[stem] = val

    if ambiguous:
        print(f'  [AMBIGUOUS] loai {len(ambiguous)} stem xuat hien o >1 modality: '
              f'{", ".join(sorted(ambiguous))}')
    counts = {}
    for _, (m, _, _) in idx.items():
        counts[m] = counts.get(m, 0) + 1
    print('  So anh dung duoc: ' + ', '.join(f'{m}={counts.get(m,0)}' for m in MODAL_DIR))
    return idx


def gray(p):
    return np.array(Image.open(str(p)).convert('L'))


def compute(a, b, f):
    out = {}
    for name, fn in NOREF:
        try:
            out[name] = float(fn(f))
        except Exception:
            out[name] = None
    try:
        out['MI'] = float(M.mean_intensity(f))
    except Exception:
        out['MI'] = None
    for name, fn in REF:
        try:
            out[name] = float(fn(a, b, f))
        except Exception:
            out[name] = None
    return out


COMMON_ONLY = True   # dat False de layout per-modality dung du 24 anh/modality


def _collect(name, idx):
    """Tra ve list (modal, fused_path, mri_path, src_path).

    Ho tro 2 layout:
      A) per-modality: <root>/<model>/<modal>/Fusion/*.png  — KHONG nhap nhang,
         dung du 24 anh/modality. La layout cua cac script eval SOTA.
      B) phang:        results_v2/<model>/Fusion/*.png      — nhap nhang o 2 stem,
         phai dung `idx` da loai tru chung.
    Uu tien A neu co.
    """
    items = []
    for root in (OUTROOT, RESULTS):
        base = root / name
        if not base.is_dir():
            continue
        # layout A
        hit_a = False
        for modal, folder in MODAL_DIR.items():
            fu = base / modal / 'Fusion'
            if not fu.is_dir():
                continue
            test = MYDATA / folder / 'test'
            src_dir = test / modal
            for f in fu.iterdir():
                if f.suffix.lower() not in ('.png', '.jpg', '.bmp'):
                    continue
                # Chot ve TAP CHUNG (idx da loai stem nhap nhang) de moi model — du
                # layout per-modality hay phang — deu duoc do tren dung cung 68 anh.
                if COMMON_ONLY and f.stem not in idx:
                    continue
                mri_p, src_p = test / 'MRI' / f'{f.stem}.png', src_dir / f'{f.stem}.png'
                if mri_p.exists() and src_p.exists():
                    items.append((modal, f, mri_p, src_p))
                    hit_a = True
        if hit_a:
            return items, 'per-modality'
        # layout B
        fu = base / 'Fusion'
        if fu.is_dir():
            for f in fu.iterdir():
                if f.suffix.lower() not in ('.png', '.jpg', '.bmp'):
                    continue
                hit = idx.get(f.stem)
                if hit:
                    items.append((hit[0], f, hit[1], hit[2]))
            if items:
                return items, 'phang (loai stem nhap nhang)'
    return [], None


def run_model(name, idx):
    items, layout = _collect(name, idx)
    if not items:
        return None
    per_modal = {m: [] for m in MODAL_DIR}

    for modal, f, mri_p, src_p in items:
        try:
            fused = gray(f)
            a, b = gray(mri_p), gray(src_p)
            if fused.shape != a.shape:
                fused = np.array(Image.open(str(f)).convert('L')
                                 .resize((a.shape[1], a.shape[0]), Image.BICUBIC))
            row = compute(a, b, fused)
            row['image'] = f.name
            per_modal[modal].append(row)
        except Exception as e:
            print(f'    [skip] {f.name}: {e}')

    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    outdir = OUTROOT / name
    done = {}
    for modal, rows in per_modal.items():
        if not rows:
            continue
        keys = [k for k in rows[0] if k != 'image']
        avg = {}
        for k in keys:
            vals = [r[k] for r in rows if r[k] is not None]
            avg[k] = float(np.mean(vals)) if vals else None

        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / 'perimage').mkdir(exist_ok=True)
        with open(outdir / 'perimage' / f'{name}_{modal}_perimage.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['image'] + keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in ['image'] + keys})

        summary = {'model': name, 'modal': modal, 'n_images': len(rows), 'timestamp': ts}
        summary.update(avg)
        with open(outdir / f'{name}_{modal}_summary_{ts}.json', 'w') as fh:
            json.dump(summary, fh, indent=2)

        csv_path = outdir / f'{name}_summary.csv'
        exists = csv_path.exists()
        with open(csv_path, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary.keys()))
            if not exists:
                w.writeheader()
            w.writerow(summary)
        done[modal] = len(rows)
    return done, layout


def main():
    global COMMON_ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', nargs='*', default=None)
    ap.add_argument('--all-24', action='store_true',
                    help='Layout per-modality dung du 24 anh/modality thay vi tap chung 68.')
    args = ap.parse_args()
    if args.all_24:
        COMMON_ONLY = False
        print('  [MODE] per-modality dung du 24/modality (KHONG so sanh duoc voi layout phang)')

    idx = build_index()
    print(f'Index: {len(idx)} cap anh test\n')

    if args.models:
        names = args.models
    else:
        cand = set()
        for d in RESULTS.iterdir():
            if d.is_dir() and not d.name.startswith('_') and (d / 'Fusion').is_dir():
                cand.add(d.name)
        if OUTROOT.is_dir():
            for d in OUTROOT.iterdir():
                if d.is_dir() and any((d / m / 'Fusion').is_dir() for m in MODAL_DIR):
                    cand.add(d.name)
        names = sorted(cand)

    for n in names:
        res = run_model(n, idx)
        if not res:
            print(f'{n:<28} — khong co anh khop, bo qua')
        else:
            counts, layout = res
            tot = sum(counts.values())
            print(f'{n:<28} ' + '  '.join(f'{m}={c}' for m, c in sorted(counts.items()))
                  + f'  [tong={tot}, {layout}]')


if __name__ == '__main__':
    main()
