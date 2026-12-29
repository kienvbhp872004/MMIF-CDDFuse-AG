# -*- coding: utf-8 -*-
"""Z-score theo tung modality cho TAT CA model trong results_v2/_rerun_2026-07.

Bo metric: 8 chi so cua paper CDDFuse Table 5 — EN, SD, SF, MI, SCD, VIF, Qabf, SSIM.

Nguyen tac:
  - Chi doc file JSON MOI NHAT cho moi cap (model, modal).
  - Metric nao thieu o BAT KY model nao thi loai khoi phep tinh cua modality do,
    thay vi thay bang 0 (0 sau z-score bi coi la mot gia tri that rat te).
  - Model khong co du lieu cho mot modality thi khong tham gia z-score cua modality do.

Usage:
    python dev/zscore_rerun.py                 # in bang
    python dev/zscore_rerun.py --clean         # xoa JSON cu, chi giu ban moi nhat
    python dev/zscore_rerun.py --min-images 24 # chi lay model du 24 anh/modal
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'results_v2' / '_rerun_2026-07'
MODALS = ['CT', 'PET', 'SPECT']

# (cot trong JSON, lower_is_better, ten theo paper)
METRICS = [
    ('EN',        False, 'EN'),
    ('VAR',       False, 'SD'),      # cot VAR thuc chat la standard deviation
    ('SF',        False, 'SF'),
    ('MI_mutual', False, 'MI'),      # mutual information that su (KHONG phai cot 'MI')
    ('SCD',       False, 'SCD'),
    ('VIF',       False, 'VIF'),
    ('QG',        False, 'Qabf'),
    ('SSIM',      False, 'SSIM'),
]

TS_RE = re.compile(r'_(\d{8}_\d{6})\.json$')


def collect(clean=False):
    """{model: {modal: (payload, path)}} — chi giu JSON moi nhat moi (model, modal)."""
    data = defaultdict(dict)
    stale = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir():
            continue
        by_modal = defaultdict(list)
        for f in d.glob('*_summary_*.json'):
            m = TS_RE.search(f.name)
            ts = m.group(1) if m else ''
            try:
                payload = json.load(open(f))
            except Exception:
                continue
            modal = payload.get('modal', '').upper()
            if modal in MODALS:
                by_modal[modal].append((ts, f.stat().st_mtime, f, payload))
        for modal, lst in by_modal.items():
            lst.sort(key=lambda x: (x[0], x[1]))
            ts, _, f, payload = lst[-1]
            data[d.name][modal] = (payload, f)
            stale.extend(x[2] for x in lst[:-1])

    if clean and stale:
        for f in stale:
            try:
                os.remove(f)
            except OSError:
                pass
        print(f'[CLEAN] da xoa {len(stale)} file JSON cu\n')
    elif stale:
        print(f'[INFO] co {len(stale)} file JSON cu (chay --clean de xoa)\n')
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', action='store_true')
    ap.add_argument('--min-images', type=int, default=0)
    args = ap.parse_args()

    data = collect(clean=args.clean)

    # loc theo so anh toi thieu
    avail = defaultdict(dict)
    for model, per in data.items():
        for modal, (p, _) in per.items():
            if p.get('n_images', 0) >= args.min_images:
                avail[modal][model] = p

    print(f'{"Model":<24}' + ''.join(f'{m:>9}' for m in MODALS) + '   (n_images)')
    print('-' * 60)
    for model in sorted(data):
        cells = []
        for m in MODALS:
            p = data[model].get(m)
            cells.append(str(p[0].get('n_images', 0)) if p else '-')
        print(f'{model:<24}' + ''.join(f'{c:>9}' for c in cells))

    ztab = defaultdict(dict)
    used_metrics = {}
    for modal in MODALS:
        models = sorted(avail[modal])
        if len(models) < 3:
            print(f'\n[SKIP] {modal}: chi co {len(models)} model')
            continue
        usable = []
        for col, low, disp in METRICS:
            vals = [avail[modal][m].get(col) for m in models]
            if all(v is not None for v in vals):
                usable.append((col, low, disp))
        used_metrics[modal] = [d for _, _, d in usable]
        missing = [d for _, _, d in METRICS if d not in used_metrics[modal]]
        if missing:
            print(f'\n[{modal}] loai metric thieu du lieu: {", ".join(missing)}')

        vecs = {m: [(-avail[modal][m][c] if low else avail[modal][m][c])
                    for c, low, _ in usable] for m in models}
        n = len(usable)
        mean = [np.mean([vecs[m][i] for m in models]) for i in range(n)]
        std = [np.std([vecs[m][i] for m in models]) for i in range(n)]
        for m in models:
            zs = [((vecs[m][i] - mean[i]) / std[i]) if std[i] > 1e-9 else 0.0
                  for i in range(n)]
            ztab[m][modal] = float(np.mean(zs))

    for m in ztab:
        vals = [ztab[m][k] for k in MODALS if k in ztab[m]]
        ztab[m]['AVG'] = float(np.mean(vals)) if vals else float('nan')

    print('\n' + '=' * 72)
    print('  Z-SCORE THEO MODALITY (8 metric paper: EN SD SF MI SCD VIF Qabf SSIM)')
    print('  Cao hon = tot hon. "-" = khong co du lieu cho modality do.')
    print('=' * 72)
    print(f'  {"#":<3}{"Model":<26}{"CT":>9}{"PET":>9}{"SPECT":>9}{"TB":>9}')
    print('  ' + '-' * 65)
    order = sorted(ztab, key=lambda m: -ztab[m]['AVG'])
    for i, m in enumerate(order, 1):
        row = f'  {i:<3}{m:<26}'
        for k in MODALS:
            row += f'{ztab[m][k]:>+9.3f}' if k in ztab[m] else f'{"-":>9}'
        row += f'{ztab[m]["AVG"]:>+9.3f}'
        print(row)

    print('\n  So model tham gia moi modality: ' +
          ', '.join(f'{k}={len(avail[k])}' for k in MODALS))
    out = ROOT / 'zscore_permodal.csv'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        f.write('model,z_CT,z_PET,z_SPECT,z_avg\n')
        for m in order:
            c = [f'{ztab[m][k]:.4f}' if k in ztab[m] else '' for k in MODALS]
            f.write(f'{m},{c[0]},{c[1]},{c[2]},{ztab[m]["AVG"]:.4f}\n')
    print(f'  -> {out}')


if __name__ == '__main__':
    main()
