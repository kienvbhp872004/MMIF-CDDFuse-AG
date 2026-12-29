"""Báo cáo cuối: cấu hình đã chốt so với CDDFuse gốc trên cùng ảnh, và so với 12 model SOTA.

    python final_report.py test.csv --cfg refine-xx          (test.csv từ evaluate_module_r.py --split test --extra,
                                                              có cả cấu hình 'official')
    python final_report.py a.csv b.csv --cfg CT=refine-ct48 PET=refine-petmore48 SPECT=refine-clean48      (cấu hình chuyên biệt)

Đơn vị thống kê là bệnh nhân x loại ảnh: các lát của một ca không độc lập. p: Wilcoxon hai phía, hiệu chỉnh Holm trên
8 thước đo của paper. Script viết TRƯỚC khi chấm tập test.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from compare import MODALS, P8, R2, pool_stats
from evaluate_module_r import AMBIGUOUS, EXTRA, OFFICIAL

SHOW = dict(zip(P8, ['EN', 'SD', 'SF', 'MI', 'SCD', 'VIF', 'Qabf', 'SSIM']))
LOWER = {'NABF', 'QCV', 'CE'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', nargs='+')
    p.add_argument('--cfg', nargs='+', required=True, help='One configuration, or one for each pair of images: CT=... PET=... SPECT=...')
    p.add_argument('--skip_ambiguous', action='store_true', help='Leave out 21014 and 28011, whose names exist in both CT and SPECT (68 images, as in the report)')
    p.add_argument('--out', help='Optional CSV for the table')
    a = p.parse_args()
    df = pd.concat([pd.read_csv(f, dtype={'image': str}) for f in a.csv])
    df = df.drop_duplicates(['cfg', 'scale', 'fold', 'seed', 'modal', 'image'])
    if a.skip_ambiguous:
        df = df[~df.image.isin(AMBIGUOUS)]
    pick = dict(c.split('=') for c in a.cfg) if '=' in a.cfg[0] else {m: a.cfg[0] for m in MODALS}
    a.cfg = a.cfg[0] if '=' not in a.cfg[0] else 'ba-bo-trong-so'
    df['case'] = df.image.str[:-7]
    df = df[(df.cfg != OFFICIAL) | (df.scale == 0)]                 # CDDFuse gốc = không cộng ảnh nguồn vào decoder
    key, metrics = ['modal', 'case', 'image'], P8 + ['NABF', 'QM'] + [k for k in EXTRA if k in df]
    ours, ref = (df[i].set_index(key)[metrics].sort_index() for i in ([c == pick[m] for c, m in zip(df.cfg, df.modal)], df.cfg == OFFICIAL))
    assert len(ref) and ours.index.equals(ref.index) and ours.index.is_unique, 'the two configs were not scored on the same images'
    sign = pd.Series({k: -1. if k in LOWER else 1. for k in metrics})

    print(f'{a.cfg}: {len(ours)} images, {len(ours.groupby(["modal", "case"]))} patient groups')
    rows, praw = [], {}
    for k in metrics:
        d = ((ours[k] - ref[k]) * sign[k]).groupby(['modal', 'case']).mean()
        praw[k] = wilcoxon(d).pvalue
        r = {'metric': SHOW.get(k, k) + (' (thấp tốt)' if k in LOWER else ''), 'dùng để train': 'có' if k in P8 or k == 'NABF' else ''}
        for m in MODALS:
            r[m] = f'{ref[k][m].mean():.3f} -> {ours[k][m].mean():.3f} ({100 * (ours[k][m].mean() / ref[k][m].mean() - 1):+.1f}%)'
        r['ô hơn'] = sum(((ours[k][m].mean() - ref[k][m].mean()) * sign[k]) > 0 for m in MODALS)
        r['ca hơn'] = f'{int((d > 0).sum())}/{len(d)}'
        rows.append(r)
    order, prev = sorted(P8, key=praw.get), 0.
    holm = {}
    for i, k in enumerate(order):
        prev = max(prev, min(1., praw[k] * (len(P8) - i)))
        holm[k] = prev
    for r, k in zip(rows, metrics):
        r['p'], r['p Holm'] = f'{praw[k]:.4f}', f'{holm[k]:.4f}' if k in holm else ''
    t = pd.DataFrame(rows)
    pd.set_option('display.width', 250)
    print(t.to_string(index=False))
    n8, other = t['ô hơn'][:8].sum(), t['ô hơn'][9:]
    print(f'\n8 thước đo của paper: hơn CDDFuse ở {n8}/24 ô. Thước đo không dùng để train: {other.sum()}/{3 * len(other)} ô.')

    # xếp hạng chung với 12 model SOTA, đúng cách tính của zscore_8metric.csv (trung bình và độ lệch chuẩn của 12 model đó)
    mu, sd = pool_stats()
    sota = pd.read_csv(R2 / 'all_models_rerun.csv')
    kind = pd.read_csv(R2 / 'zscore_8metric.csv', comment='#').set_index('model').loai
    sota = sota[sota.model.isin(kind[kind != 'bien_the_noi_bo'].index)].set_index(['model', 'modal'])[P8]
    z = lambda v: float(((v.loc[MODALS] - mu.loc[MODALS]) / sd.loc[MODALS]).values.mean())
    mine = ours[P8].groupby('modal').mean()
    board = {m: (z(sota.loc[m]), int((mine.loc[MODALS].values > sota.loc[m].loc[MODALS].values).sum())) for m in sota.index.unique(0)}
    board[a.cfg] = (z(mine), None)
    print('\nz trung bình 8 thước đo x 3 loại ảnh; và số ô (trên 24) mà cấu hình này hơn từng model:')
    for i, (m, (v, w)) in enumerate(sorted(board.items(), key=lambda q: -q[1][0]), 1):
        print(f'{i:3d}. {m:22s} {v:+.2f}' + ('' if w is None else f'   {w}/24'))
    if a.out:
        t.to_csv(a.out, index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
