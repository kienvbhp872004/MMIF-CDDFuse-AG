"""So các cấu hình Module R trên cả đường đánh đổi, không phải tại một λ.

Mỗi cấu hình được chấm ở nhiều λ, cho một đường (SCD, Qabf). Hai đường được so bằng chênh lệch Qabf
trung bình trên khoảng SCD chung (cùng ý với BD-rate trong nén video); VIF tính tương tự.
Đơn vị thống kê là bệnh nhân: lát cắt của cùng một ca không độc lập với nhau.

    python compare.py dev.csv --ref base
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

R2 = Path(__file__).resolve().parents[3] / 'results_v2/phase2'
P8 = ['EN', 'VAR', 'SF', 'MI_mutual', 'SCD', 'VIF', 'QG', 'SSIM']
MODALS = ['CT', 'PET', 'SPECT']


def pool_stats():
    """Trung bình và độ lệch chuẩn của 12 model SOTA, đúng như bảng zscore_8metric."""
    a = pd.read_csv(R2 / 'all_models_rerun.csv')
    z = pd.read_csv(R2 / 'zscore_8metric.csv', comment='#')
    a = a[a.model.isin(z[z.loai != 'bien_the_noi_bo'].model)].groupby('modal')[P8]
    return a.mean(), a.std(ddof=0)


def curve_gap(x, y, x0, y0):
    """Chênh lệch trung bình của y - y0 trên khoảng x chung của hai đường."""
    i, j = np.argsort(x), np.argsort(x0)
    lo, hi = max(x[i][0], x0[j][0]), min(x[i][-1], x0[j][-1])
    if hi - lo < .02:
        return np.nan
    t = np.linspace(lo, hi, 50)
    return float(np.mean(np.interp(t, x[i], y[i]) - np.interp(t, x0[j], y0[j])))


def gaps(df, cfg, ref, metric):
    """Một số cho mỗi nhóm bệnh nhân x loại ảnh."""
    out = {}
    for (m, c), g in df[df.cfg.isin([cfg, ref])].groupby(['modal', 'case']):
        t = g.groupby(['cfg', 'scale'])[['SCD', metric]].mean()
        out[m, c] = curve_gap(*t.loc[cfg].values.T, *t.loc[ref].values.T)
    return pd.Series(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv', nargs='+')
    p.add_argument('--ref', default='base')
    a = p.parse_args()
    df = pd.concat([pd.read_csv(f, dtype={'image': str}) for f in a.csv])
    df['case'] = df.image.str[:-7]
    mu, sd = pool_stats()
    pd.set_option('display.width', 220)

    rows = []
    for (cfg, s), g in df.groupby(['cfg', 'scale']):
        t = g.groupby('modal').mean(numeric_only=True)
        r = {'cfg': cfg, 'scale': s, 'z': float(((t[P8] - mu) / sd).mean(axis=1).mean())}
        for k, n in (('SCD', 'SCD'), ('QG', 'Qabf'), ('VIF', 'VIF'), ('SSIM', 'SSIM'), ('SRC_share', 'share')):
            r.update({f'{n}_{m[:2]}': t.loc[m, k] for m in MODALS})
        r['bone'] = t.loc['CT', 'BONE']
        rows.append(r)
    print(pd.DataFrame(rows).round({'z': 2, 'bone': 0, **{f'share_{m[:2]}': 0 for m in MODALS}}).round(3).to_string(index=False))

    print(f'\nGap to {a.ref!r} at equal SCD, averaged over the shared SCD range; (groups better/groups), Wilcoxon p over patient groups')
    rows = []
    for cfg in [c for c in df.cfg.unique() if c != a.ref]:
        r = {'cfg': cfg}
        for k, n in (('QG', 'Qabf'), ('VIF', 'VIF'), ('SSIM', 'SSIM')):
            d = gaps(df, cfg, a.ref, k)
            for m in MODALS:
                v = d[m].dropna()
                r[f'{n}_{m[:2]}'] = f'{v.mean():+.3f} ({(v > 0).sum()}/{len(v)})' if len(v) else 'no overlap'
            v = d.dropna()
            r[f'{n}_p'] = f'{wilcoxon(v).pvalue:.4f}' if len(v) > 5 else '-'
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == '__main__':
    main()
