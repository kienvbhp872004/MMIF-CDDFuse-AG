"""Đọc kết quả chấm trên bệnh nhân ngoài bộ Harvard theo tiêu chí xác định trước (docs/reports/BAO_CAO_ReSkipFuse.md, mục 5.4). Viết TRƯỚC khi có điểm.

    python outside_report.py CT nhom1.csv nhom2.csv nhom3.csv --cfg refine-clean48 [--images DIR_f0 DIR_f1 DIR_f2 --data DIR]

Mỗi csv là một mô hình (một nhóm train) chấm trên cùng bộ ảnh; dòng 'official' (CDDFuse gốc) chỉ cần có ở csv đầu.
Đơn vị thống kê là bệnh nhân: các lát của một người được lấy trung bình trước.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from compare import P8
from evaluate_module_r import EXTRA, OFFICIAL

SHOW = dict(zip(P8, ['EN', 'SD', 'SF', 'MI', 'SCD', 'VIF', 'Qabf', 'SSIM']))
LOWER = {'NABF', 'QCV', 'CE'}               # đúng chiều đã dùng cho dev và test (QSF giữ chiều của repo, xem 8.18)


def alternation(modal, dirs, data, cfg):
    """Vết caro A của từng lát: CDDFuse gốc và từng mô hình."""
    import torch
    from PIL import Image
    from module_r import _alternation
    rd = lambda p: torch.from_numpy(np.array(Image.open(p).convert('L'), np.float32))[None, None]
    out = {}
    for p in sorted((Path(data) / f'{modal}-MRI/MRI').glob('*.png')):
        m, s = rd(p), rd(Path(data) / f'{modal}-MRI' / modal / p.name)
        out[p.name] = [_alternation(rd(Path(d) / f / modal / p.name), m, s).item() for d, f in [(dirs[0], f'{OFFICIAL}_x0')] + [(d, f'{cfg}_x1') for d in dirs]]
    return pd.DataFrame(out, index=['goc'] + [f'nhom{i + 1}' for i in range(len(dirs))]).T


def main():
    p = argparse.ArgumentParser()
    p.add_argument('modal')
    p.add_argument('csv', nargs='+')
    p.add_argument('--cfg', required=True)
    p.add_argument('--images', nargs='+')
    p.add_argument('--data')
    p.add_argument('--out', help='Optional JSON with every number printed here')
    a = p.parse_args()
    T = [pd.read_csv(f, dtype={'image': str}) for f in a.csv]
    T = [t[t.modal == a.modal] for t in T]
    metrics = P8 + ['NABF', 'QM'] + [k for k in EXTRA if k in T[0]]
    ref = T[0][T[0].cfg == OFFICIAL].set_index('image')[metrics].sort_index()
    ours = [t[t.cfg == a.cfg].set_index('image')[metrics].sort_index() for t in T]
    assert len(ref) and all(o.index.equals(ref.index) and o.index.is_unique for o in ours), 'not the same pictures'
    case = ref.index.str[:-7]
    sign = pd.Series({k: -1. if k in LOWER else 1. for k in metrics})
    better = lambda o: (o.mean() - ref.mean()) * sign > 0
    other = metrics[9:]
    print(f'{a.modal}: {len(ref)} lát của {case.nunique()} người, {len(ours)} mô hình\n')
    pct = lambda o: 100 * (o.mean() / ref.mean() - 1)
    avg = sum(ours) / len(ours)
    d = ((avg - ref) * sign).groupby(case).mean()
    t = pd.DataFrame({'CDDFuse': ref.mean(), 'bản mới': avg.mean(), '%': pct(avg), **{f'% nhóm {i + 1}': pct(o) for i, o in enumerate(ours)},
                      'người hơn': (d > 0).sum(), 'p': [wilcoxon(d[k]).pvalue for k in metrics]})
    t.index = [SHOW.get(k, k) + (' (thấp tốt)' if k in LOWER else '') for k in metrics]
    print(t.to_string(float_format=lambda v: f'{v:.4g}'))
    wins, more = [int(better(o)[P8].sum()) for o in ours], [int(better(o)[other].sum()) for o in ours]
    all8 = int((d[P8] > 0).all(axis=1).sum())
    print(f'\n8 thước đo, từng mô hình: {wins} trên 8 | 12 thước đo không dùng để train: {more} trên {len(other)} | hơn cả 8 cùng lúc: {all8}/{len(d)} người')
    won = [k for k in P8 if better(avg)[k]]
    c1 = min(wins) >= 6 and len(won) >= 6 and all(wilcoxon(d[k]).pvalue < .05 for k in won)
    c2 = min(pct(avg)['EN'], pct(avg)['SSIM']) > -1
    res = dict(modal=a.modal, slices=len(ref), people=int(case.nunique()), wins=wins, other=more, all8=all8, table=t.reset_index().values.tolist(), columns=['metric'] + list(t.columns), pass1=bool(c1), pass2=bool(c2))
    print(f'Luật 1: {"ĐẠT" if c1 else "TRƯỢT" if min(wins) < 6 else "CHƯA ĐỦ Ý NGHĨA"} | EN và SSIM không kém quá 1%: {"đúng" if c2 else "SAI"}')
    if a.images:
        A = alternation(a.modal, a.images, a.data, a.cfg)
        q = 100 * (A.mean() / A['goc'].mean() - 1)
        print('Vết caro A: gốc %.2f, ' % A['goc'].mean() + ', '.join(f'nhóm {i + 1} {A[k].mean():.2f} ({q[k]:+.0f}%)' for i, k in enumerate(A.columns[1:])), '| luật 2 (không quá +5%):', 'ĐẠT' if (q[1:] <= 5).all() else 'TRƯỢT')
        w = (A.iloc[:, 1:].max(axis=1) - A['goc']).sort_values()
        print('lát có A tăng nhiều nhất:', [(i, round(A['goc'][i], 2), round(A.iloc[:, 1:].loc[i].max(), 2)) for i in w.index[::-1][:3]])
        res.update(A=A.mean().tolist(), passA=bool((q[1:] <= 5).all()))
    drop = d[P8].copy()
    drop.columns = [SHOW[k] for k in P8]
    print('người mà bản mới kém ở thước đo nào đó:', {c: [k for k in drop if drop[k][c] <= 0] for c in drop.index[(drop <= 0).any(axis=1)]})
    if a.out:
        json.dump(res, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
