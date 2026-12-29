"""Đếm số trường hợp (chỉ số x cặp phương thức, tổng 24) mà mỗi phương pháp vượt CDDFuse trên cùng ảnh: Bảng 18 của báo cáo, cột 68 ảnh kiểm thử.

    python results_v2/phase2/dem_truong_hop.py
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
P8 = ['EN', 'VAR', 'SF', 'MI_mutual', 'SCD', 'VIF', 'QG', 'SSIM']


def read(name, column):
    d = pd.read_csv(HERE / name, dtype={'image': str}).rename(columns={column: 'model'})
    return d.assign(image=d.image.str.replace('.png', '', regex=False))


ours = read('module_r/test72_mo_mot_lan.csv', 'cfg')
ref = ours[ours.model == 'official'].set_index(['modal', 'image'])[P8]
every = pd.concat([read('mo_hinh_khac_68_anh.csv', 'model'), read('module_r/mo_hinh_moi_68_anh_test.csv', 'model'),
                   ours[(ours.model == 'refine-clean48') & ~ours.image.isin(['21014', '28011'])].assign(model='ReSkipFuse')])
rows = []
for name, d in every.groupby('model'):
    d = d.set_index(['modal', 'image'])[P8]
    r = ref.loc[d.index]
    win = d.groupby('modal').mean() > r.groupby('modal').mean()
    rows.append({'Phương pháp': name, 'Vượt CDDFuse (/24)': int(win.values.sum()), **win.sum(axis=1).to_dict(), 'Số ảnh': len(d)})
print(pd.DataFrame(rows).sort_values('Vượt CDDFuse (/24)', ascending=False).to_string(index=False))
