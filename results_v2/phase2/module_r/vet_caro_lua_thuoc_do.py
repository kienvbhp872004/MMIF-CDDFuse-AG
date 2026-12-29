"""Vết caro đánh lừa thước đo nào? Thêm vết caro vào một phần tư ảnh rồi chấm lại bằng đúng mã trong thư mục metric/.

    python results_v2/phase2/module_r/vet_caro_lua_thuoc_do.py        (chạy từ thư mục gốc của repo)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import metric as M  # noqa: E402

yy, xx = np.mgrid[0:256, 0:256]
a = (128 + 60 * np.sin(xx / 23.) * np.cos(yy / 31.)).astype(np.uint8)      # hai ảnh nguồn trơn, không có vết nào
b = (120 + 50 * np.cos(xx / 37.)).astype(np.uint8)
f = ((a.astype(int) + b) // 2).astype(np.uint8)                              # ảnh hợp nhất sạch
caro = np.zeros((256, 256), int)
caro[64:192, 64:192] = 40 * (1 - 2 * ((xx + yy) % 2))[64:192, 64:192]        # ±40 mức xám, xen kẽ từng điểm
g = np.clip(f + caro, 0, 255).astype(np.uint8)
for ten, anh in (('ảnh sạch', f), ('có vết caro', g)):
    print(f'{ten:12s} SF {M.spatial_frequency(anh):6.2f} | NABF {M.nabf(a, b, anh):.5f} | Qabf {M.qg_petrovic(a, b, anh):.4f}')
r = [100., 180., 100., 180., 100.]
print('\nHàng điểm ảnh', [int(v) for v in r], 'tại điểm 180 đầu tiên:')
print(f'  Sobel (phải trừ trái): {r[2] - r[0]:.0f}   SF (hai điểm kề nhau): {r[1] - r[0]:.0f}   phần chặn mới (-1, 2, -1)/4: {(-r[0] + 2 * r[1] - r[2]) / 4:.0f}')
