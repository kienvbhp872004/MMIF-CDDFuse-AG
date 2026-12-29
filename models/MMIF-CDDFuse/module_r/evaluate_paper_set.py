"""Chấm trên đúng 136 cặp ảnh test của bài báo CDDFuse (21 CT, 42 PET, 73 SPECT) để so thẳng với Bảng 5 của bài báo.

Làm đúng như test_MIF.py của tác giả: đọc ảnh xám bằng cv2, kéo giãn min-max, làm tròn GẦN NHẤT (không phải làm tròn xuống),
chấm thẳng ảnh xám (không ghép màu), SSIM của scikit-image với data_range = 2 (giá trị mặc định của bản 0.19.2 tác giả dùng).

    python evaluate_paper_set.py --data DIR --pretrained CDDFuse_MIF.pth --out paper.csv            # CDDFuse gốc, phải ra Bảng 5
    python evaluate_paper_set.py ... --runs DIR --config refine-xx                                  # thêm mô hình đã chốt (chỉ chạy một lần)
    ... --config CT=refine-ct48 PET=refine-petmore48 SPECT=refine-clean48                           # cấu hình chuyên biệt

DIR là thư mục test_img trong repo của tác giả (MRI_CT, MRI_PET, MRI_SPECT).

Tránh trùng bệnh nhân: 21 ảnh CT và 31 ảnh SPECT của bài báo có mặt trong bộ dữ liệu của mình, nên mỗi ảnh chỉ được chấm bằng
mô hình của fold KHÔNG train bệnh nhân đó. Ảnh không trùng ca nào thì lấy trung bình điểm của cả ba fold.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import cv2
import numpy as np
from scipy.ndimage import convolve
from skimage.metrics import structural_similarity

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent)]

NAMES = ['EN', 'SD', 'SF', 'MI', 'SCD', 'VIF', 'Qabf', 'SSIM']
TABLE5 = {'CT': [4.88, 79.17, 38.14, 2.61, 1.41, .61, .68, 1.34], 'PET': [4.23, 70.73, 29.57, 2.03, 1.69, .71, .71, 1.49],
          'SPECT': [3.90, 58.31, 20.87, 2.49, 1.35, .97, .78, 1.48]}


def folds_of(modal, k):
    """Fold được phép chấm ảnh số k. CT 11-20 là ca 16, CT 21-31 là ca 21, SPECT 11-43 là ca 9; SPECT 44-70 rất giống ca 36
    (tương quan 0.92-0.95 theo đúng thứ tự lát) nên cũng coi là ca 36. PET và SPECT 71-83 không khớp lát nào."""
    if modal == 'CT':
        return [0] if k <= 20 else [1]
    if modal == 'SPECT' and k <= 70:
        return [2] if k <= 43 else [1]
    return [0, 1, 2]


# ---------------------------------------------------------------- 8 thước đo, trùng với utils/Evaluator.py của tác giả
def grey(path):
    return np.round(cv2.cvtColor(cv2.imread(str(path)).astype('float32'), cv2.COLOR_BGR2GRAY))


def _mi(f, a):
    h = np.bincount(f.astype(np.int64).ravel() * 256 + a.astype(np.int64).ravel(), minlength=65536).reshape(256, 256) / f.size
    k, e = h > 0, np.outer(h.sum(1), h.sum(0))
    return float((h[k] * np.log(h[k] / e[k])).sum())


def _edge(x):
    kx, ky = np.array([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]), np.array([[1., 2, 1], [0, 0, 0], [-1, -2, -1]])
    a, b = (convolve(x.astype(np.float64), h, mode='constant') for h in (kx, ky))
    return np.sqrt(a * a + b * b), np.where(a == 0, np.pi / 2, np.arctan(b / np.where(a == 0, 1, a)))


def _qabf(f, a, b):
    (gf, af), num, den = _edge(f), 0., 0.
    for g, t in (_edge(a), _edge(b)):
        top = np.maximum(g, gf)
        r = np.where(g == gf, gf, np.minimum(g, gf) / np.where(top == 0, 1, top))
        q = .9994 / (1 + np.exp(-15 * (r - .5))) * .9879 / (1 + np.exp(-22 * (1 - np.abs(t - af) / (np.pi / 2) - .8)))
        num, den = num + (q * g).sum(), den + g.sum()
    return num / den


def _corr(a, b):
    a, b = a.astype(np.float64) - a.mean(dtype=np.float64), b.astype(np.float64) - b.mean(dtype=np.float64)
    return (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum())


def eight(f, a, b):
    """f: ảnh hợp nhất, a: CT/PET/SPECT, b: MRI; float32, số nguyên 0..255."""
    from evaluate_module_r import vif_one
    h, x = np.bincount(f.astype(np.uint8).ravel(), minlength=256) / f.size, f.astype(np.float64)
    return [-(h[h > 0] * np.log2(h[h > 0])).sum(), x.std(), np.sqrt((np.diff(x, axis=1) ** 2).mean() + (np.diff(x, axis=0) ** 2).mean()),
            _mi(f, a) + _mi(f, b), _corr(f - a, b) + _corr(f - b, a), vif_one(a, f) + vif_one(b, f), _qabf(f, a, b),
            structural_similarity(f, a, data_range=2) + structural_similarity(f, b, data_range=2)]


def score(job):
    meta, pa, pb, f = job
    return meta + [float(v) for v in eight(f, grey(pa), grey(pb))]


# ---------------------------------------------------------------- ảnh hợp nhất
def fuse_all(a):
    import torch
    from module_r import SUM, Balanced, CDDFuseR
    from refine import RefineHead
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = CDDFuseR(SUM).to(dev).eval()
    net.load(torch.load(a.pretrained, map_location=dev, weights_only=True))
    heads, label = {}, ''
    if a.config:
        pick = dict(c.split('=') for c in a.config) if '=' in a.config[0] else {m: a.config[0] for m in TABLE5}
        label = a.config[0] if '=' not in a.config[0] else 'ba-bo-trong-so'
        for m, cfg in pick.items():
            for fold in range(3):
                ck = torch.load(Path(a.runs) / f'{cfg}_f{fold}_s0.pth', map_location=dev, weights_only=True)
                assert ck['args']['name'] == cfg and ck['args']['fold'] == fold and ck['args'].get('only') in (None, m)
                heads[m, fold] = RefineHead(**{k: ck['args'][k] for k in ('inputs', 'width', 'start', 'form', 'levels', 'kernel') if k in ck['args']}).to(dev).eval()
                heads[m, fold].load_state_dict(ck['RefineHead'])
    jobs = []
    for m in TABLE5:
        root = Path(a.data) / f'MRI_{m}'
        for p in sorted((root / 'MRI').glob('*.png'), key=lambda q: int(q.stem)):
            pa, k = root / m / p.name, int(p.stem)
            src, mri = (torch.from_numpy(grey(q) / 255)[None, None].float().to(dev) for q in (pa, p))
            with torch.no_grad():
                fb, fd, _ = net.features(src, mri)
                f0 = Balanced.stretch(net.decoder(None, fb, fd)[0].float())
                out = {('CDDFuse', ''): f0}
                for fold in folds_of(m, k) if heads else []:
                    f = Balanced.stretch(heads[m, fold](mri, src, f0.floor() / 255))
                    black = (mri <= 2 / 255) & (src <= 2 / 255)         # nền đen: giữ đúng ảnh CDDFuse, kể cả phần lẻ trước khi làm tròn
                    out[(label, fold)] = torch.where(black, f0, f)
            for (name, fold), f in out.items():
                g = np.floor(f[0, 0].cpu().numpy().astype(np.float64) + .499999999).astype(np.float32)
                jobs.append(([name, fold, m, k], str(pa), str(p), g))
                if a.save_images:
                    d = Path(a.save_images) / f'{name}{"" if fold == "" else f"_f{fold}"}' / m
                    d.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(d / p.name), g.astype(np.uint8))
    return jobs


def table(rows):
    """Trung bình mỗi loại ảnh; ảnh chấm bằng nhiều fold thì lấy trung bình các fold trước."""
    names = list(dict.fromkeys(r[0] for r in rows))
    print(f'{"":26s}' + ' '.join(f'{n:>7s}' for n in NAMES))
    for m, paper in TABLE5.items():
        mean = {}
        for n in names:
            per = {}
            for r in rows:
                if r[0] == n and r[2] == m:
                    per.setdefault(r[3], []).append(r[4:])
            mean[n] = np.mean([np.mean(v, 0) for v in per.values()], 0)
        print(f'{m:5s} {"bài báo, Bảng 5":20s}' + ' '.join(f'{v:7.2f}' for v in paper))
        for n in names:
            print(f'{m:5s} {n + f" (n={len(per)})":20s}' + ' '.join(f'{v:7.3f}' for v in mean[n]))
        gap = np.abs(mean['CDDFuse'] - paper)
        assert (gap < .0101).all(), f'CDDFuse gốc không ra đúng Bảng 5: lệch {gap.round(3)}'
        for n in names[1:]:
            print(f'{m:5s} {"  % hơn CDDFuse":20s}' + ' '.join(f'{v:+7.1f}' for v in 100 * (mean[n] / mean['CDDFuse'] - 1)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--pretrained', required=True)
    p.add_argument('--runs', help='Folder with <config>_f<fold>_s0.pth of the three folds')
    p.add_argument('--config', nargs='+', help='Name of the chosen refinement head, or one for each pair of images: CT=... PET=... SPECT=...')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--save_images')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    jobs = fuse_all(a)
    with Pool(a.workers) as pool:
        rows = pool.map(score, jobs, chunksize=4)
    with open(a.out, 'w', newline='') as fh:
        csv.writer(fh).writerows([['model', 'fold', 'modal', 'image'] + NAMES] + rows)
    table(rows)


if __name__ == '__main__':
    main()
