"""Chấm Module R theo đúng giao thức results_v2/phase2 (min-max -> uint8; PET/SPECT ghép CbCr nguồn -> RGB -> L).

--split chọn ảnh nào của mỗi fold:
    train : lát cắt train của các ca ĐƯỢC train   -> chỉ dùng để chọn hệ số λ
    dev   : lát cắt train của các ca ĐỂ RIÊNG     -> dùng để so các thiết kế
    test  : ảnh trong 72 ảnh test của các ca ĐỂ RIÊNG -> chỉ chấm một lần, khi thiết kế đã chốt
    ngoai : ảnh từ bệnh viện khác trong thư mục --data (cùng cách xếp như data/test_split) -> mọi fold chấm cùng ảnh

    python evaluate_module_r.py --runs DIR --configs base dirlow --folds 0 --split dev --scales 1 1.5 2 --out dev.csv
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
from PIL import Image
from scipy.ndimage import correlate1d

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO), str(Path(__file__).resolve().parent)]
TRAIN = REPO / 'Havard-Medical-Image-Fusion-Datasets-main/Havard-Medical-Image-Fusion-Datasets-main/MyDatasets'
TEST = REPO / 'data/test_split'
AMBIGUOUS = {'21014.png', '28011.png'}      # trùng tên giữa CT và SPECT, bảng phase2 cũng bỏ 4 ảnh này
OFFICIAL = 'official'                       # tên dành cho CDDFuse_MIF.pth, không train
# thước đo của repo mà loss 'bal' KHÔNG dùng tới (--extra); QCV và CE càng thấp càng tốt
EXTRA = dict(FMI='fmi', QCB='chen_blum', QS='piella_qs', QC='piella_qc', QY='yang_ssim', QSF='sf_relative', QNCIE='ncc_entropy',
             QTE='tsallis_entropy', PSNR='psnr', QCV='chen_varshney', CE='cross_entropy')


# ---------------------------------------------------------------- metrics
def _filt(x, g):
    k = len(g) // 2
    return correlate1d(correlate1d(x, g, axis=0, mode='constant'), g, axis=1, mode='constant')[k:-k, k:-k]


def vif_one(ref, dist, eps=1e-10):
    """metric.vif nhưng dùng bộ lọc tách được (nhanh hơn ~10 lần, sai khác < 1e-9, có kiểm tra khi chạy)."""
    r, d, num, den = ref.astype(np.float64), dist.astype(np.float64), 0., 0.
    for s in range(1, 5):
        n = 2 ** (5 - s) + 1
        t = np.arange(n) - (n - 1) / 2
        g = np.exp(-t * t / (2 * (n / 5.) ** 2))
        g /= g.sum()
        if s > 1:
            r, d = _filt(r, g)[::2, ::2], _filt(d, g)[::2, ::2]
        m1, m2 = _filt(r, g), _filt(d, g)
        v1, v2, c = _filt(r * r, g) - m1 * m1, _filt(d * d, g) - m2 * m2, _filt(r * d, g) - m1 * m2
        v1[v1 < 0], v2[v2 < 0] = 0, 0
        k = c / (v1 + eps)
        sv = v2 - k * c
        k[v1 < eps], sv[v1 < eps], v1[v1 < eps] = 0, v2[v1 < eps], 0
        k[v2 < eps], sv[v2 < eps] = 0, 0
        sv[k < 0], k[k < 0] = v2[k < 0], 0
        sv[sv <= eps] = eps
        num += np.log10(1 + k * k * v1 / (sv + 2)).sum()
        den += np.log10(1 + v1 / 2).sum()
    return float(num / den) if den else 1.


def read(modal, path_mri, path_src, fused):
    src = Image.open(path_src)
    f = Image.fromarray(fused)
    if modal != 'CT':
        _, cb, cr = src.convert('YCbCr').split()
        f = Image.merge('YCbCr', [f, cb, cr]).convert('RGB').convert('L')
    return np.array(Image.open(path_mri).convert('L')), np.array(src.convert('L')), np.array(f)


def score(job):
    import metric as M
    meta, modal, pm, ps, fused, extra = job
    a, b, f = read(modal, pm, ps, fused)
    r = dict(meta, EN=M.entropy(f), VAR=M.variance(f), SF=M.spatial_frequency(f), MI_mutual=M.mutual_information(a, b, f),
             SCD=M.scd(a, b, f), VIF=vif_one(a, f) + vif_one(b, f), QG=M.qg_petrovic(a, b, f), SSIM=M.ssim(a, b, f),
             QM=M.wavelet_qm(a, b, f), NABF=M.nabf(a, b, f))
    if extra:
        r.update({k: float(getattr(M, name)(a, b, f)) for k, name in EXTRA.items()})
    A, B, F = (x.astype(np.float64) for x in (a, b, f))
    k = B > 10                              # phần đóng góp của ảnh nguồn trong hồi quy F ~ MRI + nguồn
    w = np.linalg.lstsq(np.stack([A[k] - A[k].mean(), B[k] - B[k].mean()], 1), F[k] - F[k].mean(), rcond=None)[0].clip(0)
    r['MLI'] = F.mean()                     # độ sáng trung bình, 0..255 (không thuộc 8 thước đo)
    r['SRC_share'] = 100 * w[1] / (w.sum() + 1e-9)
    r['BONE'] = 100 * F[B >= 200].mean() / B[B >= 200].mean() if modal == 'CT' and (B >= 200).sum() > 200 else ''
    return {key: (float(v) if isinstance(v, np.floating) else v) for key, v in r.items()}


# ---------------------------------------------------------------- images
def images(split, fold, per_modal=24, data=None, modals=None, everything=False):
    """everything: giữ cả hai ảnh test trùng tên giữa CT và SPECT (bảng phase2 bỏ chúng vì tên file, ở đây mỗi loại có thư mục riêng)."""
    from module_r import FOLDS, MODALS, case_of
    out = []
    if split == 'ngoai':                    # loại ảnh nào không có thư mục thì bỏ qua
        return [(m, p, Path(data) / f'{m}-MRI' / m / p.name) for m in modals or MODALS for p in sorted((Path(data) / f'{m}-MRI/MRI').glob('*.png'))]
    for m in modals or MODALS:
        root = TEST / f'{m}-MRI' if split == 'test' else TRAIN / f'{m}-MRI/train'
        files = [p for p in sorted((root / 'MRI').glob('*.png'))
                 if (case_of(p.name) in set().union(*FOLDS[fold].values())) == (split != 'train')]
        if split == 'test':
            files = [p for p in files if everything or p.name not in AMBIGUOUS]
        else:                               # rải đều theo lát cắt, bỏ lát gần như trống
            files = [p for p in files if (np.array(Image.open(p).convert('L')) > 20).mean() > .12
                     and (np.array(Image.open(root / m / p.name).convert('L')) > 10).mean() > .05]
            files = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, per_modal).round().astype(int))]
        out += [(m, p, root / m / p.name) for p in files]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', required=True, help='Folder with <config>_f<fold>_s<seed>.pth')
    p.add_argument('--configs', nargs='+', required=True, help=f"names in module_r.CONFIGS (with -<name> if --name was used), or '{OFFICIAL}'")
    p.add_argument('--folds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--split', choices=['train', 'dev', 'test', 'ngoai'], required=True)
    p.add_argument('--modals', nargs='+', choices=['CT', 'PET', 'SPECT'], help='Only these modalities (default: all)')
    p.add_argument('--everything', action='store_true', help='Test split: also 21014 and 28011, whose names exist in both CT and SPECT')
    p.add_argument('--data', help='Folder of outside images, only with --split ngoai')
    p.add_argument('--scales', nargs='+', type=float, default=[1.0])
    p.add_argument('--official_scales', nargs='+', type=float, default=[0.0],
                   help='CDDFuse_MIF.pth was trained WITHOUT a source image in the decoder: 0 is the real CDDFuse')
    p.add_argument('--pretrained', help=f"CDDFuse_MIF.pth, needed for '{OFFICIAL}'")
    p.add_argument('--suffix', default='', help="e.g. _it1500 for the half-way checkpoint")
    p.add_argument('--extra', action='store_true', help='Also the 11 repo metrics that no training loss uses')
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--save_images', help='Optional folder for the fused images')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    import torch
    import metric as M
    from module_r import CONFIGS, SUM, CDDFuseR
    from refine import CDDFuseRefine
    dev, t0, jobs = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), time.time(), []
    for fold in a.folds:
        items = images(a.split, fold, data=a.data, modals=a.modals, everything=a.everything)
        for cfg in a.configs:
            is_refine = cfg.startswith('refine')
            path = Path(a.pretrained) if cfg == OFFICIAL else Path(a.runs) / f'{cfg}_f{fold}_s{a.seed}{a.suffix}.pth'
            ck = torch.load(path, map_location=dev, weights_only=True)
            if cfg != OFFICIAL:
                assert ck['args']['name' if is_refine else 'config'] == (cfg if is_refine else cfg.split('-')[0]) and ck['args']['fold'] == fold, \
                    f'{path} is not {cfg} fold {fold}'
            if is_refine:                   # đầu tinh chỉnh không có λ: chỉ chạy một lần, bất kể --scales
                net, scales = CDDFuseRefine(**ck['args']), [1.0]
            else:
                variant, _, gate, _ = CONFIGS[cfg.split('-')[0]] if cfg != OFFICIAL else (SUM, None, False, None)
                net, scales = CDDFuseR(variant, gate), a.official_scales if cfg == OFFICIAL else a.scales
            lam = 1. if cfg == OFFICIAL else ck['args'].get('scale', 1.)      # mô hình train không có ảnh nguồn ở decoder thì giữ nguyên như vậy
            net = net.to(dev).eval()
            net.load(ck)
            with torch.no_grad():
                for m, pm, ps in items:
                    mri, src = (torch.from_numpy(np.array(Image.open(q).convert('L'), np.float32) / 255)[None, None].to(dev) for q in (pm, ps))
                    fb, fd, _ = net.features(src, mri)
                    for s in scales:
                        o = net.decode(src, mri, fb, fd, s * lam)
                        o = ((o - o.min()) / (o.max() - o.min() + 1e-8) * 255).clamp(0, 255).byte().cpu().numpy()[0, 0]
                        meta = dict(cfg=cfg, scale=s, fold=fold, seed=a.seed, split=a.split, modal=m, image=pm.name)
                        jobs.append((meta, m, str(pm), str(ps), o, a.extra))
                        if a.save_images:
                            d = Path(a.save_images) / f'{cfg}_x{s:g}' / m
                            d.mkdir(parents=True, exist_ok=True)
                            Image.fromarray(o).save(d / pm.name)
            print(f'fused {cfg} fold {fold}: {len(items)} images x {len(scales)} scales, {time.time() - t0:.0f}s', flush=True)
    A, B, F = read(jobs[0][1], *jobs[0][2:5])
    assert abs(vif_one(A, F) + vif_one(B, F) - M.vif(A, B, F)) < 1e-9, 'fast VIF differs from metric.vif'
    with Pool(a.workers) as pool:
        rows = pool.map(score, jobs, chunksize=4)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} rows -> {a.out}, {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
