"""8 thước đo của paper CDDFuse (EN SD SF MI SCD VIF Qabf SSIM) và NABF, viết bằng torch để tính được đạo hàm.

Định nghĩa giống hệt metric/*.py của repo; chạy file này để so hai bản trên ảnh train:

    python criteria.py

Ảnh vào có dạng (B, 1, H, W), thang 0..255. Mỗi hàm trả về một số cho mỗi ảnh.
"""
import math

import torch
import torch.nn.functional as F

NAMES = ['EN', 'SD', 'SF', 'MI', 'SCD', 'VIF', 'Qabf', 'SSIM', 'NABF']


def merge_l(y, cb, cr):
    """Y + Cb,Cr của ảnh nguồn -> RGB (cắt về 0..255) -> L: đúng ảnh mà repo chấm cho PET và SPECT."""
    r, g, b = y + 1.402 * (cr - 128), y - .344136 * (cb - 128) - .714136 * (cr - 128), y + 1.772 * (cb - 128)
    return .299 * r.clamp(0, 255) + .587 * g.clamp(0, 255) + .114 * b.clamp(0, 255)


# ---------------------------------------------------------------- histogram: mỗi điểm ảnh chia cho hai mức xám kề nhau
def _bins(x):
    x = x.flatten(1).clamp(0, 255)
    low = x.detach().floor().clamp(max=254)
    return low.long(), x - low


def _entropy(p):
    return -(p * torch.log(p.clamp_min(1e-12))).sum(1)


def en(f):
    i, w = _bins(f)
    h = f.new_zeros(len(f), 256).scatter_add(1, i, 1 - w).scatter_add(1, i + 1, w) / i.shape[1]
    return _entropy(h) / math.log(2)


def _stretch(x):
    a, b = x.amin((1, 2, 3), True), x.amax((1, 2, 3), True)
    return (x - a) / (b - a).clamp_min(1e-6) * 255


def mi(a, f, soft=True):
    """soft=False làm tròn xuống như metric (để báo cáo); soft=True giữ phần lẻ (để có đạo hàm)."""
    f = _stretch(f)
    i, w = _bins(f if soft else f.floor())
    a = _stretch(a).flatten(1).floor().long() * 256
    joint = f.new_zeros(len(f), 65536).scatter_add(1, a + i, 1 - w).scatter_add(1, a + i + 1, w) / i.shape[1]
    j = joint.view(-1, 256, 256)
    return _entropy(j.sum(2)) + _entropy(j.sum(1)) - _entropy(joint)


# ---------------------------------------------------------------- tương phản, cấu trúc
def sd(f):
    return torch.sqrt(((f - f.mean((1, 2, 3), True)) ** 2).mean((1, 2, 3)) + 1e-6)


def sf(f):
    n = f.shape[2] * f.shape[3]
    dx, dy = f[..., 1:] - f[..., :-1], f[..., 1:, :] - f[..., :-1, :]
    return torch.sqrt((dx ** 2).sum((1, 2, 3)) / n + (dy ** 2).sum((1, 2, 3)) / n + 1e-6)


def _gauss(n, sigma, ref):
    t = torch.arange(n, dtype=ref.dtype, device=ref.device) - (n - 1) / 2
    k = torch.exp(-t * t / (2 * sigma * sigma))
    return k / k.sum()


def _filt(x, k):
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))


def ssim(a, f):
    k = _gauss(11, 1.5, f)
    m, n = _filt(a, k), _filt(f, k)
    va, vf, c = _filt(a * a, k) - m * m, _filt(f * f, k) - n * n, _filt(a * f, k) - m * n
    c1, c2 = (.01 * 255) ** 2, (.03 * 255) ** 2
    return ((2 * m * n + c1) * (2 * c + c2) / ((m * m + n * n + c1) * (va + vf + c2))).mean((1, 2, 3))


def _corr(a, b):
    a, b = a - a.mean((1, 2, 3), True), b - b.mean((1, 2, 3), True)
    return (a * b).sum((1, 2, 3)) / torch.sqrt((a * a).sum((1, 2, 3)) * (b * b).sum((1, 2, 3)) + 1e-3)


def scd(m, s, f):
    return _corr(f - m, s) + _corr(f - s, m)


def vif(r, d):
    num = den = 0
    for scale in range(1, 5):
        n = 2 ** (5 - scale) + 1
        k = _gauss(n, n / 5., d)
        if scale > 1:
            r, d = _filt(r, k)[..., ::2, ::2], _filt(d, k)[..., ::2, ::2]
        a, b = _filt(r, k), _filt(d, k)
        v1, v2, c = (_filt(r * r, k) - a * a).clamp_min(0), (_filt(d * d, k) - b * b).clamp_min(0), _filt(r * d, k) - a * b
        ok = (v1 > 1e-3) & (v2 > 1e-3)
        g = torch.where(ok, c / torch.where(ok, v1, torch.ones_like(v1)), torch.zeros_like(c)).clamp_min(0)
        noise = torch.where(g > 0, v2 - g * c, v2).clamp_min(1e-10)
        num = num + torch.log10(1 + g * g * v1 / (noise + 2)).sum((1, 2, 3))
        den = den + torch.log10(1 + v1 / 2).sum((1, 2, 3))
    return num / den


# ---------------------------------------------------------------- cạnh
def _atan(y, x):
    ok = x.abs() > 1e-6
    return torch.where(ok, torch.atan(y / torch.where(ok, x, torch.ones_like(x))),
                       torch.where(y.abs() > 1e-6, torch.sign(y) * math.pi / 2, torch.zeros_like(y)))


def _edges(x, pad):
    k = x.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
    x = F.pad(x, (1, 1, 1, 1), mode='replicate') if pad == 'replicate' else F.pad(x, (1, 1, 1, 1))
    return F.conv2d(x, k), F.conv2d(x, -k.transpose(2, 3))


def qabf(m, s, f):
    def edge(x):
        a, b = _edges(x, 'zero')
        flat = a.abs() <= 1e-6                      # metric gán góc pi/2 khi gradient ngang bằng 0
        return torch.sqrt(a * a + b * b + 1e-6), torch.where(flat, torch.full_like(a, math.pi / 2), _atan(b, a))
    gf, af = edge(f)
    num = den = 0
    for g, a in (edge(m), edge(s)):
        strength = torch.minimum(g, gf) / (torch.maximum(g, gf) + 1e-6)
        angle = 1 - (a - af).abs() / (math.pi / 2)
        q = .9994 / (1 + torch.exp(-15 * (strength - .5))) * .9879 / (1 + torch.exp(-22 * (angle - .8)))
        num, den = num + (g * q).sum((1, 2, 3)), den + g.sum((1, 2, 3))
    return num / den


def nabf(m, s, f):
    """Tỉ lệ cạnh trong F gắt hơn cả hai ảnh nguồn. Giá trị dùng mặt nạ cứng như metric.nabf; đạo hàm đi qua một
    đoạn dốc mềm để khi train các cạnh đó bị kéo xuống."""
    def edge(x):
        v, h = _edges(x, 'replicate')
        v, h = v / 8, h / 8
        return torch.sqrt(v * v + h * h + 1e-8), _atan(v, h)
    (gm, am), (gs, a_s), (gf, af) = edge(m), edge(s), edge(f)

    def q(g, a):
        strength = torch.minimum(g, gf) / torch.maximum(g, gf)
        angle = ((a - af).abs() - math.pi / 2).abs() * 2 / math.pi
        return torch.sqrt(.9999 / (1 + torch.exp(-19 * (strength - .5))) * .9995 / (1 + torch.exp(-22 * (angle - .5))) + 1e-12)
    wm, ws = torch.where(gm >= 2, gm ** 1.5, 0. * gm), torch.where(gs >= 2, gs ** 1.5, 0. * gs)
    top = torch.maximum(gm, gs)
    soft = ((gf - top) / (.1 * top + 1)).clamp(0, 1)
    mask = (gf > top).float() + soft - soft.detach()
    return (mask * ((1 - q(gm, am)) * wm + (1 - q(gs, a_s)) * ws)).sum((1, 2, 3)) / (wm + ws).sum((1, 2, 3)).clamp_min(1e-6)


def all_criteria(m, s, f, soft=True):
    """(B, 9) theo thứ tự NAMES. Tám cột đầu càng cao càng tốt, NABF càng thấp càng tốt."""
    return torch.stack([en(f), sd(f), sf(f), mi(m, f, soft) + mi(s, f, soft), scd(m, s, f), vif(m, f) + vif(s, f),
                        qabf(m, s, f), ssim(m, f) + ssim(s, f), nabf(m, s, f)], 1)


def _self_test():
    import sys
    from pathlib import Path

    import numpy as np
    from PIL import Image
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root))
    import metric as M
    data = root / 'Havard-Medical-Image-Fusion-Datasets-main/Havard-Medical-Image-Fusion-Datasets-main/MyDatasets'
    ref = [M.entropy, M.variance, M.spatial_frequency, M.mutual_information, M.scd, M.vif, M.qg_petrovic, M.ssim, M.nabf]
    worst = np.zeros(9)
    for modal in ('CT', 'PET', 'SPECT'):
        for p in sorted((data / f'{modal}-MRI/train/MRI').glob('*.png'))[10::70]:
            a, b = (np.array(Image.open(q).convert('L')) for q in (p, data / f'{modal}-MRI/train/{modal}/{p.name}'))
            for f in (a // 2 + b // 2, (255 - (255. - a) * (255 - .5 * b) / 255).astype(np.uint8)):
                t = all_criteria(*(torch.from_numpy(v.astype(np.float32))[None, None] for v in (a, b, f)), soft=False)[0].numpy()
                r = np.array([g(f) if k < 3 else g(a, b, f) for k, g in enumerate(ref)])
                worst = np.maximum(worst, abs(t - r) / np.maximum(abs(r), .01))
    print('sai khác tương đối lớn nhất so với metric/*.py:', dict(zip(NAMES, worst.round(5))))
    assert (worst < .01).all()


if __name__ == '__main__':
    _self_test()
