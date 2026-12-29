"""Module R — giữ thông tin PET/SPECT và xương CT mà không mất cạnh MRI.

Vấn đề (đo trên ảnh train, xem docs/reports/BAO_CAO_ReSkipFuse.md mục 2): loss gốc
    L = |F - T| + 10 * | |∇F| - max(|∇M|, |∇S|) |
  1. chỉ so ĐỘ LỚN gradient, nên cạnh có thể đảo chiều sáng/tối mà loss không phạt;
  2. phần gradient nặng gấp 10 nên phạt cả thay đổi độ sáng chậm, đúng thứ mang thông tin
     chức năng của PET/SPECT. Trên SPECT, ảnh chép nguyên MRI có loss thấp hơn mọi ảnh hợp nhất.

Loss đề xuất (M = MRI, S = CT/PET/SPECT, G = lọc Gauss):
    L_dir = |∇F - ∇X|,  X là nguồn có cạnh mạnh hơn tại điểm đó  -> giữ cả chiều của cạnh
    L_low = |G*F - G*(M + S - M*S)|                              -> độ sáng của S luôn được tính
    L     = 10 * (L_dir + L_low)

Mục tiêu cân bằng (cấu hình 'bal', xem class Balanced): thay vì cộng các loss với trọng số tự chọn,
mỗi bước nâng tiêu chí đang KÉM NHẤT so với CDDFuse gốc. Loss này dùng chính 8 thước đo của paper
(bản tính được đạo hàm, criteria.py), nên khi báo cáo phải nói rõ và kèm thước đo không dùng để train.

Giao thức: 3 fold theo BỆNH NHÂN (một ca có ở nhiều loại ảnh thì nằm cùng fold). Mọi cấu hình
dùng chung trọng số khởi tạo, số bước, và thứ tự ảnh cắt. Script này không đọc ảnh test.

    python module_r.py --config dirlow --fold 0 --data DIR --pretrained CDDFuse_MIF.pth --out OUT
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.checkpoint import checkpoint

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from criteria import NAMES, all_criteria, en, merge_l  # noqa: E402
from net import (BaseFeatureExtraction, DetailFeatureExtraction,  # noqa: E402
                 Restormer_Decoder, Restormer_Encoder)
from variants.losses import FusionLossB  # noqa: E402
from variants.registry_asymmetric import build_asym_variant  # noqa: E402

MODALS = ('CT', 'PET', 'SPECT')

# Ca bệnh để riêng (không train) của mỗi fold. Tên file = <ca><3 chữ số lát cắt>.png
FOLDS = [
    {'CT': {'16', '33'},                   'PET': {'25'}, 'SPECT': {'10', '11', '15', '22', '25'}},
    {'CT': {'2', '21', '28', '32', '34'},  'PET': {'30'}, 'SPECT': {'18', '21', '28', '35', '36'}},
    {'CT': {'20', '37', '41'},             'PET': {'41'}, 'SPECT': {'29', '3', '4', '40', '9'}},
]

SUM, ASYM = 'AsymD-DB0-BaseSum', 'AsymD-Comb-WAvg-SML'
# tên: (luật hợp nhất, loss, có cổng residual, train cả encoder)
CONFIGS = {
    'base':        (ASYM, 'paper',    False, False),   # đúng loss của model cuối (Module D)
    'sum':         (SUM,  'paper',    False, False),   # CDDFuse gốc fine-tune: Module D có hơn thật không?
    'reweight':    (ASYM, 'reweight', False, False),   # đối chứng: chỉ tăng trọng số độ sáng lên 10
    'dir':         (ASYM, 'dir',      False, False),   # chỉ thay gradient có hướng
    'low':         (ASYM, 'low',      False, False),   # chỉ thay độ sáng dải thấp
    'dirlow':      (ASYM, 'dirlow',   False, False),   # đề xuất
    'dirlow_sum':  (SUM,  'dirlow',   False, False),   # đề xuất, không cần Module D
    'dirlow_gate': (ASYM, 'dirlow',   True,  False),   # đề xuất + cổng residual học được
    'base_enc':    (ASYM, 'paper',    False, True),
    'dirlow_enc':  (ASYM, 'dirlow',   False, True),
    'bal':         (ASYM, 'bal',      False, False),   # mục tiêu cân bằng, train trên cả lát cắt 256x256
    'bal_sum':     (SUM,  'bal',      False, False),
    'bal_enc':     (ASYM, 'bal',      False, True),
    'bal_sum_enc': (SUM,  'bal',      False, True),    # toàn bộ CDDFuse gốc, không thêm module nào, chỉ đổi mục tiêu train
}


def case_of(name: str) -> str:
    return Path(name).stem[:-3]


# ---------------------------------------------------------------- loss
def _sobel(x):
    k = x.new_tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
    x = F.pad(x, (1, 1, 1, 1), mode='replicate')
    return F.conv2d(x, k), F.conv2d(x, -k.transpose(2, 3))


def _blur(x, sigma=3.0):
    r = int(3 * sigma)
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-t * t / (2 * sigma * sigma))
    k = k / k.sum()
    x = F.pad(x, (r, r, r, r), mode='reflect')
    return F.conv2d(F.conv2d(x, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))


def loss_dir(src, mri, fused):
    """Gradient có hướng: sai khác giữa ∇F và ∇ của nguồn có cạnh mạnh hơn tại từng điểm."""
    sx, sy = _sobel(src)
    mx, my = _sobel(mri)
    fx, fy = _sobel(fused)
    use_mri = (mx.abs() + my.abs()) >= (sx.abs() + sy.abs())
    return (fx - torch.where(use_mri, mx, sx)).abs().mean() + (fy - torch.where(use_mri, my, sy)).abs().mean()


def loss_low(src, mri, fused):
    """Độ sáng dải thấp: M + S - M*S luôn tăng theo S, và không vượt quá 1."""
    return (_blur(fused) - _blur(mri + src - mri * src)).abs().mean()


class FusionLossR(nn.Module):
    """'cddfuse' là đúng loss của CDDFuse (đích độ sáng = max hai ảnh nguồn). 'paper' KHÔNG phải loss đó: nó là loss của model
    cuối giai đoạn trước (Module B, đích độ sáng = trộn hai ảnh nguồn theo độ mạnh của cạnh)."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.paper = FusionLossB('saliency' if kind == 'paper' else 'max')

    def forward(self, src, mri, fused):
        if self.kind == 'dirlow':
            return 10 * (loss_dir(src, mri, fused) + loss_low(src, mri, fused))
        _, l_int, l_grad = self.paper(src, mri, fused)
        return {'cddfuse':  lambda: l_int + 10 * l_grad,
                'paper':    lambda: l_int + 10 * l_grad,
                'reweight': lambda: 10 * l_int + 10 * l_grad,
                'dir':      lambda: l_int + 10 * loss_dir(src, mri, fused),
                'low':      lambda: 10 * loss_low(src, mri, fused) + 10 * l_grad}[self.kind]()


def _alternation(f, m, s):
    """Mức sáng tối xen kẽ từng điểm (vết caro, sọc một điểm) mà cộng cả hai ảnh nguồn lại cũng không có, theo mức xám.

    Sobel trong NABF và Qabf cho đúng 0 trên loại vết này, còn SF lại tăng mạnh, nên phải chặn riêng."""
    k, total = f.new_tensor([-1., 2., -1.]) / 4, 0
    for shape, pad in (((1, 1, 1, 3), (1, 1, 0, 0)), ((1, 1, 3, 1), (0, 0, 1, 1))):
        a, am, as_ = (F.conv2d(F.pad(v, pad, mode='replicate'), k.view(shape)).abs() for v in (f, m, s))
        total = total + F.relu(a - am - as_).square()
    on = ((m > 2) | (s > 2)).float()
    return ((total * on).sum((1, 2, 3)) / on.sum((1, 2, 3)).clamp_min(1) + 1e-4).sqrt()


class Balanced:
    """Nâng tiêu chí KÉM NHẤT so với CDDFuse gốc trên cùng ảnh, thay cho tổng có trọng số.

        g_k = m_k(F) / m_k(F_gốc) - 1          mức hơn tương đối của 8 thước đo
        g_9 = w * (NABF_gốc - NABF(F)) / max(NABF_gốc, 0.01)     chặn việc làm cạnh gắt giả
        g_10 = w_alt * (A_gốc - A(F)) / max(A_gốc, 1)            chặn vết caro (A: _alternation), chỉ khi w_alt > 0
        L   = T * log sum_k exp(-g_k / T)      T giảm 0.15 -> 0.015: lúc đầu gần như trung bình, về sau là min

    ema > 0: không xét từng ảnh mà xét trung bình trượt của từng ô (loại ảnh x tiêu chí), đúng con số được báo cáo.
    Trọng số w = softmax(-trung bình trượt / T) đổi chậm nên hướng cập nhật ổn định hơn.
    Nền (cả hai ảnh đều đen) được thay bằng nền của ảnh gốc khi tính EN, nên không thể ăn điểm bằng nhiễu nền.
    ref có thể đã nhân sẵn mức đích của từng cặp ảnh (refine.py --aim). Cột thứ 10 của ref, nếu có: mức đích của độ sáng
    trung bình b, g = trung bình(F) / (b * trung bình(F_gốc)) - 1; b = 0 là không đặt (bản riêng từng cặp ảnh, 8.22 và 8.23).
    floor > 0: mức sàn (8.23). Trung bình trượt của thước đo nào còn hơn CDDFuse chưa tới mức sàn thì trọng số của nó tăng dần,
    dư rồi thì giảm lại: L = T * log sum_k exp(-g_k / T + b_k), b_k tự chỉnh trong 0..6. base = điểm CDDFuse chưa nhân mức đích.
    avg, level: cân theo điểm trung bình của cả tập train, là con số các bảng so sánh dùng, thay vì theo từng lát (8.25).
    avg = số thứ tự cặp ảnh của mỗi lát train, level = mức đích trung bình của 8 thước đo ở mỗi cặp. g_k = (m_k(F) - đích) / level_k,
    L = -sum_k w_k g_k với w = softmax(-trung bình g_k / T). Trung bình = trung bình điểm gần nhất của mọi lát train + phần vừa thay đổi
    đo trên các lát của bước này; thiếu phần sau thì trọng số trễ khoảng 50 bước và các thước đo giật qua giật lại.
    keep: đi cùng avg. Ở từng lát, thước đo nào còn kém CDDFuse thì phạt đúng phần kém: L += keep * tổng_k max(0, 1 - m_k(F) / m_k(F_gốc)).
    Phần phạt tăng dần từ 0 (30% số bước) tới đủ (80%): bật ngay từ đầu thì mạng kẹt ở ảnh CDDFuse, vì bước nào cũng làm một thước đo kém đi.
    """

    def __init__(self, iters, t0=.15, t1=.015, w_nabf=.1, ema=0, w_alt=0, floor=0, pairs=3, avg=None, level=None, keep=0):
        self.iters, self.t0, self.t1, self.w, self.ema, self.mean, self.w_alt = iters, t0, t1, w_nabf, ema, None, w_alt
        self.floor, self.pairs, self.seen, self.lift = floor, pairs, None, 0.
        self.avg, self.level, self.last, self.keep = avg, level, None, keep

    @staticmethod
    def stretch(f):
        lo, hi = f.amin((1, 2, 3), True), f.amax((1, 2, 3), True)
        return (f - lo) / (hi - lo).clamp_min(1e-6) * 255

    def __call__(self, src, mri, fused, cb, cr, off, ref, it, base=None, idx=None):
        s, m, f = 255 * src, 255 * mri, self.stretch(fused)
        v = all_criteria(m, s, merge_l(f, cb, cr))
        black = (m <= 2) & (s <= 2)
        v = torch.cat([en(merge_l(torch.where(black, off, f), cb, cr))[:, None], v[:, 1:]], 1)
        g = torch.cat([v[:, :8] / ref[:, :8] - 1, self.w * (ref[:, 8:9] - v[:, 8:]) / ref[:, 8:9].clamp_min(.01)], 1)
        if self.w_alt:
            a0 = _alternation(off, m, s)
            g = torch.cat([g, (self.w_alt * (a0 - _alternation(f, m, s)) / a0.clamp_min(1))[:, None]], 1)
        if ref.shape[1] > 9 and (ref[:, 9] > 0).any():
            new, old, b = *(merge_l(y, cb, cr).mean((1, 2, 3)) for y in (f, off)), ref[:, 9]
            g = torch.cat([g, torch.where(b > 0, new / (b * old).clamp_min(1e-3) - 1, torch.full_like(new, 1e3))[:, None]], 1)
        t = self.t0 * (self.t1 / self.t0) ** min(1., it / (.8 * self.iters))
        if self.avg is not None:                                    # lô ảnh xếp theo cặp ảnh, idx = số thứ tự của lát trong tập train
            idx = torch.as_tensor(idx, device=g.device)
            g = torch.cat([(v[:, :8] - ref[:, :8]) / self.level[self.avg[idx]], g[:, 8:]], 1)
            self.last = g.new_full((len(self.avg), g.shape[1]), float('nan')) if self.last is None else self.last
            now = g.detach()
            old = torch.where(self.last[idx].isnan(), now, self.last[idx])
            self.last[idx] = old
            self.mean = torch.stack([self.last[self.avg == p].nanmean(0) for p in range(self.pairs)]) + (now - old).view(self.pairs, -1, g.shape[1]).mean(1)
            self.last[idx] = now
            loss = -(torch.softmax(-self.mean / t, 1) * g.view(self.pairs, -1, g.shape[1]).mean(1)).sum(1).mean()
            if self.keep:
                loss = loss + self.keep * min(1., max(0., (it / self.iters - .3) / .5)) * F.relu(1 - v[:, :8] / base[:, :8]).sum(1).mean()
            return loss, g.detach()
        if self.floor:                                              # lô ảnh xếp theo cặp ảnh, số lát mỗi cặp bằng nhau
            now = (v[:, :8] / base[:, :8] - 1).detach().nan_to_num(0.).view(self.pairs, -1, 8).mean(1)
            self.seen = now if self.seen is None else self.seen + (now - self.seen) / 200
            self.lift = (self.lift + 20 / self.iters * (self.floor - self.seen) / .01).clamp(0, 6)
            lift = self.lift.repeat_interleave(len(g) // self.pairs, 0)
            return (t * torch.logsumexp(-g / t + torch.cat([lift, torch.zeros_like(g[:, 8:])], 1), 1)).mean(), g.detach()
        if not self.ema:
            return (t * torch.logsumexp(-g / t, 1)).mean(), g.detach()
        cell = g.view(len(MODALS), -1, g.shape[1]).mean(1)          # lô ảnh luôn xếp theo CT, PET, SPECT, số lát bằng nhau
        now = cell.detach().nan_to_num(0.)
        self.mean = now if self.mean is None else self.mean + (now - self.mean) / self.ema
        return -(torch.softmax(-self.mean / t, 1) * cell).sum(1).mean(), g.detach()


# ---------------------------------------------------------------- model
class ResidualGate(nn.Module):
    """λ(x) ∈ (0, 3): mỗi điểm ảnh tự chọn lượng ảnh nguồn cộng vào decoder. Khởi tạo λ = 1."""

    def __init__(self, dim=64, width=16, lam_max=3.0):
        super().__init__()
        self.lam_max = lam_max
        self.net = nn.Sequential(nn.Conv2d(2 * dim + 2, width, 1), nn.GELU(),
                                 nn.Conv2d(width, width, 3, padding=1), nn.GELU(), nn.Conv2d(width, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, math.log(1 / (lam_max - 1)))

    def forward(self, fb, fd, src, mri):
        return self.lam_max * torch.sigmoid(self.net(torch.cat([fb, fd, src, mri], 1)))


def _strip(sd):
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


class CDDFuseR(nn.Module):
    """CDDFuse với residual λ·src. scale nhân thêm vào λ lúc suy luận."""

    def __init__(self, variant, gate=False):
        super().__init__()
        self.encoder, self.decoder = Restormer_Encoder(), Restormer_Decoder()
        self.base_fuse, self.detail_fuse = BaseFeatureExtraction(dim=64, num_heads=8), DetailFeatureExtraction(num_layers=1)
        self.base_rule, self.detail_rule, _ = build_asym_variant(variant)
        self.gate = ResidualGate() if gate else None
        self.save_memory = False            # True: tính lại encoder khi lan truyền ngược, đủ chỗ cho cả lát cắt trên GPU 16 GB

    def load(self, ckpt):
        parts = {'DIDF_Encoder': self.encoder, 'DIDF_Decoder': self.decoder, 'BaseFuseLayer': self.base_fuse,
                 'DetailFuseLayer': self.detail_fuse, 'BaseRule': self.base_rule, 'DetailRule': self.detail_rule,
                 'ResidualGate': self.gate}
        for key, module in parts.items():
            if key in ckpt:
                module.load_state_dict(_strip(ckpt[key]))

    def features(self, src, mri, train_encoder=False):
        with torch.set_grad_enabled(train_encoder and torch.is_grad_enabled()):
            enc = (lambda x: checkpoint(self.encoder, x, use_reentrant=False)) if self.save_memory and train_encoder else self.encoder
            sb, sd, _ = enc(src)
            mb, md, _ = enc(mri)
        fb = self.base_fuse(self.base_rule(sb, mb))
        with torch.autocast(src.device.type, enabled=False):        # INN có exp(), fp16 dễ tràn số
            fd = self.detail_fuse(self.detail_rule(sd.float(), md.float()))
        return fb.float(), fd, (sb, sd, mb, md)

    def decode(self, src, mri, fb, fd, scale=1.0):
        lam = scale if self.gate is None else scale * self.gate(fb, fd, src, mri).float()
        return self.decoder(lam * src, fb, fd)[0].float()


# ---------------------------------------------------------------- data
def load_pairs(root, fold, held_out=False, only=None):
    """Cặp ảnh train của các ca KHÔNG thuộc fold (held_out=True: của các ca để riêng). {modal: [(tên, mri, src)]} uint8.
    only='SPECT': chỉ đọc loại ảnh đó, hai loại còn lại để trống."""
    held = set().union(*FOLDS[fold].values())
    out = {m: [] for m in MODALS}
    for m in [only] if only else MODALS:
        d = Path(root) / f'{m}-MRI'
        d = d / 'train' if (d / 'train').is_dir() else d
        files = sorted((d / 'MRI').glob('*.png'))
        cases = {case_of(f.name) for f in files}
        assert cases & held == FOLDS[fold][m], f'{m}: held-out cases do not match {sorted(cases & held)}'
        out[m] = [(f.name, np.array(Image.open(f).convert('L')), np.array(Image.open(d / m / f.name).convert('L')))
                  for f in files if (case_of(f.name) in held) == held_out]
        print(f'[data ] fold {fold} {m}: {"held-out" if held_out else "train"} {len(out[m])} slices, held-out cases {sorted(FOLDS[fold][m])}', flush=True)
    return out


def darken(root):
    """Đối chứng: chép bộ ảnh ngoài sang thư mục khác và tô đen nền ở mọi lát (mặc định một nửa số lát giữ nền nhiễu của máy chụp)."""
    from scipy.ndimage import binary_dilation, binary_fill_holes, gaussian_filter
    out = Path(f'{root}_dark')
    for f in Path(root).glob('*-MRI/MRI/*.png'):
        m, a = f.parts[-3][:-4], np.array(Image.open(f).convert('L'))
        head = binary_dilation(binary_fill_holes(gaussian_filter(a.astype(float), 1.5) > 20), iterations=2)
        b = np.array(Image.open(f.parents[1] / m / f.name))
        for k, v in (('MRI', a * head), (m, b * (head if b.ndim == 2 else head[..., None]))):
            (out / f'{m}-MRI' / k).mkdir(parents=True, exist_ok=True)
            Image.fromarray(v.astype(np.uint8)).save(out / f'{m}-MRI' / k / f.name)
    return out


def load_more(root):
    """Người ngoài bộ Harvard để train thêm (ngoai_harvard/build_set2.py). Không có SPECT."""
    out = {}
    for m in MODALS:
        d = Path(root) / f'{m}-MRI'
        out[m] = [(f.name, np.array(Image.open(f).convert('L')), np.array(Image.open(d / m / f.name).convert('L'))) for f in sorted((d / 'MRI').glob('*.png'))]
        print(f'[data ] outside Harvard {m}: {len(out[m])} slices of {len({n[:4] for n, _, _ in out[m]})} people', flush=True)
    return out


def batches(pairs, n, size, patch, seed):
    """Cùng seed thì mọi cấu hình thấy đúng cùng một chuỗi ảnh cắt. Ba loại ảnh được lấy đều nhau."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        src, mri = [], []
        for m in rng.choice(MODALS, size):
            _, a, b = pairs[m][rng.integers(len(pairs[m]))]
            for _ in range(6):                                      # bỏ ảnh cắt gần như trống
                y, x = rng.integers(a.shape[0] - patch + 1), rng.integers(a.shape[1] - patch + 1)
                pa, pb = a[y:y + patch, x:x + patch], b[y:y + patch, x:x + patch]
                if pa.std() > 12 and pb.std() > 4:
                    break
            k, flip = rng.integers(4), rng.random() < .5
            pa, pb = np.rot90(pa, k), np.rot90(pb, k)
            mri.append(pa[:, ::-1] if flip else pa)
            src.append(pb[:, ::-1] if flip else pb)
        yield [torch.from_numpy(np.stack(v).astype(np.float32) / 255).unsqueeze(1) for v in (src, mri)]


class Slices:
    """Cả lát cắt 256x256 kèm Cb,Cr của nguồn, ảnh hợp nhất và điểm số của CDDFuse gốc (cho loss 'bal').
    limit: chỉ lấy tối đa chừng ấy lát mỗi loại ảnh, rải đều (dùng khi chấm ca để riêng)."""

    def __init__(self, root, pairs, pretrained, dev, limit=None):
        net = CDDFuseR(SUM).to(dev).eval()
        net.load(pretrained)
        self.x, self.ref, self.names, self.of, self.more, t0 = [], [], [], {}, {}, time.time()
        for m in MODALS:
            d = Path(root) / f'{m}-MRI'
            d = d / 'train' if (d / 'train').is_dir() else d
            keep = [(n, a, b) for n, a, b in pairs[m] if (a > 20).mean() > .12 and (b > 10).mean() > .05]    # bỏ lát gần như trống
            if limit and keep:
                keep = [keep[i] for i in np.unique(np.linspace(0, len(keep) - 1, limit).round().astype(int))]
            self.of[m] = np.arange(len(keep)) + len(self.x)
            self.names += [(m, n) for n, _, _ in keep]
            for n, a, b in keep:
                c = Image.open(d / m / n).convert('YCbCr').split()[1:] if m != 'CT' else [np.full_like(a, 128)] * 2
                x = torch.from_numpy(np.stack([a, b, *map(np.array, c)])).to(dev)
                mri, src = x[None, 0:1].float() / 255, x[None, 1:2].float() / 255
                with torch.no_grad():
                    fb, fd, _ = net.features(src, mri)
                    f = Balanced.stretch(net.decoder(None, fb, fd)[0]).floor()
                    self.ref.append(all_criteria(255 * mri, 255 * src, merge_l(f, x[None, 2:3].float(), x[None, 3:4].float()))[0])
                self.x.append(torch.cat([x, f[0].byte()]).cpu())
        self.x, self.ref = torch.stack(self.x), torch.stack(self.ref)
        print(f'[ref  ] official CDDFuse on {len(self.x)} slices, {time.time() - t0:.0f}s', flush=True)

    def add(self, other):
        """Thêm người ngoài: từ nay mỗi bước, loại ảnh nào có người ngoài thì một nửa số lát lấy từ họ."""
        self.more = {m: i + len(self.x) for m, i in other.of.items() if len(i)}
        self.x, self.ref, self.names = torch.cat([self.x, other.x]), torch.cat([self.ref, other.ref]), self.names + other.names

    def batches(self, n, per_modal, seed):
        rng = np.random.default_rng(seed)
        for _ in range(n):
            i = np.concatenate([rng.choice(pool, k, replace=False) for m in MODALS if len(self.of[m]) for pool, k in
                                (((self.of[m], per_modal - per_modal // 2), (self.more[m], per_modal // 2)) if m in self.more else ((self.of[m], per_modal),))])
            x, flips = self.x[i].float(), [d for d in (2, 3) if rng.random() < .5]
            yield i, torch.flip(x, flips) if flips else x


def report(fuse, dev_slices, path=None):
    """Chấm fuse(x) trên các ca để riêng bằng criteria.py; in % hơn CDDFuse gốc và (% số ảnh hơn)."""
    rows, sign = [], torch.tensor([1.] * 8 + [-1.])
    for i in range(0, len(dev_slices.x), 4):
        x = dev_slices.x[i:i + 4].to(dev_slices.ref.device).float()
        with torch.no_grad():
            f = Balanced.stretch(fuse(x)).floor()
            rows.append(all_criteria(x[:, 0:1], x[:, 1:2], merge_l(f, x[:, 2:3], x[:, 3:4])).cpu())
    v, r = torch.cat(rows), dev_slices.ref.cpu()
    better, seen = 0, [m for m in MODALS if len(dev_slices.of[m])]
    for m in seen:
        i = dev_slices.of[m]
        g, w = 100 * (v[i].mean(0) / r[i].mean(0) - 1), 100 * ((v[i] - r[i]) * sign > 0).float().mean(0)
        better += int((g[:8] > 0).sum())
        print(f'[dev  ] {m:5s} ' + ' '.join(f'{k} {a:+.1f}% ({b:.0f})' for k, a, b in zip(NAMES, g.tolist(), w.tolist())), flush=True)
    print(f'[dev  ] {better}/{8 * len(seen)} cells above CDDFuse on held-out patients', flush=True)
    if path:
        path.write_text(json.dumps({'names': dev_slices.names, 'criteria': NAMES, 'ours': v.tolist(), 'official': r.tolist()}))


def _cc(a, b):
    a, b = a.flatten(2), b.flatten(2)
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    return ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-7)).mean()


def load_teacher(folder, names):
    """Ảnh mẫu F* (teacher.py) theo đúng thứ tự names, uint8."""
    star = {}
    for f in sorted(Path(folder).glob('teacher_*.pt')):
        star.update(torch.load(f))
    return torch.stack([star[n] for n in names])


def copy_teacher(model, slices, args, dev, tag):
    """Bước 1 (tuỳ chọn): học có giám sát theo ảnh mẫu F*, trên ảnh cắt; L1 trên ảnh và trên gradient."""
    star, rng = load_teacher(args.teacher, slices.names), np.random.default_rng(77 + args.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.copy, eta_min=1e-6)
    scaler, run, t0 = torch.cuda.amp.GradScaler(enabled=dev.type == 'cuda'), [], time.time()
    for it in range(1, args.copy + 1):
        x, y = [], []
        for m in rng.choice(MODALS, 8):
            i = rng.choice(slices.of[m])
            for _ in range(6):                                      # bỏ ảnh cắt gần như trống
                r, c = rng.integers(256 - args.patch + 1, size=2)
                a, b = slices.x[i, :2, r:r + args.patch, c:c + args.patch], star[i, :, r:r + args.patch, c:c + args.patch]
                if a[0].float().std() > 12:
                    break
            k, flip = int(rng.integers(4)), rng.random() < .5
            a, b = torch.rot90(a, k, (1, 2)), torch.rot90(b, k, (1, 2))
            x.append(a.flip(2) if flip else a)
            y.append(b.flip(2) if flip else b)
        x, y = torch.stack(x).to(dev).float() / 255, torch.stack(y).to(dev).float() / 255
        with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16):
            fb, fd, _ = model.features(x[:, 1:2], x[:, 0:1], True)
            f = model.decode(x[:, 1:2], x[:, 0:1], fb, fd, args.scale)
        d = f - y
        loss = 10 * (d.abs().mean() + (d[..., 1:] - d[..., :-1]).abs().mean() + (d[..., 1:, :] - d[..., :-1, :]).abs().mean())
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, args.clip)
            scaler.step(opt)
            scaler.update()
            run.append(float(loss))
        sched.step()
        if it % max(1, args.copy // 10) == 0:
            print(f'[{tag}] copy F* {it}/{args.copy} loss {np.mean(run):.4f} {(time.time() - t0) / it:.2f} s/it', flush=True)
            run = []


# ---------------------------------------------------------------- train
def train(args):
    variant, kind, gate, train_enc = CONFIGS[args.config]
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'{args.config}{"-" + args.name if args.name else ""}_f{args.fold}_s{args.seed}'

    pairs = load_pairs(args.data, args.fold)
    pretrained = torch.load(args.pretrained, map_location=dev, weights_only=True)
    model = CDDFuseR(variant, gate).to(dev)
    model.load(torch.load(args.init, map_location=dev, weights_only=True) if args.init else pretrained)
    model.encoder.requires_grad_(train_enc)
    params = [p for p in model.parameters() if p.requires_grad]
    model.save_memory = kind == 'bal' and train_enc
    print(f'[model] {tag} rule={variant} loss={kind} gate={gate} encoder={"trained" if train_enc else "frozen"} '
          f'trainable={sum(p.numel() for p in params):,}', flush=True)

    balanced = kind == 'bal'
    criterion = Balanced(args.iters, t0=args.t0, t1=args.t1, w_alt=args.w_alt) if balanced else FusionLossR(kind).to(dev)
    seed = 1000 * args.seed + args.fold
    if balanced:                                                    # cả lát cắt, batch = số lát cắt (chia đều 3 loại ảnh)
        slices = Slices(args.data, pairs, pretrained, dev)
        stream = slices.batches(args.iters, max(1, args.batch // 3), seed)
        held = Slices(args.data, load_pairs(args.data, args.fold, held_out=True), pretrained, dev, limit=24)

        def fuse(x):
            with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16):
                src, mri = x[:, 1:2] / 255, x[:, 0:1] / 255
                return model.decode(src, mri, *model.features(src, mri)[:2], args.scale).float()
        if args.teacher:
            copy_teacher(model, slices, args, dev, tag)
            model.eval()
            report(fuse, held)
            model.train()
    else:
        stream = batches(pairs, args.iters, args.batch, args.patch, seed)
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iters, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == 'cuda')
    log, run, gains, skipped, t0 = [], [], [], 0, time.time()

    def save(it):
        ck = {'DIDF_Encoder': model.encoder.state_dict(), 'DIDF_Decoder': model.decoder.state_dict(),
              'BaseFuseLayer': model.base_fuse.state_dict(), 'DetailFuseLayer': model.detail_fuse.state_dict(),
              'BaseRule': model.base_rule.state_dict(), 'DetailRule': model.detail_rule.state_dict(),
              'variant': variant, 'residual_mode': 'src' if args.scale else 'none', 'args': vars(args), 'iter': it}
        if gate:
            ck['ResidualGate'] = model.gate.state_dict()
        torch.save(ck, out / (f'{tag}.pth' if it == args.iters else f'{tag}_it{it}.pth'))

    for it, (a, b) in enumerate(stream, 1):
        if balanced:
            x = b.to(dev)
            mri, src = x[:, 0:1] / 255, x[:, 1:2] / 255
        else:
            src, mri = a.to(dev), b.to(dev)
        with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16):
            fb, fd, (sb, sd, mb, md) = model.features(src, mri, train_enc)
            fused = model.decode(src, mri, fb, fd, args.scale)
        if balanced:
            loss, g = criterion(src, mri, fused, x[:, 2:3], x[:, 3:4], x[:, 4:5], slices.ref[a], it)
            gains.append(g)
        else:
            loss = criterion(src, mri, fused)
        if train_enc:                                               # L_decomp giữ nguyên dạng của paper
            loss = loss + 2.0 * _cc(sd.float(), md.float()) ** 2 / (1.01 + _cc(sb.float(), mb.float()))
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, args.clip)
            scaler.step(opt)
            scaler.update()
            run.append(float(loss))
        else:
            skipped += 1
        sched.step()
        if it % 100 == 0 or it == args.iters:
            log.append({'iter': it, 'loss': round(float(np.mean(run)), 5), 'sec': round(time.time() - t0, 1), 'skipped': skipped})
            print(f'[{tag}] it {it}/{args.iters} loss {log[-1]["loss"]:.4f} {log[-1]["sec"] / it:.3f} s/it skipped {skipped}', flush=True)
            if gains:                                               # % hơn CDDFuse gốc trên ảnh train, theo loại ảnh
                g = 100 * torch.stack(gains)[..., :9].reshape(len(gains), 3, -1, 9).mean((0, 2))
                log[-1]['gain'] = {m: dict(zip(NAMES, [round(v, 1) for v in r])) for m, r in zip(MODALS, g.tolist())}
                print('   ' + ' | '.join(m + ' ' + ' '.join(f'{k}{v:+.1f}' for k, v in log[-1]['gain'][m].items()) for m in MODALS), flush=True)
            run, gains = [], []
        if it in (args.iters // 2, args.iters):
            save(it)
    if balanced:
        model.eval()
        report(fuse, held, out / f'{tag}_dev.json')
    gpu = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'
    peak = torch.cuda.max_memory_allocated() // 2 ** 20 if dev.type == 'cuda' else 0
    (out / f'{tag}.json').write_text(json.dumps({'args': vars(args), 'gpu': gpu, 'peak_mb': peak, 'log': log}, indent=1))
    print(f'[done ] {tag} {time.time() - t0:.0f}s on {gpu}, peak {peak} MB', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True, choices=list(CONFIGS))
    p.add_argument('--name', default='', help='Extra label when one config is run with different settings')
    p.add_argument('--fold', type=int, required=True, choices=range(len(FOLDS)))
    p.add_argument('--data', required=True, help='Folder holding CT-MRI, PET-MRI, SPECT-MRI (train slices)')
    p.add_argument('--pretrained', required=True, help='Official CDDFuse_MIF.pth')
    p.add_argument('--out', default='runs')
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--patch', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--clip', type=float, default=0.01, help='Gradient norm limit (0.01 = paper)')
    p.add_argument('--scale', type=float, default=1.0, help='Strength of the source image added in the decoder; 0 = as in the official CDDFuse_MIF.pth')
    p.add_argument('--t0', type=float, default=.15, help='First softness of the worst-criterion objective')
    p.add_argument('--t1', type=float, default=.015, help='Final softness of the worst-criterion objective')
    p.add_argument('--w_alt', type=float, default=0, help='Weight of the guard against checkerboard marks, as in refine.py')
    p.add_argument('--teacher', help='Folder with teacher_*.pt; the model first copies these images')
    p.add_argument('--copy', type=int, default=2500, help='Steps of the copy stage')
    p.add_argument('--init', help='Start from this Module R checkpoint instead of the official weights')
    p.add_argument('--seed', type=int, default=0)
    train(p.parse_args())
