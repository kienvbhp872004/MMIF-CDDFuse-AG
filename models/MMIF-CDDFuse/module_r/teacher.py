"""Ảnh mẫu F* cho đầu tinh chỉnh: tối ưu thẳng từng pixel của ảnh train theo mục tiêu Balanced, xuất phát từ ảnh CDDFuse gốc.

Chỉ dùng cho ảnh TRAIN (mạng học bắt chước F*); không bao giờ chạy trên ảnh test. Đo trên 184 lát train, F* hơn CDDFuse
gốc ở cả 8 thước đo trên cả 3 loại ảnh, đồng thời NABF giảm 33-60%, nên đây cũng là mốc trần cho mạng.

    python teacher.py --data DIR --pretrained CDDFuse_MIF.pth --part 0 --of 2 --out OUT
"""
import argparse
import time
from pathlib import Path

import torch

from criteria import NAMES, all_criteria, merge_l
from module_r import MODALS, Balanced, Slices, load_pairs


def optimise(x, ref, steps, lr=.05):
    """x: (B, 5, 256, 256) = MRI, nguồn, Cb, Cr, ảnh CDDFuse; ref: điểm của CDDFuse. Trả về F* thang 0..255, đã làm tròn xuống."""
    m, s, f0 = x[:, 0:1], x[:, 1:2], x[:, 4:5] / 255
    black = (m <= 2) & (s <= 2)
    goal = Balanced(steps, t0=.08, t1=.0064)
    u = torch.logit(f0.clamp(.01, .99)).requires_grad_(True)
    opt = torch.optim.Adam([u], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, 2e-3)
    for it in range(steps):
        fused = torch.where(black, f0, torch.sigmoid(u))
        loss = goal(s / 255, m / 255, fused, x[:, 2:3], x[:, 3:4], x[:, 4:5], ref, it)[0] * len(x)
        opt.zero_grad()
        loss.backward()
        u.grad.nan_to_num_(0.)
        opt.step()
        sched.step()
    with torch.no_grad():
        return Balanced.stretch(torch.where(black, f0, torch.sigmoid(u))).floor()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--pretrained', required=True)
    p.add_argument('--part', type=int, default=0)
    p.add_argument('--of', type=int, default=1)
    p.add_argument('--steps', type=int, default=200)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    dev, t0 = torch.device('cuda'), time.time()
    # cả thư mục train: ca được train và ca để riêng của fold 0 gộp lại; refine.py tự lọc theo fold của nó
    both = [load_pairs(a.data, 0, held_out=h) for h in (False, True)]
    pairs = {m: sorted(both[0][m] + both[1][m], key=lambda t: t[0])[a.part::a.of] for m in MODALS}
    data = Slices(a.data, pairs, torch.load(a.pretrained, map_location=dev, weights_only=True), dev)
    out, gain = {}, []
    for i in range(0, len(data.x), a.batch):
        x, ref = data.x[i:i + a.batch].to(dev).float(), data.ref[i:i + a.batch]
        f = optimise(x, ref, a.steps)
        gain.append((all_criteria(x[:, 0:1], x[:, 1:2], merge_l(f, x[:, 2:3], x[:, 3:4])) / ref - 1).cpu())
        out.update(zip(data.names[i:i + a.batch], f.byte().cpu()))
        if i % (10 * a.batch) == 0:
            print(f'[F*   ] {i + len(x)}/{len(data.x)} {time.time() - t0:.0f}s', flush=True)
    gain = torch.cat(gain)
    for m in MODALS:
        print(f'[F*   ] {m:5s} ' + ' '.join(f'{k} {100 * v:+.1f}%' for k, v in zip(NAMES, gain[data.of[m]].mean(0).tolist())), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save(out, Path(a.out) / f'teacher_{a.part}.pt')


if __name__ == '__main__':
    main()
