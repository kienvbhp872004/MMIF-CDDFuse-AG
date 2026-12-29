"""ReSkipFuse: CDDFuse giữ nguyên trọng số chính thức, chỉ train một mô-đun tinh chỉnh U gắn phía sau. Giải thích đầy đủ: docs/reports/BAO_CAO_ReSkipFuse.md.
ReSkipFuse dùng --levels 1 --form pixel --start f; các lựa chọn khác là đối chứng.

    F0 = CDDFuse(M, S)
    --levels 1   : U là 4 lớp tích chập ở độ phân giải gốc, mỗi điểm chỉ nhìn vùng 9x9 quanh nó (64 nghìn tham số)
    --levels 3   : U là U-Net ba tầng (1.1 triệu tham số). Ở các lượt train tốt, tầng sâu của nó chết hẳn (báo cáo, mục 8)
    --form pixel : F = sigmoid( logit(X) + U(M, S, F0) ),  X = ảnh trộn 1 - (1-M)(1-S/2) hoặc F0 (--start s | f)
    --form maps  : F = sigmoid( logit(X) + 4 * sum_k c_k * B_k ),  c = U(M, S, F0) là 7 bản đồ hệ số,
                   B = M, S, F0, chi tiết của M, S, F0 (ảnh trừ ảnh làm mờ), và hằng số
    Chỗ cả hai ảnh nguồn đều đen thì giữ nguyên F0.

Mục tiêu train mặc định là Balanced (module_r.py): nâng tiêu chí kém nhất so với CDDFuse gốc. Có thể cho mạng bắt
chước ảnh mẫu F* (teacher.py) trước, vì xuất phát từ F0 mà chỉ dùng Balanced thì mạng dễ kẹt gần F0.

F đi qua sigmoid, nên nếu một bước train làm U vọt lên quá lớn thì ảnh bão hoà, đạo hàm bằng 0 và mạng không học lại
được nữa. --guard thêm một lực kéo nhỏ chỉ có tác dụng khi |U| > 8; lượt train bình thường gần như không chạm tới.

Bộ trọng số riêng cho một cặp ảnh (báo cáo, mục 5.3): --only CT|PET|SPECT chỉ train trên cặp đó; --aim đổi mức đích từ "hơn CDDFuse"
sang mức cho trước, vì mỗi cặp ảnh thiếu một thứ khác nhau và mỗi thước đo còn chỗ để tăng nhiều ít khác nhau. Riêng SPECT: ảnh CDDFuse
gần như chỉ là MRI, muốn SPECT hiện rõ thì phải cho MI, VIF giảm trong một giới hạn.

    python refine.py --fold 0 --data DIR --pretrained CDDFuse_MIF.pth --out OUT
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from module_r import SUM, Balanced, CDDFuseR, FusionLossR, Slices, _blur, darken, load_more, load_pairs, report


def _conv(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2), nn.GELU(), nn.Conv2d(o, o, k, padding=k // 2), nn.GELU())


def _up(x):
    return F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)


class RefineHead(nn.Module):
    """levels=1: bốn lớp tích chập ở độ phân giải gốc. levels=3: U-Net ba tầng, tầng sâu nhất có trung bình toàn ảnh.
    kernel=1: mỗi điểm chỉ nhìn chính nó (đối chứng: phép sửa có cần vùng lân cận không).
    whole=True: mỗi điểm biết thêm trung bình của cả lát (chỉ tính phần có ảnh), vì mỗi lát cần một lượng SPECT khác nhau."""

    def __init__(self, inputs='msf', width=24, start='s', form='pixel', levels=3, kernel=3, whole=False):
        super().__init__()
        w, self.inputs, self.start, self.form, self.levels = width, inputs, start, form, levels
        self.d1 = _conv(len(inputs), w, kernel)
        self.whole = nn.Linear(w, w) if whole else None
        if levels == 3:
            self.d2, self.d3, self.pool = _conv(w, 2 * w), _conv(2 * w, 4 * w), nn.Linear(4 * w, 4 * w)
            self.u2 = _conv(6 * w, 2 * w)
        self.u1, self.out = _conv(3 * w if levels == 3 else w, w, kernel), nn.Conv2d(w, 7 if form == 'maps' else 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, m, s, f0):
        """m, s, f0 trong 0..1 (f0 đã kéo giãn min-max). Trả về F trong 0..1."""
        x = torch.cat([{'m': m, 's': s, 'f': f0}[k] for k in self.inputs], 1) - .3
        a, self.deep = self.d1(x), x.new_zeros(())
        if self.whole is not None:
            on = ((m > 2 / 255) | (s > 2 / 255)).to(a.dtype)
            a = a + self.whole((a * on).sum((2, 3)) / on.sum((2, 3)).clamp_min(1))[:, :, None, None]
        if self.levels == 3:
            b = self.d2(F.avg_pool2d(a, 2))
            c = self.d3(F.avg_pool2d(b, 2))
            c = c + self.pool(c.mean((2, 3)))[:, :, None, None]
            up = self.u2(torch.cat([_up(c), b], 1))
            self.deep = up.detach().abs().mean()                    # tầng sâu còn hoạt động không
            a = torch.cat([_up(up), a], 1)
        delta = self.out(self.u1(a)).float()
        if self.form == 'maps':
            basis = torch.cat([m, s, f0, *(v - _blur(v, 2.) for v in (m, s, f0)), torch.full_like(m, .5)], 1)
            delta = 4 * (delta * basis).sum(1, True)
        self.delta = delta
        x0 = f0 if self.start == 'f' else 1 - (1 - m) * (1 - .5 * s)
        fused = torch.sigmoid(torch.logit(x0.clamp(.004, .996)) + delta)
        return torch.where((m <= 2 / 255) & (s <= 2 / 255), f0, fused)


class CDDFuseRefine(CDDFuseR):
    """CDDFuse chính thức (đóng băng) + RefineHead. Cùng giao diện với CDDFuseR để evaluate_module_r.py dùng chung."""

    def __init__(self, inputs='msf', width=24, start='s', form='pixel', levels=3, kernel=3, whole=False, **_):
        super().__init__(SUM)
        self.head = RefineHead(inputs, width, start, form, levels, kernel, whole)

    def load(self, ckpt):
        super().load(ckpt)
        if 'RefineHead' in ckpt:
            self.head.load_state_dict(ckpt['RefineHead'])

    def decode(self, src, mri, fb, fd, scale=1.0):
        f0 = Balanced.stretch(self.decoder(None, fb, fd)[0].float()).floor() / 255
        return self.head(mri, src, f0)


def imitate(head, data, a, dev, tag):
    """Bước 1 (tuỳ chọn): bắt chước ảnh mẫu F* của các ca được train, sai khác L1 trên ảnh và trên gradient."""
    star = {}
    for f in sorted(Path(a.teacher).glob('teacher_*.pt')):
        star.update(torch.load(f))
    star = torch.stack([star[n] for n in data.names])
    opt = torch.optim.AdamW(head.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.copy, pct_start=.15)
    scaler, rng, run = torch.cuda.amp.GradScaler(enabled=dev.type == 'cuda' and not a.full), np.random.default_rng(77 + a.seed), []
    for it, (i, x) in enumerate(data.batches(a.copy, a.per_modal, 5000 + a.seed), 1):
        flips = [d for d in (2, 3) if rng.random() < .5]            # lật riêng, vì ảnh mẫu phải lật cùng ảnh vào
        x, y = data.x[i].float().to(dev), star[i].float().to(dev)
        x, y = (torch.flip(v, flips) if flips else v for v in (x, y))
        with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16, enabled=not a.full):
            f = head(x[:, 0:1] / 255, x[:, 1:2] / 255, x[:, 4:5] / 255)
        d = Balanced.stretch(f.float()) - y
        loss = (d.abs().mean() + (d[..., 1:] - d[..., :-1]).abs().mean() + (d[..., 1:, :] - d[..., :-1, :]).abs().mean()) / 10
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(head.parameters(), 1.)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run.append(float(loss))
        if it % max(1, a.copy // 5) == 0:
            print(f'[{tag}] copy F* {it}/{a.copy} loss {np.mean(run):.4f}', flush=True)
            run = []


def train(a, data=None, held=None):
    """data, held: ảnh đã nạp sẵn (Slices), để chạy thử nhanh không phải tính lại ảnh CDDFuse."""
    torch.manual_seed(a.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag, t0 = f'{a.name}_f{a.fold}_s{a.seed}', time.time()
    pretrained = torch.load(a.pretrained, map_location=dev, weights_only=True)
    data = data or Slices(a.data, load_pairs(a.data, a.fold, only=a.only), pretrained, dev)
    if a.more:
        more = darken(a.more) if a.dark else a.more
        inside = len(data.x)
        data.add(Slices(more, {m: v if a.only in (None, m) else [] for m, v in load_more(more).items()}, pretrained, dev))
    held = held or Slices(a.data, load_pairs(a.data, a.fold, held_out=True, only=a.only), pretrained, dev, limit=24)
    ref, pairs = data.ref, [a.only] if a.only else list(data.of)
    if a.aim:                                                       # mức đích = số lần điểm của CDDFuse trên cùng lát, cột 10 là độ sáng trung bình
        ref = torch.cat([data.ref, data.ref.new_zeros(len(data.ref), 1)], 1)
        for m, t in zip(pairs, ref.new_tensor(a.aim).view(len(pairs), 9)):
            i = [k for k, n in enumerate(data.names) if n[0] == m]
            ref[i, :8] *= t[:8]
            if t[4] > 1.3:                                          # SCD: số lớn hơn 1,3 là giá trị tuyệt đối
                ref[i, 4] = t[4]
            ref[i, 9] = t[8]
    head = RefineHead(a.inputs, a.width, a.start, a.form, a.levels, a.kernel, a.whole).to(dev)
    print(f'[model] {tag} {vars(a)} params {sum(p.numel() for p in head.parameters()):,}', flush=True)

    if a.teacher:
        imitate(head, data, a, dev, tag)
        head.eval()
        report(lambda x: head(x[:, 0:1] / 255, x[:, 1:2] / 255, x[:, 4:5] / 255), held)
        head.train()
    of = torch.tensor([pairs.index(n[0]) for n in data.names], device=dev)
    if a.avg and a.more:                                            # hai nguồn ảnh (Harvard, ngoài) cân riêng: mỗi nguồn có trung bình và trọng số của nó
        assert a.only and a.per_modal % 2 == 0, '--avg --more: train one pair at a time, with an even number of slices a step'
        of = (torch.arange(len(data.names), device=dev) >= inside).long()
    groups = int(of.max()) + 1
    goal = Balanced(a.iters, t0=a.t0, t1=a.t1, w_nabf=a.w_nabf, ema=a.ema, w_alt=a.w_alt, floor=a.floor, pairs=groups,
                    **(dict(avg=of, level=torch.stack([ref[of == p, :8].mean(0) for p in range(groups)]), keep=a.keep) if a.avg else {}))
    if a.loss == 'mean':                                            # đối chứng: trung bình thay vì kém nhất
        goal.t0 = goal.t1 = 10.
    plain = FusionLossR(a.loss).to(dev) if a.loss in ('dirlow', 'paper', 'cddfuse') else None      # đối chứng: loss không chứa thước đo
    lr = a.lr2 or a.lr
    opt = torch.optim.AdamW(head.parameters(), lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=a.iters, pct_start=.15)
    scaler = torch.cuda.amp.GradScaler(enabled=dev.type == 'cuda' and not a.full)
    log, run, skipped, trace, peak, broken = [], [], 0, [], torch.zeros(4, device=dev), None
    for it, (i, x) in enumerate(data.batches(a.iters, a.per_modal, 1000 * a.seed + a.fold), 1):
        x = x.to(dev)
        m, s, f0 = x[:, 0:1] / 255, x[:, 1:2] / 255, x[:, 4:5] / 255
        with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16, enabled=not a.full):
            fused = head(m, s, f0)
        fused = fused.float()
        if not torch.isfinite(fused).all():                         # ảnh hỏng thì dừng, nhưng vẫn phải còn nhật ký
            broken = it
            break
        loss = plain(s, m, fused) if plain else goal(s, m, fused, x[:, 2:3], x[:, 3:4], x[:, 4:5], ref[i], it, data.ref[i], i)[0]
        if a.guard:
            loss = loss + a.guard * F.relu(head.delta.abs() - 8).mean()
        opt.zero_grad(set_to_none=True)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(head.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            run.append(float(loss.detach()))
            peak = torch.maximum(peak, torch.stack([loss.detach(), norm.nan_to_num(0., 0., 0.), head.delta.detach().abs().amax(), head.deep.float()]))
        else:
            skipped += 1
        sched.step()
        if it % 20 == 0:                                            # đỉnh của 20 bước: loss, độ lớn đạo hàm, |U|, tầng sâu
            trace.append([it] + [float(f'{v:.4g}') for v in peak.tolist()])
            peak = torch.zeros_like(peak)
        if it % max(1, a.iters // 10) == 0:
            log.append({'iter': it, 'loss': round(float(np.mean(run)), 5), 'sec': round(time.time() - t0, 1), 'skipped': skipped})
            if a.avg:                                               # % hơn mức đích, trung bình cả tập train, từng cặp ảnh
                log[-1]['over'] = (100 * goal.mean).round(decimals=2).tolist()
            if a.floor:                                             # % hơn CDDFuse (trung bình trượt) và phần trọng số tự thêm của 8 thước đo
                log[-1].update(seen=(100 * goal.seen).round(decimals=2).tolist(), lift=goal.lift.round(decimals=2).tolist())
            print(f'[{tag}] {log[-1]}', flush=True)
            run = []
        if it == a.stop:
            break
    (out / f'{tag}.json').write_text(json.dumps({'args': vars(a), 'log': log, 'trace': trace, 'broken': broken}))
    if broken:
        raise SystemExit(f'[fail ] {tag} image is not finite at step {broken}')
    head.eval()
    torch.save({**pretrained, 'RefineHead': head.state_dict(), 'args': vars(a), 'variant': SUM, 'residual_mode': 'none'}, out / f'{tag}.pth')
    report(lambda x: head(x[:, 0:1] / 255, x[:, 1:2] / 255, x[:, 4:5] / 255), held, out / f'{tag}_dev.json')
    print(f'[done ] {tag} {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() // 2 ** 20 if dev.type == "cuda" else 0} MB', flush=True)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--name', default='refine', help='File name of the run; must start with "refine"')
    p.add_argument('--fold', type=int, required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--only', choices=['CT', 'PET', 'SPECT'], help='Train and check on this modality only')
    p.add_argument('--aim', nargs='+', type=float, metavar='T',
                   help="Targets EN SD SF MI SCD VIF Qabf SSIM MLI as multiples of CDDFuse's score on the slice (9 numbers; without --only 27: CT, PET, SPECT). "
                        'SCD above 1.3 is an absolute value; MLI = mean brightness, 0 = no target')
    p.add_argument('--floor', type=float, default=0, help='Every measure must beat CDDFuse by this much on average (0.003 = 0.3%%); weights adjust themselves')
    p.add_argument('--avg', action='store_true', help='Balance the measures on their average over all training slices (what a table reports), not within every slice')
    p.add_argument('--keep', type=float, default=0, help='With --avg: penalty for every measure of every slice that is still below CDDFuse')
    p.add_argument('--more', help='Folder with people from outside Harvard to train on as well (CT-MRI, PET-MRI)')
    p.add_argument('--dark', action='store_true', help='Blacken the background of every slice of --more (control)')
    p.add_argument('--pretrained', required=True, help='Official CDDFuse_MIF.pth')
    p.add_argument('--out', default='runs')
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--per_modal', type=int, default=2, help='Slices of each modality in one step')
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--width', type=int, default=24)
    p.add_argument('--levels', type=int, default=3, choices=[1, 3], help='1: four full-resolution convolutions; 3: U-Net')
    p.add_argument('--kernel', type=int, default=3, choices=[1, 3], help='1: every pixel sees only itself (control)')
    p.add_argument('--whole', action='store_true', help='Every pixel also gets the average of the whole slice')
    p.add_argument('--guard', type=float, default=0, help='Weight of the pull that acts only where |U| > 8')
    p.add_argument('--full', action='store_true', help='Train in 32-bit floats without loss scaling (default: 16-bit)')
    p.add_argument('--stop', type=int, help='Stop after this step but keep the schedule of --iters (for diagnosis)')
    p.add_argument('--inputs', default='msf', help='m = MRI, s = CT/PET/SPECT, f = CDDFuse image')
    p.add_argument('--start', default='s', choices=['s', 'f'], help='Start from the blend of the sources or from the CDDFuse image')
    p.add_argument('--form', default='pixel', choices=['pixel', 'maps'])
    p.add_argument('--teacher', help='Folder with teacher_*.pt; the head first copies these images')
    p.add_argument('--copy', type=int, default=3000, help='Steps of the copy stage')
    p.add_argument('--lr2', type=float, help='Learning rate after the copy stage (default: --lr)')
    p.add_argument('--loss', default='bal', choices=['bal', 'mean', 'dirlow', 'paper', 'cddfuse'], help="cddfuse: CDDFuse's own loss; paper: loss of the previous phase's final model")
    p.add_argument('--t0', type=float, default=.15, help='First softness of the worst-criterion objective')
    p.add_argument('--t1', type=float, default=.015, help='Final softness of the worst-criterion objective')
    p.add_argument('--ema', type=float, default=0, help='0: worst criterion of each image; >0: worst cell of running averages')
    p.add_argument('--w_nabf', type=float, default=.1, help='Weight of the artifact guard')
    p.add_argument('--w_alt', type=float, default=0, help='Weight of the guard against pixel-by-pixel alternation (checkerboard marks), which NABF cannot see')
    p.add_argument('--seed', type=int, default=0)
    return p


if __name__ == '__main__':
    train(parser().parse_args())
