"""Vì sao phần sửa ảnh vọt lên? Chạy lại đúng cấu hình p48 cũ, ghi lại TỪNG bước, và đổi đúng một thứ: cách train bằng số thực 16 bit.

    --mode half  : như cũ (fp16, GradScaler nhân đôi hệ số sau mỗi 2000 bước sạch)
    --mode fixed : fp16 nhưng hệ số không bao giờ nhân đôi
    --mode often : fp16, nhân đôi sau mỗi 200 bước sạch
    --mode full  : fp32, không có GradScaler
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from criteria import NAMES, all_criteria, en, merge_l
from module_r import Balanced, MODALS, Slices, load_pairs
from refine import RefineHead


def terms(goal, s, m, fused, cb, cr, off, ref):
    """Các dòng đầu của Balanced.__call__, giữ đồ thị để lấy đạo hàm riêng của từng tiêu chí."""
    s, m, f = 255 * s, 255 * m, goal.stretch(fused)
    v = all_criteria(m, s, merge_l(f, cb, cr))
    black = (m <= 2) & (s <= 2)
    v = torch.cat([en(merge_l(torch.where(black, off, f), cb, cr))[:, None], v[:, 1:]], 1)
    return torch.cat([v[:, :8] / ref[:, :8] - 1, goal.w * (ref[:, 8:] - v[:, 8:]) / ref[:, 8:].clamp_min(.01)], 1)


def who(goal, s, m, fused, x, ref, it):
    """Đỉnh |dL/dF| do từng tiêu chí, ảnh nào, và đỉnh đó có nằm đúng ở điểm sáng nhất hay tối nhất của ảnh không."""
    f = fused.detach().requires_grad_()
    g = terms(goal, s, m, f, x[:, 2:3], x[:, 3:4], x[:, 4:5], ref)
    t = goal.t0 * (goal.t1 / goal.t0) ** min(1., it / (.8 * goal.iters))
    w, out = torch.softmax(-g.detach() / t, 1) / len(g), {}
    for k in range(9):
        d = torch.autograd.grad((w[:, k] * g[:, k]).sum(), f, retain_graph=True)[0].abs().flatten(1)
        j = int(d.amax(1).argmax())
        at, y = int(d[j].argmax()), f[j].flatten()
        out[NAMES[k]] = [float(f'{float(d[j, at]):.3g}'), j, MODALS[j // 2], 'max' if y[at] == y.max() else 'min' if y[at] == y.min() else 'other']
    return out


def main():
    p = argparse.ArgumentParser()
    for k, t, d in (('name', str, 'jump'), ('fold', int, 0), ('seed', int, 0), ('data', str, None), ('pretrained', str, None), ('out', str, 'runs'), ('iters', int, 20000),
                    ('stop', int, 2600), ('inputs', str, 'msf'), ('start', str, 's'), ('mode', str, 'half'), ('lr', float, 2e-3), ('levels', int, 3), ('width', int, 48)):
        p.add_argument('--' + k, type=t, default=d)
    a = p.parse_args()
    torch.manual_seed(a.seed)
    dev, t0 = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), time.time()
    out, tag = Path(a.out), f'{a.name}_f{a.fold}_s{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    cache, lock = Path(f'/tmp/slices_f{a.fold}.pt'), Path(f'/tmp/slices_f{a.fold}.lock')         # các job cùng nhóm dùng chung ảnh CDDFuse
    try:
        lock.open('x').close()
        data = Slices(a.data, load_pairs(a.data, a.fold), torch.load(a.pretrained, map_location=dev, weights_only=True), dev)
        torch.save(data.__dict__, str(cache) + '.part')
        Path(str(cache) + '.part').rename(cache)
    except FileExistsError:
        while not cache.exists():
            time.sleep(2)
        data = Slices.__new__(Slices)
        data.__dict__.update(torch.load(cache, map_location='cpu', weights_only=False))
        data.ref = data.ref.to(dev)
    head = RefineHead(a.inputs, a.width, a.start, 'pixel', a.levels).to(dev)
    goal = Balanced(a.iters, t1=.01)
    opt = torch.optim.AdamW(head.parameters(), a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.iters, pct_start=.15)
    half = a.mode != 'full'
    scaler = torch.cuda.amp.GradScaler(enabled=half and dev.type == 'cuda', growth_interval={'half': 2000, 'often': 200}.get(a.mode, 10 ** 9))
    rec, spikes, snaps, peak, jump, end = [], [], [], {}, None, None
    for it, (i, x) in enumerate(data.batches(a.iters, 2, 1000 * a.seed + a.fold), 1):
        if it % 10 == 1:
            snaps = (snaps + [{'it': it, 'head': {k: v.clone() for k, v in head.state_dict().items()}, 'scale': scaler.get_scale(),
                               'opt': {k: {q: (z.clone() if torch.is_tensor(z) else z) for q, z in v.items()} for k, v in opt.state_dict()['state'].items()}}])[-4:]
        x = x.to(dev)
        m, s, f0 = x[:, 0:1] / 255, x[:, 1:2] / 255, x[:, 4:5] / 255
        with torch.autocast(dev.type, dtype=torch.float16 if dev.type == 'cuda' else torch.bfloat16, enabled=half):
            fused = head(m, s, f0)
        fused, umax, deep, scale = fused.float(), float(head.delta.detach().abs().amax()), float(head.deep), scaler.get_scale()
        if not torch.isfinite(fused).all():
            end = f'NaN image at step {it}'
            break
        fused.retain_grad()
        head.delta.register_hook(lambda g: peak.__setitem__('u', float(g.abs().amax())))
        loss = goal(s, m, fused, x[:, 2:3], x[:, 3:4], x[:, 4:5], data.ref[i], it)[0]
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        bad = [k for k, v in head.named_parameters() if v.grad is not None and not torch.isfinite(v.grad).all()]
        norm = float(nn.utils.clip_grad_norm_(head.parameters(), 1.))
        scaler.step(opt)
        scaler.update()
        sched.step()
        pix = (fused.grad.abs().amax((1, 2, 3)) / scale).tolist()
        # bước, loss, độ lớn đạo hàm, |U| lớn nhất, tầng sâu, hệ số, bước bị bỏ, đỉnh đạo hàm ở U (đã nhân hệ số; tràn khi > 65504), đỉnh dL/dF, ảnh nào
        rec.append([it] + [float(f'{v:.5g}') for v in (float(loss.detach()), norm, umax, deep, scale)] + [int(bool(bad)), float(f"{peak['u']:.5g}"), float(f'{max(pix):.4g}'), int(np.argmax(pix))])
        usual = np.median([r[8] for r in rec[-201:-1]]) if it > 50 else np.inf
        if (bad or max(pix) > 10 * usual) and len(spikes) < 80:
            spikes.append({'it': it, 'bad': bad[:4], 'slice': [str(v) for v in data.names[int(i[int(np.argmax(pix))])]], 'usual': float(usual), 'who': who(goal, s, m, fused, x, data.ref[i], it)})
        if jump is None and umax > 60:
            jump, end = it, f'|U| > 60 first at step {it}'
            torch.save({'snaps': [snaps[0], snaps[-1]], 'args': vars(a)}, out / f'{tag}_before.pth')
        if it == a.stop or (jump and it == jump + 60):
            break
    if end and jump is None:
        torch.save({'snaps': [snaps[0], snaps[-1]], 'args': vars(a)}, out / f'{tag}_before.pth')
    (out / f'{tag}.json').write_text(json.dumps({'args': vars(a), 'end': end, 'jump': jump, 'rec': rec, 'spikes': spikes}))
    grow = [r[0] for q, r in zip(rec, rec[1:]) if r[5] > q[5]]
    print(f"[dev  ] {tag} mode {a.mode}: {end or 'no jump'} | last step {rec[-1][0]} loss {rec[-1][1]:.3f} |U| {rec[-1][3]:.0f} | scale first {rec[0][5]:.0f} last {rec[-1][5]:.0f}, "
          f"doubled at {grow[:12]}, skipped steps {[r[0] for r in rec if r[6]][:30]}", flush=True)
    dead = [r[0] for r in rec if r[4] < 1e-4]
    print(f'[dev  ] {tag} deep part off from step {dead[0] if dead else None}; norm median {np.median([r[2] for r in rec if np.isfinite(r[2])]):.3g}; spikes {len(spikes)}', flush=True)
    print(f'[done ] {tag} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
