"""Chạy ReSkipFuse trên một cặp ảnh: lưu ảnh so sánh MRI | ảnh nguồn | CDDFuse | ReSkipFuse và in 8 chỉ số.

    python dev/demo_reskipfuse.py --modal CT --id 33017                          (mô hình dùng chung)
    python dev/demo_reskipfuse.py --modal CT --id 33017 --config chuyen-biet      (cấu hình chuyên biệt)
    python dev/demo_reskipfuse.py --modal CT --mri a.png --src b.png              (ảnh bất kỳ, đã đăng ký với nhau, 256x256)

--models là thư mục chứa trọng số <tên>_f<fold>_s0.pth do refine.py tạo ra. Ảnh có trong bộ Harvard được chạy bằng mô hình
KHÔNG huấn luyện trên bệnh nhân đó. Cách hợp nhất và cách đánh giá giống evaluate_module_r.py.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / 'models/MMIF-CDDFuse/module_r')]
import evaluate_module_r as E  # noqa: E402
from module_r import FOLDS, case_of  # noqa: E402
from refine import CDDFuseRefine  # noqa: E402

MODELS = REPO / 'results_v2/phase2/module_r/models'
CONFIGS = {'dung-chung': dict.fromkeys(('CT', 'PET', 'SPECT'), 'refine-clean48'),
           'chuyen-biet': dict(CT='refine-ct48', PET='refine-petmore48', SPECT='refine-clean48')}
NAMES = dict(EN='EN', SD='VAR', SF='SF', MI='MI_mutual', SCD='SCD', VIF='VIF', Qabf='QG', SSIM='SSIM')
OURS = 'ReSkipFuse'


def find(modal, name):
    for root in (E.TEST / f'{modal}-MRI', E.TRAIN / f'{modal}-MRI/train'):
        if (root / 'MRI' / name).exists():
            return root / 'MRI' / name, root / modal / name
    raise SystemExit(f'Không có ảnh {name} trong {modal}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--modal', default='CT', type=str.upper, choices=['CT', 'PET', 'SPECT'])
    p.add_argument('--id', default='33017')
    p.add_argument('--mri')
    p.add_argument('--src')
    p.add_argument('--config', default='dung-chung', help='dung-chung, chuyen-biet, hoặc tên một bộ trọng số, ví dụ refine-ct48')
    p.add_argument('--models', default=str(MODELS))
    p.add_argument('--out', default=str(REPO / 'results_v2/phase2/module_r/demo'))
    a = p.parse_args()
    if bool(a.mri) != bool(a.src):
        raise SystemExit('--mri và --src phải đi cùng nhau')
    pm, ps = (Path(a.mri), Path(a.src)) if a.mri else find(a.modal, f'{a.id}.png')
    fold = 0 if a.mri else next((k for k, f in enumerate(FOLDS) if case_of(pm.name) in set().union(*f.values())), 0)

    config = CONFIGS[a.config][a.modal] if a.config in CONFIGS else a.config
    path = Path(a.models) / f'{config}_f{fold}_s0.pth'
    if not path.is_file():
        raise SystemExit(f'Chưa có trọng số {path}')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['args'].get('only') not in (None, a.modal):
        raise SystemExit(f'{config} chỉ dùng cho {ck["args"]["only"]}')
    net = CDDFuseRefine(**ck['args']).eval()
    net.load(ck)
    mri, src = (torch.from_numpy(np.array(Image.open(q).convert('L'), np.float32) / 255)[None, None] for q in (pm, ps))
    with torch.no_grad():
        fb, fd, _ = net.features(src, mri)
        out = {'CDDFuse': net.decoder(None, fb, fd)[0], OURS: net.decode(src, mri, fb, fd)}
    out = {k: ((o - o.min()) / (o.max() - o.min() + 1e-8) * 255).clamp(0, 255).byte().numpy()[0, 0] for k, o in out.items()}

    r = {k: E.score(({}, a.modal, str(pm), str(ps), o, False)) for k, o in out.items()}
    print(f'{config}: ' + (f'{pm.name} + {ps.name}' if a.mri else f'{a.modal} {pm.name}, mô hình fold {fold + 1}, không huấn luyện trên bệnh nhân này'))
    print(f'{"":6s}{"CDDFuse":>10s}{OURS:>12s}{"Thay đổi":>11s}')
    for n, k in NAMES.items():
        x, y = r['CDDFuse'][k], r[OURS][k]
        print(f'{n:6s}{x:10.3f}{y:12.3f}{100 * (y / x - 1):+10.1f}%')

    pics = [('MRI', Image.open(pm).convert('RGB')), (a.modal, Image.open(ps).convert('RGB'))]
    for k, o in out.items():                                        # PET, SPECT: ghép lại màu của ảnh nguồn như lúc đánh giá
        im = Image.fromarray(o)
        if a.modal != 'CT':
            im = Image.merge('YCbCr', [im, *Image.open(ps).convert('YCbCr').split()[1:]])
        pics.append((k, im.convert('RGB')))
    w, g, t = 512, 8, 44
    sheet = Image.new('RGB', (4 * w + 3 * g, w + t), 'white')
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype('segoeui.ttf', 28)
    except OSError:
        font = ImageFont.load_default()
    for i, (name, im) in enumerate(pics):
        sheet.paste(im.resize((w, w), Image.LANCZOS), (i * (w + g), t))
        draw.text((i * (w + g) + w / 2, t / 2), name, fill='#191919', font=font, anchor='mm')
    d = Path(a.out)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f'{a.modal}_{pm.stem}.png'
    sheet.save(f)
    print('Ảnh so sánh:', f)


if __name__ == '__main__':
    main()
