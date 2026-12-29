"""Run the released MMIF-INet medical weights on the 72 test pairs. config.py beside this file replaces their broken one."""
import sys, time; from pathlib import Path; H = Path(__file__).resolve().parent; sys.path[:0] = [str(H)]; sys.path.append(str(H.parents[2] / 'models/MMIF-INet'))
import torch, numpy as np; from PIL import Image; import model as M
s = torch.load(H.parents[2] / 'models/MMIF-INet/model/model-MIF.pt', map_location='cpu', weights_only=True); net = M.Model(); print(net.load_state_dict({k.removeprefix('module.'): v for k, v in s['net'].items() if 'tmp_var' not in k}))
print('params', sum(p.numel() for p in net.parameters())); net.cuda().eval(); rgb = lambda p: torch.from_numpy(np.array(Image.open(p).convert('RGB'))).permute(2, 0, 1)[None].float().cuda() / 255
def run(a, b, o):
    with torch.no_grad(): y = net(torch.cat([rgb(a), rgb(b)], 1))
    o.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(y[0].mul(255).add(.5).clamp(0, 255).permute(1, 2, 0).byte().cpu().numpy()).save(o)
for m in ('PET', 'SPECT'):                                                                               # their own examples: my output against the picture they ship
    d = H.parents[2] / f'models/MMIF-INet/test_data/MRI-{m}'; e = []
    for p in sorted((d / 'MRI').glob('*.jpg')): o = H / f'mau/{m}/{p.stem}.png'; run(p, d / m / p.name, o); e.append(np.abs(np.array(Image.open(o)).astype(int) - np.array(Image.open(H.parents[2] / f'models/MMIF-INet/result/MRI-{m}/{p.name}').convert('RGB'))).mean())
    print('example', m, 'mean |difference| to their picture', np.round(e, 2))
R = H.parents[2] / 'data/test_split'; t = time.time(); n = 0
for m in ('CT', 'PET', 'SPECT'):
    for p in sorted((R / f'{m}-MRI/MRI').glob('*.png')): run(p, R / f'{m}-MRI' / m / p.name, H / f'ra/{m}/{p.name}'); n += 1
print(n, 'pictures', f'{time.time() - t:.0f}s')
