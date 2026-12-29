"""Đóng gói Module R thành một notebook-script Kaggle (GPU T4 x2, private, không cần internet).

    python make_kernel.py --name cddfuse-module-r-pilot --jobs base:0 dirlow:0 --iters 3000 --out DIR
    kaggle kernels push -p DIR --accelerator NvidiaTeslaT4

Mỗi GPU chạy PER_GPU job cùng lúc (config:fold[:seed]) rồi lấy job kế tiếp. Tên bắt đầu bằng 'refine' thì chạy refine.py.
Job có '--teacher TEACH' thì notebook tính ảnh mẫu F* của ảnh train trước. Tập test KHÔNG được gắn vào notebook.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = ['net.py', 'variants/__init__.py', 'variants/modules.py', 'variants/base_rules.py', 'variants/detail_rules.py',
           'variants/losses.py', 'variants/registry.py', 'variants/registry_asymmetric.py', 'module_r/criteria.py', 'module_r/module_r.py', 'module_r/refine.py', 'module_r/teacher.py']

RUNNER = '''
import importlib.util, os, pathlib, subprocess, sys, threading, time

T0, OUT, CODE = time.time(), pathlib.Path('/kaggle/working/out'), pathlib.Path('/tmp/code')
OUT.mkdir(parents=True, exist_ok=True)
# Kaggle không có internet: nếu thiếu thư viện thì thay ngay trong net.py (chỉ dùng 4 kiểu đổi trục; timm import mà không dùng)
if importlib.util.find_spec('einops') is None:
    FILES['net.py'] = FILES['net.py'].replace('from einops import rearrange', 'from _rearrange import rearrange')
    FILES['_rearrange.py'] = """
def rearrange(x, pattern, **k):
    p = pattern.replace(' ', '')
    if p == 'b(headc)hw->bheadc(hw)': b, c, h, w = x.shape; return x.reshape(b, k['head'], c // k['head'], h * w)
    if p == 'bheadc(hw)->b(headc)hw': b, n, c, _ = x.shape; return x.reshape(b, n * c, k['h'], k['w'])
    if p == 'bchw->b(hw)c': return x.flatten(2).transpose(1, 2)
    if p == 'b(hw)c->bchw': return x.transpose(1, 2).reshape(x.shape[0], x.shape[2], k['h'], k['w'])
    raise ValueError(pattern)
"""
if importlib.util.find_spec('timm') is None:
    FILES['net.py'] = FILES['net.py'].replace('from timm.models.layers import', '# from timm.models.layers import')
for name, text in FILES.items():
    (CODE / name).parent.mkdir(parents=True, exist_ok=True)
    (CODE / name).write_text(text, encoding='utf-8')

INPUT = pathlib.Path('/kaggle/input')
CKPT = next(INPUT.rglob('CDDFuse_MIF.pth'))
DATA = next(p.parent for p in INPUT.rglob('CT-MRI') if 'harvard-medical-train' in str(p))
import torch
N = torch.cuda.device_count()
print('torch', torch.__version__, '| GPUs', [torch.cuda.get_device_name(i) for i in range(N)], '|', DATA, CKPT, flush=True)
assert N, 'no GPU'

TEACH = pathlib.Path('/kaggle/working/teacher')
if any('TEACH' in extra for *_, extra in JOBS):
    n = N * PER_GPU
    parts = [subprocess.Popen([sys.executable, str(CODE / 'module_r/teacher.py'), '--data', str(DATA), '--pretrained', str(CKPT), '--part', str(i),
                               '--of', str(n), '--out', str(TEACH)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % N))) for i in range(n)]
    assert all([p.wait() == 0 for p in parts]), 'teacher stage failed'
    print(f'[{(time.time() - T0) / 60:.0f} min] teacher images done', flush=True)

MORE = pathlib.Path('/tmp/more')
if any('MORE' in extra for *_, extra in JOBS):
    import shutil
    z = next(INPUT.rglob('ngoai2_train.zip'), None)
    if z and z.is_file():
        shutil.unpack_archive(z, MORE)
    else:                                                           # Kaggle đã tự giải nén
        MORE = next(p.parent for p in INPUT.rglob('PET-MRI') if 'ngoai' in str(p))
    assert not list(INPUT.rglob('ngoai2_seal*')), 'sealed pictures must not be here'

queue, took, failed = list(JOBS), [0.0], []


def worker(gpu):
    while queue:
        if time.time() - T0 + 1.15 * max(took) > LIMIT:
            print('time limit: skipped', queue, flush=True)
            return
        cfg, fold, seed, extra = queue.pop(0)
        name = extra[extra.index('--name') + 1] if '--name' in extra else ''
        tag, t = f'{cfg}{"-" + name if name else ""}_f{fold}_s{seed}', time.time()
        script, key = ('refine.py', '--name') if cfg.startswith('refine') else ('module_r.py', '--config')
        cmd = [sys.executable, str(CODE / 'module_r' / script), key, cfg, '--fold', str(fold), '--seed', str(seed),
               '--data', str(DATA), '--pretrained', str(CKPT), '--out', str(OUT), '--iters', str(ITERS)] + [{'TEACH': str(TEACH), 'MORE': str(MORE)}.get(e, e) for e in extra]
        with open(OUT / f'{tag}.txt', 'w') as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))).returncode
        took.append(time.time() - t)
        text = (OUT / f'{tag}.txt').read_text().strip().splitlines()
        tail = '\\n    '.join([''] + [t for t in text if t.startswith('[dev  ]')] + text[-1:])
        print(f'[{(time.time() - T0) / 60:.0f} min] gpu{gpu} {tag} exit {code} {took[-1]:.0f}s {tail}', flush=True)
        if code:
            failed.append(tag)


ts = [threading.Thread(target=worker, args=(i % N,)) for i in range(N * PER_GPU)]
[t.start() for t in ts]
[t.join() for t in ts]
print('ALL DONE', round((time.time() - T0) / 60, 1), 'min; failed:', failed, '; not run:', queue, flush=True)
'''


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--jobs', nargs='+', required=True, help='config:fold[:seed], or a quoted string with extra options: "bal:0 --lr 1e-3 --name hi"')
    p.add_argument('--iters', type=int, default=3000)
    p.add_argument('--per_gpu', type=int, default=1, help='Jobs at the same time on one GPU')
    p.add_argument('--hours', type=float, default=8.5, help='No new job starts if it would end after this')
    p.add_argument('--owner', default='kienvbhp1234')
    p.add_argument('--kernels', nargs='*', default=[], help='Notebooks whose results are mounted, e.g. ngoai-harvard-2-train (then use --more MORE)')
    p.add_argument('--out', required=True)
    a = p.parse_args()

    jobs = [((j.split()[0].split(':') + ['0'])[:3], j.split()[1:]) for j in a.jobs]
    jobs = [(c, int(f), int(s), extra) for (c, f, s), extra in jobs]
    files = {s: (ROOT / s).read_text(encoding='utf-8') for s in SOURCES}
    head = f'"""Sinh từ module_r/make_kernel.py, đừng sửa tay."""\nJOBS = {jobs!r}\nITERS = {a.iters}\nPER_GPU = {a.per_gpu}\nLIMIT = {int(a.hours * 3600)}\nFILES = {{\n'
    body = ''.join(f'{k!r}: {v!r},\n' for k, v in files.items()) + '}\n'
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'kernel.py').write_text(head + body + RUNNER, encoding='utf-8')
    compile((out / 'kernel.py').read_text(encoding='utf-8'), 'kernel.py', 'exec')
    (out / 'kernel-metadata.json').write_text(json.dumps({
        'id': f'{a.owner}/{a.name}', 'title': a.name, 'code_file': 'kernel.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': True, 'enable_gpu': True, 'enable_internet': False, 'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [f'{a.owner}/harvard-medical-train', f'{a.owner}/cddfuse-pretrained'],
        'competition_sources': [], 'kernel_sources': [f'{a.owner}/{x}' for x in a.kernels]}, indent=2))
    print(f'{len(jobs)} jobs x {a.iters} iters -> {out}  ({(out / "kernel.py").stat().st_size // 1024} KB)')


if __name__ == '__main__':
    main()
