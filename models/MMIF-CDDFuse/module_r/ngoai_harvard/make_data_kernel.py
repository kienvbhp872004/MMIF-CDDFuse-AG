"""Đóng gói build_set2.py thành notebook-script Kaggle (CPU, private, có internet).

    python make_data_kernel.py train|seal DIR
    kaggle kernels push -p DIR

Kết quả là một tệp ngoai2_train.zip hoặc ngoai2_seal.zip, kèm tờ ảnh xem nhanh và nhật ký.
"""
import base64, json, sys
from pathlib import Path

HERE, mode, out = Path(__file__).resolve().parent, sys.argv[1], Path(sys.argv[2])
FILES = {f: base64.b64encode((HERE / f).read_bytes()).decode() for f in ('nii.py', 'remote_zip.py', 'align_pet.py', 'build_set2.py', 'palette.npy', 'align_pet.json')}
RUN = '''
import base64, os, pathlib, shutil, subprocess, sys
C, O = pathlib.Path('/tmp/code'), pathlib.Path('/tmp/out'); C.mkdir(parents=True, exist_ok=True)
for k, v in FILES.items(): (C / k).write_bytes(base64.b64decode(v))
still = next((str(p.parent) for p in pathlib.Path('/kaggle/input').rglob('sub-01_PET.nii.gz')), '')
print('mode', MODE, '| still PET', still, '| cpu', os.cpu_count(), '| free GB', round(shutil.disk_usage('/tmp').free / 1e9), flush=True)
r = subprocess.run([sys.executable, str(C / 'build_set2.py'), MODE, '/tmp/src', str(O), str(C / 'palette.npy'), still], env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')).returncode
W = pathlib.Path('/kaggle/working'); shutil.make_archive(str(W / f'ngoai2_{MODE}'), 'zip', O)
for p in O.glob('*.*'): shutil.copy(p, W)
print('exit', r, sorted(p.name for p in W.iterdir()), flush=True); sys.exit(r)
'''
out.mkdir(parents=True, exist_ok=True)
(out / 'kernel.py').write_text(f'MODE = {mode!r}\nFILES = {FILES!r}\n' + RUN, encoding='utf-8')
name = f'ngoai-harvard-2-{mode}'
(out / 'kernel-metadata.json').write_text(json.dumps({'id': f'kienvbhp1234/{name}', 'title': name, 'code_file': 'kernel.py', 'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False,
    'enable_tpu': False, 'enable_internet': True, 'dataset_sources': [], 'competition_sources': [], 'kernel_sources': ['kienvbhp1234/pet-still-ds002898'] if mode == 'train' else [], 'model_sources': []}, indent=2))
print(out, (out / 'kernel.py').stat().st_size // 1024, 'KB')
