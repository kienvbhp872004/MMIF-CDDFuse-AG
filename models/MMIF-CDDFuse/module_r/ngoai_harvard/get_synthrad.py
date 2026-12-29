# get_synthrad.py OUTDIR PER_CENTRE CENTRE : evenly spaced patients of one centre (chosen by list position, never by looking at the pictures)
import sys, os, io, zipfile, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from remote_zip import Web
out, n, c = sys.argv[1], int(sys.argv[2]), sys.argv[3]; U = 'https://zenodo.org/records/7260705/files/Task1.zip?download=1'
z = zipfile.ZipFile(io.BufferedReader(Web(U), 1 << 20))
ids = sorted({i.filename.split('/')[2] for i in z.infolist() if i.filename.startswith(f'Task1/brain/1B{c}') and i.filename.count('/') >= 3})
pick = [ids[int((k + .5) * len(ids) / n)] for k in range(n)]; print(c, len(ids), 'people ->', pick, flush=True)
for p in pick:
    for f in ('mr', 'ct', 'mask'):
        o = os.path.join(out, f'{p}_{f}.nii.gz'); s = z.getinfo(f'Task1/brain/{p}/{f}.nii.gz').file_size
        if os.path.exists(o) and os.path.getsize(o) == s: continue
        with z.open(f'Task1/brain/{p}/{f}.nii.gz') as a, open(o + '.part', 'wb') as b: b.write(a.read())
        os.replace(o + '.part', o)
    print('got', p, flush=True)
