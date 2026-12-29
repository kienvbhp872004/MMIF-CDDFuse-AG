"""Bộ ảnh thứ hai ngoài Harvard (báo cáo, mục 5.5). Chạy trên Kaggle (CPU, có internet), xem make_data_kernel.py.

    python build_set2.py train|seal SRC OUT PALETTE.npy [STILL]

train: người để train thêm (120 người SynthRAD, 37 người Monash), 5 lát mỗi người, một nửa số lát tô đen nền
seal : người niêm phong để thử (30 người SynthRAD khác, 20 người Munich), 3 lát mỗi người, dựng như build_set.py
STILL: thư mục có sub-NN_PET.nii.gz của ds002898 (kết quả của pet_tinh_ds002898.py)
"""
import csv, glob, gzip, io, json, os, re, struct, subprocess, sys, time, urllib.parse, urllib.request, zipfile
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, binary_fill_holes, binary_opening, gaussian_filter, map_coordinates
from scipy.spatial.transform import Rotation
from nii import load, load_pet
from remote_zip import Web

MODE, SRC, OUT, PALETTE = sys.argv[1:5]
STILL = sys.argv[5] if len(sys.argv) > 5 else ''
DEPTH = (30, 50, 70, 90, 110) if MODE == 'train' else (50, 70, 90)      # mm dưới đỉnh đầu
ZENODO = 'https://zenodo.org/records/7260705/files/Task1.zip?download=1'
S3 = 'https://s3.amazonaws.com/openneuro.org'
P = np.load(PALETTE).astype(int); _y = P[-1]; P = P[:-1]                 # thang 128 màu, như build_set.py
_k = int(np.argmin(np.abs(P[:-1] - _y).max(1) + np.abs(P[1:] - _y).max(1))) + 1; P = np.insert(P, _k, _y, 0)
assert np.abs(np.diff(P, axis=0)).max() <= 10 and len(P) == 128


# ---------------------------------------------------------------- tải
def get(url, path, tries=4):
    if os.path.exists(path): return
    for i in range(tries):
        try: urllib.request.urlretrieve(url, path + '.part'); os.replace(path + '.part', path); return
        except Exception:
            if i == tries - 1: raise
            time.sleep(5 * (i + 1))


def keys(prefix):
    q = urllib.parse.urlencode({'list-type': 2, 'prefix': prefix, 'max-keys': 1000})
    return re.findall(r'<Key>([^<]*)</Key>', urllib.request.urlopen(f'{S3}?{q}', timeout=60).read().decode())


def people(ids):
    """Chọn theo thứ tự danh sách, không nhìn ảnh. first: 10 người của mục 8.19; seal: 10 người cách đều trong phần còn lại; train: còn lại."""
    first = [ids[int((k + .5) * len(ids) / 10)] for k in range(10)]; rest = [i for i in ids if i not in first]
    seal = [rest[int((k + .5) * len(rest) / 10)] for k in range(10)]
    return first, seal, [i for i in rest if i not in seal]


def still(nii, js, out):
    """Trung bình 30 phút cuối của PET động, tính theo độ dài khung."""
    j = json.load(urllib.request.urlopen(js, timeout=60)); t, w = np.array(j['FrameTimesStart'], float), np.array(j['FrameDuration'], float); use = t >= t[-1] + w[-1] - 1800 - 1e-6
    tmp = out + '.dyn'; get(nii, tmp); D = {4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 512: 'u2'}
    with gzip.open(tmp, 'rb') as f:
        h = f.read(352); e = '<' if struct.unpack('<i', h[:4])[0] == 348 else '>'; dim = struct.unpack(e + '8h', h[40:56]); dt = np.dtype(e + D[struct.unpack(e + 'h', h[70:72])[0]])
        f.read(int(struct.unpack(e + 'f', h[108:112])[0]) - 352); n = int(np.prod(dim[1:4])); tot = np.zeros(n); assert dim[4] == len(t), (dim, len(t))
        for i in range(dim[4]):
            b = f.read(n * dt.itemsize); assert len(b) == n * dt.itemsize
            if use[i]: tot += w[i] * np.frombuffer(b, dt)
    a = np.clip(tot / w[use].sum(), 0, None); m = a.max(); g = bytearray(h[:352]); struct.pack_into(e + '8h', g, 40, 3, *dim[1:4], 1, 1, 1, 1); struct.pack_into(e + '2h', g, 70, 4, 16); struct.pack_into(e + 'f', g, 108, 352.); struct.pack_into(e + '2f', g, 112, m / 32000, 0.)
    with gzip.open(out + '.part', 'wb') as o: o.write(bytes(g) + (a / m * 32000).round().astype(e + 'i2').tobytes())
    os.replace(out + '.part', out); os.remove(tmp); return f'{int(use.sum())} khung, {w[use].sum():.0f} giây, cỡ {dim[1:4]}, điểm ảnh {np.round(struct.unpack(e + "3f", h[80:92]), 3)}'


# ---------------------------------------------------------------- cắt lát (giống build_set.py)
def cut(a, A, z, c, thick, T=np.eye(4)):
    v = np.arange(256) - 127.5; Y, X = np.meshgrid(c[1] - v, c[0] + v, indexing='ij'); s = 0
    for d in range(-(thick // 2), thick // 2 + 1):
        I = np.linalg.inv(A) @ T @ np.stack([X.ravel(), Y.ravel(), np.full(X.size, z + d), np.ones(X.size)]); s = s + map_coordinates(a, I[:3], order=1, cval=0.0).reshape(256, 256)
    return s / (2 * (thick // 2) + 1)


def box(m, A):
    I = np.argwhere(m); W = (A @ np.c_[I, np.ones(len(I))].T)[:3]; z = np.round(W[2]).astype(int); u, n = np.unique(z, return_counts=True)
    vox = abs(np.linalg.det(A[:3, :3])); top = u[n * vox > 2000].max(); s = W[:, (z < top - 40) & (z > top - 100)]; return (s.min(1) + s.max(1)) / 2, top


def boxed(a, b):
    m = binary_opening((a > .05) | (b > .05), iterations=2); col = np.where(m.any(0))[0]; return len(col) == 0 or np.bincount(m.argmax(0)[col]).max() >= 70


u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8)
head2d = lambda a: binary_dilation(binary_fill_holes(gaussian_filter(a * 255, 1.5) > 20), iterations=2)       # vùng đầu trên lát MRI, để tô đen nền
colour = lambda b: P[np.clip(np.round(b * 127), 0, 127).astype(int)].astype(np.uint8)


def save(img, *p): f = os.path.join(OUT, *p); os.makedirs(os.path.dirname(f), exist_ok=True); Image.fromarray(img).save(f)


def one_ct(p):
    d = f'{SRC}/synthrad'; m, A, _ = load(f'{d}/{p}_mask.nii.gz'); m = m > 0; M, B, _ = load(f'{d}/{p}_mr.nii.gz'); C, D, _ = load(f'{d}/{p}_ct.nii.gz'); assert np.allclose(A, B, atol=1e-3) and np.allclose(A, D, atol=1e-3) and M.shape == C.shape == m.shape
    c, top = box(m, A); lo, hi = np.percentile(M[m], (1, 99.5)); case = {'A': 1, 'B': 2, 'C': 3}[p[2]] * 1000 + int(p[3:]); L, R = [], []
    full = np.clip((M - lo) / (hi - lo), 0, 1); M = np.where(m, full, 0); C = np.where(m, np.clip(C / 80, 0, 1), 0)
    for i, d in enumerate(DEPTH):
        a, b, n = cut(M, A, top - d, c, 5), cut(C, A, top - d, c, 5), f'{case}{d:03d}.png'
        if (a > .05).sum() < 6000 or (b > .05).sum() < 6000: L.append(f'{p} {d} ngoài vùng chụp'); continue
        if boxed(a, b): L.append(f'{p} {d} khối xóa mặt lẹm vào đầu'); continue
        black = MODE == 'seal' or (case + i) % 2 == 1; a = a if black else cut(full, A, top - d, c, 5)
        save(u8(a), 'CT-MRI', 'MRI', n); save(u8(b), 'CT-MRI', 'CT', n); R.append(['CT-MRI', n, 'SynthRAD2023', p, f'bệnh viện {p[2]}', d, 'đen' if black else 'tự nhiên'])
    return L, R


def one_pet(w):
    k = w[1:]; where, base = {'m': ('monash', 4000), 'n': ('monash2', 5000), 't': ('tum', 6000)}[w[0]]; al = json.load(open(f'{SRC}/align_{MODE}.json'))[w]
    Q, B, _ = load_pet(f'{SRC}/monash2/sub-{k}_PET.nii.gz' if w[0] == 'n' else f'{SRC}/{where}/s{k}_PET.nii.gz'); Q = Q.mean(-1) if Q.ndim == 4 else Q; M, A, _ = load(f'{SRC}/{where}/s{k}_T1.nii.gz')
    p, c0 = np.array(al['p']), np.array(al['c']); T = np.eye(4); T[:3, :3] = Rotation.from_euler('xyz', p[:3], degrees=True).as_matrix(); T[:3, 3] = c0 + p[3:] - T[:3, :3] @ c0
    head = M > .12 * np.percentile(M, 99.5); c, top = box(head, A); lo, hi = np.percentile(M, 1), np.percentile(M[head], 99.5); top_pet = np.percentile(Q[Q > .25 * Q.max()], 99.5); case = base + int(k); L, R = [], []
    M = np.clip((M - lo) / (hi - lo), 0, 1); Q = np.clip(Q / top_pet, 0, 1); src = {'m': 'OpenNeuro ds003382', 'n': 'OpenNeuro ds002898', 't': 'OpenNeuro ds004513'}[w[0]]
    for i, d in enumerate(DEPTH):
        a, b, n = cut(M, A, top - d, c, 1), cut(Q, B, top - d, c, 5, T), f'{case}{d:03d}.png'
        if boxed(a, b): L.append(f'{w} {d} khối xóa mặt lẹm vào đầu'); continue
        h = head2d(a); dark = lambda: (np.where(h, a, 0), colour(b) * h[..., None].astype(np.uint8))
        black = MODE == 'train' and (case + i) % 2 == 1; x, y = dark() if black else (a, colour(b))
        save(u8(x), 'PET-MRI', 'MRI', n); save(y, 'PET-MRI', 'PET', n); R.append(['PET-MRI', n, src, f'sub-{k}', 'Munich' if w[0] == 't' else 'Monash', d, 'đen' if black else 'tự nhiên'])
        if MODE == 'seal': x, y = dark(); save(u8(x), 'nen_den', 'PET-MRI', 'MRI', n); save(y, 'nen_den', 'PET-MRI', 'PET', n)
    return L, R


# ---------------------------------------------------------------- từng người
def do_ct(p):
    try:
        for f in ('mr', 'ct', 'mask'):
            o = f'{SRC}/synthrad/{p}_{f}.nii.gz'
            if not os.path.exists(o):
                with ZIP().open(f'Task1/brain/{p}/{f}.nii.gz') as a, open(o + '.part', 'wb') as b: b.write(a.read())
                os.replace(o + '.part', o)
        r = one_ct(p); [os.remove(f'{SRC}/synthrad/{p}_{f}.nii.gz') for f in ('mr', 'ct', 'mask')]; return r
    except Exception as e: return [f'{p} HỎNG {type(e).__name__}: {e}'], []


_zip = None
def ZIP():
    global _zip
    if _zip is None: _zip = zipfile.ZipFile(io.BufferedReader(Web(ZENODO), 1 << 20))
    return _zip


def do_pet(w):
    try:
        k = w[1:]
        if w[0] == 'n': get(f'{S3}/ds002898/sub-{k}/anat/sub-{k}_T1w.nii.gz', f'{SRC}/monash2/s{k}_T1.nii.gz'); os.path.exists(f'{SRC}/monash2/sub-{k}_PET.nii.gz') or os.symlink(f'{STILL}/sub-{k}_PET.nii.gz', f'{SRC}/monash2/sub-{k}_PET.nii.gz'); note = ''
        elif w[0] == 'm':
            K = keys(f'ds003382/sub-{k}/'); get(f'{S3}/' + [x for x in K if 'T1w.nii.gz' in x][0], f'{SRC}/monash/s{k}_T1.nii.gz'); get(f'{S3}/' + [x for x in K if re.search('rec-acstat.*pet.nii.gz', x)][0], f'{SRC}/monash/s{k}_PET.nii.gz'); note = ''
        else:
            b = f'{S3}/ds004513/sub-s0{k}/ses-open'; q = f'sub-s0{k}_ses-open'; get(f'{b}/anat/{q}_T1w.nii.gz', f'{SRC}/tum/s{k}_T1.nii.gz'); note = still(f'{b}/pet/{q}_task-rest_pet.nii.gz', f'{b}/pet/{q}_task-rest_pet.json', f'{SRC}/tum/s{k}_PET.nii.gz')
        return f'{w} tải xong {note}'
    except Exception as e: return f'{w} HỎNG {type(e).__name__}: {e}'


def main():
    t0 = time.time(); log = []; say = lambda s: (log.append(s), print(f'[{(time.time() - t0) / 60:5.1f} phút]', s, flush=True))
    for d in ('synthrad', 'monash', 'monash2', 'tum'): os.makedirs(f'{SRC}/{d}', exist_ok=True)
    os.makedirs(OUT, exist_ok=True); rows = []
    names = [i.filename for i in ZIP().infolist()]; CT = []
    for h in 'ABC':
        first, seal, train = people(sorted({n.split('/')[2] for n in names if n.startswith(f'Task1/brain/1B{h}') and n.count('/') >= 3})); pick = train if MODE == 'train' else seal; CT += pick; say(f'bệnh viện {h}: {len(first)} người của 8.19, {len(seal)} niêm phong {seal}, {len(train)} train')
    globals()['_zip'] = None
    if MODE == 'train': PET = [f'm{k:02d}' for k in (2, 5, 6, 7, 8, 10, 12, 13, 14, 16)] + [f'n{k:02d}' for k in range(1, 28)]
    else: PET = [f't{k:02d}' for k in (3, 7, 12, 14, 17, 20, 23, 25, 26, *range(28, 39))]
    with Pool(4) as p:
        for r in p.imap_unordered(do_pet, PET): say(r)
        for i in p.imap_unordered(do_ct, CT, chunksize=4): [say(s) for s in i[0]]; rows += i[1]
    say(f'CT: {len(rows)} lát của {len({r[3] for r in rows})} người')
    if MODE == 'train' and os.path.exists(f'{HERE}/align_pet.json'): json.dump(json.load(open(f'{HERE}/align_pet.json')), open(f'{SRC}/align_train.json', 'w'))      # như 8.19
    else:
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1'); J = [subprocess.Popen([sys.executable, f'{HERE}/align_pet.py', SRC, f'{SRC}/al_{i}.json', *PET[i::4]], env=env, stdout=subprocess.PIPE, text=True) for i in range(4)]
        for j in J: [say(s) for s in j.communicate()[0].splitlines()]
        json.dump({k: v for f in glob.glob(f'{SRC}/al_*.json') for k, v in json.load(open(f)).items()}, open(f'{SRC}/align_{MODE}.json', 'w'))
    with Pool(4) as p:
        for L, R in p.imap_unordered(one_pet, PET): [say(s) for s in L]; rows += R
    rows.sort(); say(f'PET: {sum(r[0] == "PET-MRI" for r in rows)} lát của {len({r[1][:4] for r in rows if r[0] == "PET-MRI"})} người')
    with open(f'{OUT}/nguon_{MODE}.csv', 'w', newline='', encoding='utf-8-sig') as f: csv.writer(f).writerows([['loai', 'file', 'bo_du_lieu', 'benh_nhan', 'noi_chup', 'mm_duoi_dinh_dau', 'nen']] + rows)
    json.dump(json.load(open(f'{SRC}/align_{MODE}.json')), open(f'{OUT}/align_{MODE}.json', 'w'), indent=0); open(f'{OUT}/log.txt', 'w', encoding='utf-8').write('\n'.join(log))
    for t in ('CT', 'PET'):                                              # tờ ảnh xem nhanh: lát 70 mm của mọi người
        g = lambda p: np.asarray(Image.open(p).convert('RGB').crop((24, 8, 232, 248)).resize((104, 120))); F = sorted(glob.glob(f'{OUT}/{t}-MRI/{t}/*070.png')); c = [np.vstack([g(f), g(f.replace(f'{t}-MRI/{t}', f'{t}-MRI/MRI')), (g(f) // 2 + g(f.replace(f'{t}-MRI/{t}', f'{t}-MRI/MRI')) // 2)]) for f in F]
        if c: c += [np.zeros_like(c[0])] * (-len(c) % 20); Image.fromarray(np.vstack([np.hstack(c[i:i + 20]) for i in range(0, len(c), 20)])).save(f'{OUT}/xem_{t}.png')
    say('XONG')


if __name__ == '__main__': main()
