# build_set.py SRC OUT PALETTE.npy : cut the downloaded volumes into 256x256 slices laid out like data/test_split
import sys, os, csv, glob, re, json; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from nii import load, load_pet; from PIL import Image
from scipy.ndimage import map_coordinates, binary_opening
src, out, pal = sys.argv[1:4]; DEPTH = (50, 70, 90)      # mm below the top of the head, fixed before looking at any result
P = np.load(pal).astype(int); y = P[-1]; P = P[:-1]       # one colour (pure yellow) was left at the end of the chain: put it back between its neighbours
k = int(np.argmin(np.abs(P[:-1] - y).max(1) + np.abs(P[1:] - y).max(1))) + 1; P = np.insert(P, k, y, 0); assert np.abs(np.diff(P, axis=0)).max() <= 10, 'palette not smooth'
def cut(a, A, z, c, thick, T=np.eye(4)):                  # mean over `thick` mm around height z, 1 mm pixels, nose up, patient's right on the left; T moves a point of the MRI to the same point of this scan
    v = np.arange(256) - 127.5; Y, X = np.meshgrid(c[1] - v, c[0] + v, indexing='ij'); s = 0
    for d in range(-(thick // 2), thick // 2 + 1):
        I = np.linalg.inv(A) @ T @ np.stack([X.ravel(), Y.ravel(), np.full(X.size, z + d), np.ones(X.size)])
        s = s + map_coordinates(a, I[:3], order=1, cval=0.0).reshape(256, 256)
    return s / (2 * (thick // 2) + 1)
def box(m, A):                                            # head box in world mm and height of the top of the head
    I = np.argwhere(m); W = (A @ np.c_[I, np.ones(len(I))].T)[:3]; z = np.round(W[2]).astype(int); u, n = np.unique(z, return_counts=True)
    vox = abs(np.linalg.det(A[:3, :3])); top = u[n * vox > 2000].max(); s = W[:, (z < top - 40) & (z > top - 100)]
    return (s.min(1) + s.max(1)) / 2, top
def boxed(a, b):                                          # face removed with a box: a long straight front edge (natural heads: at most 40 px, boxes: 97 px or more)
    m = binary_opening((a > .05) | (b > .05), iterations=2); col = np.where(m.any(0))[0]; return np.bincount(m.argmax(0)[col]).max() >= 70
def save(img, *p): f = os.path.join(out, *p); os.makedirs(os.path.dirname(f), exist_ok=True); Image.fromarray(img).save(f)
u8 = lambda x: np.clip(np.round(x * 255), 0, 255).astype(np.uint8); rows = []
only = sys.argv[4] if len(sys.argv) > 4 else ''
from scipy.spatial.transform import Rotation
AL = json.load(open(f'{src}/align_pet.json')) if os.path.exists(f'{src}/align_pet.json') else {}      # align_pet.py: the PET scan and the MRI of one person are minutes apart, heads move
def move(w): p, c = np.array(AL[w]['p']), np.array(AL[w]['c']); R = Rotation.from_euler('xyz', p[:3], degrees=True).as_matrix(); T = np.eye(4); T[:3, :3] = R; T[:3, 3] = c + p[3:] - R @ c; return T
for f in sorted(glob.glob(f'{src}/synthrad/1B*_mask.nii.gz')):
    p = os.path.basename(f)[:6]
    if only and only not in p or not os.path.exists(f'{src}/synthrad/{p}_ct.nii.gz') or not os.path.exists(f'{src}/synthrad/{p}_mr.nii.gz'): continue
    m, A, _ = load(f); m = m > 0; M, B, _ = load(f'{src}/synthrad/{p}_mr.nii.gz'); C, D, _ = load(f'{src}/synthrad/{p}_ct.nii.gz'); assert np.allclose(A, B, atol=1e-3) and np.allclose(A, D, atol=1e-3) and M.shape == C.shape == m.shape
    c, top = box(m, A); lo, hi = np.percentile(M[m], (1, 99.5)); case = {'A': 1, 'B': 2, 'C': 3}[p[2]] * 1000 + int(p[3:])
    M = np.where(m, np.clip((M - lo) / (hi - lo), 0, 1), 0); C = np.where(m, np.clip(C / 80, 0, 1), 0)      # CT: brain window, 0..80 HU
    for d in DEPTH:
        a, b = cut(M, A, top - d, c, 5), cut(C, A, top - d, c, 5); n = f'{case}{d:03d}.png'
        if (a > .05).sum() < 6000 or (b > .05).sum() < 6000: print('skip', p, d, 'outside the scan'); continue
        if boxed(a, b): print('skip', p, d, 'face box cuts the head'); continue
        save(u8(a), 'CT-MRI', 'MRI', n); save(u8(b), 'CT-MRI', 'CT', n); rows.append(['CT-MRI', n, 'SynthRAD2023', p, f'bệnh viện {p[2]}', d])
for f in sorted(glob.glob(f'{src}/monash/s*_PET.nii.gz')) + sorted(glob.glob(f'{src}/monash2/sub-*_PET.nii.gz')):
    two = 'monash2' in f.replace(os.sep, '/').split('/')[-2]; p = ('s' + os.path.basename(f)[4:6]) if two else os.path.basename(f)[:3]
    if only and only not in p: continue
    Q, B, _ = load_pet(f); Q = Q.mean(-1) if Q.ndim == 4 else Q; M, A, _ = load(f"{src}/{'monash2' if two else 'monash'}/{p}_T1.nii.gz")
    head = M > .12 * np.percentile(M, 99.5); c, top = box(head, A); lo, hi = np.percentile(M, 1), np.percentile(M[head], 99.5); top_pet = np.percentile(Q[Q > .25 * Q.max()], 99.5); case = (5000 if two else 4000) + int(p[1:])
    M = np.clip((M - lo) / (hi - lo), 0, 1); Q = np.clip(Q / top_pet, 0, 1)
    for d in DEPTH:
        a, b = cut(M, A, top - d, c, 1), cut(Q, B, top - d, c, 5, move(('n' if two else 'm') + p[1:])); n = f'{case}{d:03d}.png'
        if boxed(a, b): print('skip', p, d, 'face box cuts the head'); continue
        save(u8(a), 'PET-MRI', 'MRI', n); save(P[np.clip(np.round(b * 127), 0, 127).astype(int)].astype(np.uint8), 'PET-MRI', 'PET', n); rows.append(['PET-MRI', n, f"OpenNeuro {'ds002898' if two else 'ds003382'} (Monash)", f'sub-{p[1:]}', 'Monash', d])
with open(os.path.join(out, 'nguon.csv' if not only else f'nguon_{only}.csv'), 'w', newline='', encoding='utf-8-sig') as fh: csv.writer(fh).writerows([['loai', 'file', 'bo_du_lieu', 'benh_nhan', 'noi_chup', 'mm_duoi_dinh_dau']] + rows)
print(len(rows), 'pairs')
