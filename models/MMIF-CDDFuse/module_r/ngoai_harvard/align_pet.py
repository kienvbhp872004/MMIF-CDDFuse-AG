"""align_pet.py SRC OUT.json WHO... : rigid shift/rotation that puts each PET scan on the same person's MRI (normalised mutual information).
Same treatment for all 37 people, decided before any fusion model was run on them. WHO = m02 (ds003382), n01 (ds002898) or t03 (ds004513, folder tum)."""
import sys, os, json, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np; from nii import load, load_pet; from scipy.ndimage import map_coordinates, gaussian_filter; from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
src, out = sys.argv[1:3]
def grid(c, half, step):
    v = np.arange(-half, half + .1, step); return np.stack(np.meshgrid(v, v, v, indexing='ij')).reshape(3, -1)
def sample(a, A, W): I = np.linalg.inv(A); return map_coordinates(a, I[:3, :3] @ W + I[:3, 3:], order=1, cval=0.0)
def nmi(p, G, c, a, Q, B, n=32):                          # p = 3 angles (deg), 3 shifts (mm): the MRI point x shows the PET value at R(x-c)+c+t
    W = Rotation.from_euler('xyz', p[:3], degrees=True).as_matrix() @ G + (c + p[3:])[:, None]; b = np.clip(sample(Q, B, W), 0, .9999) * n
    i = b.astype(int); w = b - i; h = np.bincount(a * (n + 1) + i, 1 - w, n * (n + 1)) + np.bincount(a * (n + 1) + i + 1, w, n * (n + 1)); h = h.reshape(n, n + 1); h /= h.sum()
    e = lambda q: -(q[q > 0] * np.log(q[q > 0])).sum(); return -(e(h.sum(0)) + e(h.sum(1))) / e(h.ravel())
res = {}
for w in sys.argv[3:]:
    t0 = time.time(); k = w[1:]; where = {'m': 'monash', 'n': 'monash2', 't': 'tum'}[w[0]]
    M, A, _ = load(f'{src}/{where}/s{k}_T1.nii.gz'); Q, B, _ = load_pet(f'{src}/monash2/sub-{k}_PET.nii.gz' if w[0] == 'n' else f'{src}/{where}/s{k}_PET.nii.gz'); Q = Q.mean(-1) if Q.ndim == 4 else Q
    M = gaussian_filter(M, 2 / np.sqrt((A[:3, :3] ** 2).sum(0))); Q = gaussian_filter(Q, 1 / np.sqrt((B[:3, :3] ** 2).sum(0))); M = np.clip(M / np.percentile(M, 99.5), 0, .9999); Q = np.clip(Q / np.percentile(Q[Q > .25 * Q.max()], 99.5), 0, .9999)
    head = M > .12; I = np.argwhere(head[::4, ::4, ::4]) * 4; W = (A @ np.c_[I, np.ones(len(I))].T)[:3]; top = np.percentile(W[2], 99.8); c = np.array([W[0].mean(), W[1].mean(), top - 75.])   # upper 150 mm of the head
    best = None
    for step, starts in ((8., [np.array([0, 0, 0, 0, 0, z]) for z in (-24., -12., 0., 12., 24.)]), (4., None)):
        G = grid(c, 84, step); a = (sample(M, A, G + c[:, None]) * 32).astype(int); f = lambda p: nmi(p, G, c, a, Q, B)
        for s in starts or [best.x]:
            r = minimize(f, s, method='Powell', options=dict(xtol=.05 if step < 5 else .3, ftol=1e-5 if step < 5 else 1e-4, maxiter=6)); best = r if best is None or r.fun < best.fun or not starts else best
    z = f(np.zeros(6)); res[w] = dict(p=best.x.round(3).tolist(), c=c.round(2).tolist(), before=round(-z, 4), after=round(-best.fun, 4)); print(w, 'góc', best.x[:3].round(1), 'dịch mm', best.x[3:].round(1), 'NMI %.4f -> %.4f' % (-z, -best.fun), '%.0fs' % (time.time() - t0), flush=True)
    json.dump(res, open(out, 'w'))
