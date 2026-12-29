# small NIfTI-1 reader and resampler (numpy + scipy only)
import gzip, struct, numpy as np
from scipy.ndimage import map_coordinates
T = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 256: 'i1', 512: 'u2', 768: 'u4'}
def load(p):
    b = gzip.open(p, 'rb').read() if str(p).endswith('.gz') else open(p, 'rb').read()
    e = '<' if struct.unpack('<i', b[:4])[0] == 348 else '>'
    dim = struct.unpack(e + '8h', b[40:56]); dt = struct.unpack(e + 'h', b[70:72])[0]; pix = struct.unpack(e + '8f', b[76:108])
    off = int(struct.unpack(e + 'f', b[108:112])[0]); sl, it = struct.unpack(e + '2f', b[112:120]); q, s = struct.unpack(e + '2h', b[252:256])
    sh = [d for d in dim[1:1 + dim[0]]]; n = int(np.prod(sh))
    a = np.frombuffer(b, e + T[dt], n, off).reshape(sh, order='F').astype(np.float32)
    if sl not in (0,) and np.isfinite(sl): a = a * sl + it
    if s > 0: A = np.vstack([np.array(struct.unpack(e + '12f', b[280:328])).reshape(3, 4), [0, 0, 0, 1]])
    elif q > 0:
        qb, qc, qd, x, y, z = struct.unpack(e + '6f', b[256:280]); qa = np.sqrt(max(0, 1 - qb*qb - qc*qc - qd*qd)); f = -1 if pix[0] < 0 else 1
        R = np.array([[qa*qa+qb*qb-qc*qc-qd*qd, 2*(qb*qc-qa*qd), 2*(qb*qd+qa*qc)], [2*(qb*qc+qa*qd), qa*qa+qc*qc-qb*qb-qd*qd, 2*(qc*qd-qa*qb)], [2*(qb*qd-qa*qc), 2*(qc*qd+qa*qb), qa*qa+qd*qd-qb*qb-qc*qc]])
        A = np.eye(4); A[:3, :3] = R * np.array([pix[1], pix[2], f * pix[3]]); A[:3, 3] = x, y, z
    else: A = np.diag([pix[1], pix[2], pix[3], 1.0])
    return a, A, dict(shape=sh, pix=[round(float(v), 3) for v in pix[1:4]], sform=s, qform=q)
def load_pet(p):
    # sub-24 of ds002898: the file says 2.086 mm pixels, the 26 others (same scanner, same 344x344x127 matrix) 1.391 mm; with 2.086 the head is 1.5 times as wide as on the person's own MRI
    a, A, i = load(p)
    if a.shape[:3] == (344, 344, 127) and abs(abs(A[0, 0]) - 2.086) < .01: A[:2] = A[:2] / 1.5; print(p.replace('\\', '/').split('/')[-1], 'pixel size 2.086 -> 1.391 mm')
    return a, A, i
def axial(a, A, z, size=256, mm=1.0, c=(0, 0), order=1):
    # one axial slice at world height z, nose up, patient's right on the left of the picture (radiological view)
    v = (np.arange(size) - (size - 1) / 2) * mm
    X, Y = np.meshgrid(c[0] - v * -1, c[1] - v)          # columns: x from -R.. ; rows: anterior first
    X = c[0] - v[None, :].repeat(size, 0)                 # left of picture = +x? fixed below by RAS convention
    P = np.stack([X.ravel(), Y.ravel(), np.full(X.size, z), np.ones(X.size)]); I = np.linalg.inv(A) @ P
    return map_coordinates(a, I[:3], order=order, cval=float(a.min())).reshape(size, size)
def centre(a, A, thr):
    I = np.argwhere(a[::4, ::4, ::4] > thr) * 4; W = (A @ np.c_[I, np.ones(len(I))].T)[:3]; return W.min(1), W.max(1), W.mean(1)
