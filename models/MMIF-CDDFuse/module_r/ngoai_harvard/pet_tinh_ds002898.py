# Average the last 30 minutes of each dynamic FDG-PET scan of OpenNeuro ds002898 (Monash rsPET-MR, CC0) into one still volume.
import gzip, json, os, re, struct, sys, time, traceback, urllib.request
from multiprocessing import Pool
import numpy as np
B = 'https://s3.amazonaws.com/openneuro.org/'; OUT = '/kaggle/working'; T = {2: 'u1', 4: 'i2', 8: 'i4', 16: 'f4', 64: 'f8', 512: 'u2', 768: 'u4'}
def one(n):
    t0 = time.time(); s = f'sub-{n:02d}'; tmp = f'/tmp/{s}.nii.gz'
    try:
        x = urllib.request.urlopen(f'{B}?list-type=2&prefix=ds002898/{s}/pet/&max-keys=50', timeout=60).read().decode()
        k = [a for a in re.findall(r'<Key>([^<]*)</Key>', x) if a.endswith('_pet.nii.gz')][0]
        for tr in range(3):
            try: urllib.request.urlretrieve(B + k, tmp); break
            except Exception:
                if tr == 2: raise
                time.sleep(10)
        js = json.load(urllib.request.urlopen(B + k.replace('.nii.gz', '.json'), timeout=60)); dur = js.get('FrameDuration') or []
        with gzip.open(tmp, 'rb') as f:
            h = f.read(352); e = '<' if struct.unpack('<i', h[:4])[0] == 348 else '>'
            dim = struct.unpack(e + '8h', h[40:56]); dt = np.dtype(e + T[struct.unpack(e + 'h', h[70:72])[0]]); off = int(struct.unpack(e + 'f', h[108:112])[0]); f.read(off - 352)
            sh = dim[1:4]; nt = dim[4]; size = int(np.prod(sh)) * dt.itemsize; sec = float(np.mean(dur)) if len(dur) else 16.0; keep = min(nt, int(round(1800 / sec))); tot = np.zeros(int(np.prod(sh)), np.float64); got = 0
            for i in range(nt):
                b = f.read(size)
                if len(b) < size: break
                if i >= nt - keep: tot += np.frombuffer(b, dt); got += 1
        a = tot / got; m = a.max(); g = bytearray(h[:352]); struct.pack_into(e + '8h', g, 40, 3, *sh, 1, 1, 1, 1); struct.pack_into(e + '2h', g, 70, 4, 16); struct.pack_into(e + 'f', g, 108, 352.0); struct.pack_into(e + '2f', g, 112, m / 32000, 0.0)
        with gzip.open(f'{OUT}/{s}_PET.nii.gz', 'wb') as o: o.write(bytes(g) + (a / m * 32000).round().astype(e + 'i2').tobytes())
        os.remove(tmp); return f'{s}: {nt} frames of {sec:.0f} s, averaged the last {got}, shape {sh}, {time.time() - t0:.0f} s'
    except Exception: return f'{s}: FAILED ' + traceback.format_exc()[-300:]
if __name__ == '__main__':
    t0 = time.time(); L = []
    with Pool(3) as p:
        for r in p.imap_unordered(one, range(1, 28)): L.append(r); print(r, flush=True)
    open(f'{OUT}/log.txt', 'w').write('\n'.join(sorted(L))); print('all done', round(time.time() - t0), 's')
