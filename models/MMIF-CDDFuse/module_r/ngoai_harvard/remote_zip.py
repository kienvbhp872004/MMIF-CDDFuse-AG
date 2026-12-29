# remote_zip.py URL OUTDIR PATTERN... : read a zip on the web with range requests and extract only matching members
import io, sys, re, zipfile, urllib.request, os, time
class Web(io.RawIOBase):
    def __init__(s, url, block=1 << 20):
        s.url, s.pos, s.block, s.cache, s.got = url, 0, block, {}, 0
        r = urllib.request.Request(url, headers={'Range': 'bytes=0-0', 'User-Agent': 'python-urllib'})
        with urllib.request.urlopen(r, timeout=60) as f:
            if f.status != 206: raise SystemExit('server does not support ranges')
            s.size = int(f.headers['Content-Range'].split('/')[1])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else s.pos + o if w == 1 else s.size + o; return s.pos
    def fetch(s, a, b):
        for k in range(4):
            try:
                r = urllib.request.Request(s.url, headers={'Range': f'bytes={a}-{b-1}', 'User-Agent': 'python-urllib'})
                with urllib.request.urlopen(r, timeout=90) as f: d = f.read()
                s.got += len(d); return d
            except Exception as e:
                if k == 3: raise
                time.sleep(3 * (k + 1))
    def readinto(s, buf):
        n = min(len(buf), s.size - s.pos)
        if n <= 0: return 0
        if n > s.block: d = s.fetch(s.pos, s.pos + n)
        else:
            i = s.pos // s.block
            if i not in s.cache:
                if len(s.cache) > 24: s.cache.pop(next(iter(s.cache)))
                s.cache[i] = s.fetch(i * s.block, min(s.size, (i + 1) * s.block))
            o = s.pos - i * s.block; d = s.cache[i][o:o + n]
        buf[:len(d)] = d; s.pos += len(d); return len(d)
if __name__ == '__main__':
    url, out, pats = sys.argv[1], sys.argv[2], sys.argv[3:]
    w = Web(url); print('zip size GB', round(w.size / 1e9, 2))
    z = zipfile.ZipFile(io.BufferedReader(w, 1 << 20)); I = z.infolist(); print('members', len(I))
    if not pats:
        for i in I[:12]: print('  ', i.filename, round(i.file_size / 1e6, 1), 'MB')
        b = [i for i in I if '/brain/' in i.filename]; ids = sorted({i.filename.split('/')[2] for i in b if i.filename.count('/') >= 3})
        print('brain folders', len(ids), ids[:3], '...', ids[-3:], '| brain part GB', round(sum(i.compress_size for i in b) / 1e9, 2))
        from collections import Counter; print('by centre', Counter(x[:3] for x in ids))
    for i in I:
        if any(re.search(p, i.filename) for p in pats) and not i.is_dir():
            name = re.sub(r'[^A-Za-z0-9_.-]', '_', i.filename.replace('Task1/brain/', '')); 
            with z.open(i) as f, open(os.path.join(out, name), 'wb') as g:
                while True:
                    d = f.read(4 << 20)
                    if not d: break
                    g.write(d)
            print('got', name, round(i.file_size / 1e6, 1), 'MB')
    print('downloaded MB', round(w.got / 1e6, 1))
