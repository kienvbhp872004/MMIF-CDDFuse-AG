"""Diagnosis only: how bright is the empty background of the DSPFusion pictures, and what do the metrics become when it is set back to black.
   nen.py IN OUT        IN = output folder of chay_dsp.py test, OUT = the same pictures with a black background"""
import sys, numpy as np; from pathlib import Path; from PIL import Image
R = Path(__file__).resolve().parents[3] / 'data/test_split'; g = lambda p: np.array(Image.open(p).convert('RGB'))
for c, ms in (('chinh', ('CT', 'PET', 'SPECT')), ('ct_doi', ('CT',))):
    for m in ms:
        L, A = [], []
        for p in sorted((Path(sys.argv[1]) / c / m).glob('*.png')):
            f = g(p); k = (g(R / f'{m}-MRI/MRI' / p.name).max(2) <= 2) & (g(R / f'{m}-MRI' / m / p.name).max(2) <= 2); L.append(f[k].mean()); A.append(k.mean()); f = f.copy(); f[k] = 0; o = Path(sys.argv[2]) / c / m / p.name; o.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(f).save(o)
        print(c, m, f'both sources black on {100 * np.mean(A):.0f}% of the picture; DSPFusion shows grey level {np.mean(L):.1f} there')
