"""CDDFuse's own decoder can add a source image right before its sigmoid (net.py, Restormer_Decoder.forward). The official medical weights
switch this off (None). Turn it back on with a FIXED amount and score the 72 held-out slices of group 1 (criteria.py = the repo's 8 metrics).

    python results_v2/phase2/module_r/refine_cong_co_dinh.py CDDFuse_MIF.pth"""
import sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
from PIL import Image
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'models/MMIF-CDDFuse/module_r'))
import evaluate_module_r as E
from module_r import CDDFuseR, SUM, Balanced, MODALS
from criteria import all_criteria, merge_l, NAMES
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
net = CDDFuseR(SUM).to(dev).eval(); net.load(torch.load(sys.argv[1], map_location=dev, weights_only=True))
sets = [('none', 0.)] + [(k, v) for k in ('source', 'mri', 'both') for v in (.1, .25, .5, 1.)]; V = {s: [] for s in sets}; of = []
for m, pm, ps in E.images('dev', 0):
    a = np.array(Image.open(pm).convert('L')); b = Image.open(ps); g = np.array(b.convert('L')); cb, cr = [np.array(q) for q in b.convert('YCbCr').split()[1:]] if m != 'CT' else [np.full_like(a, 128)] * 2
    a, g, cb, cr = (torch.from_numpy(q.copy()).float()[None, None].to(dev) for q in (a, g, cb, cr)); of.append(m)
    with torch.no_grad():
        fb, fd, _ = net.features(g / 255, a / 255)
        for k, v in sets:
            add = {'none': None, 'source': v * g / 255, 'mri': v * a / 255, 'both': v * (g + a) / 255}[k]
            f = Balanced.stretch(net.decoder(add, fb, fd)[0].float()).floor(); V[(k, v)].append(all_criteria(a, g, merge_l(f, cb, cr), soft=False)[0].cpu())
of = np.array(of); V = {k: torch.stack(v).numpy() for k, v in V.items()}; r = V[('none', 0.)]; print(len(of), 'slices;', NAMES[:8])
for s in sets[1:]:
    q = np.array([100 * (V[s][of == m][:, :8].mean(0) / r[of == m][:, :8].mean(0) - 1) for m in MODALS])
    print(f'{s[0]:7s} x{s[1]:4.2f}: {int((q > 0).sum()):2d}/24, worst {q.min():+5.1f}% ({NAMES[int(q.min(0).argmin())]}) | ' + ' | '.join(m + ' ' + ' '.join(f'{x:+.1f}' for x in q[i]) for i, m in enumerate(MODALS)))
