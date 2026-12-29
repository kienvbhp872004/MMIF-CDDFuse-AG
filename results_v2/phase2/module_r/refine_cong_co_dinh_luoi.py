"""CDDFuse's own switched-off path with FIXED amounts, on a grid: F = sigmoid(output + p * source + q * MRI). 72 held-out slices of group 1.
The best pair is picked separately for each modality on these very slices, which favours the fixed amount.

    python results_v2/phase2/module_r/refine_cong_co_dinh_luoi.py CDDFuse_MIF.pth"""
import sys, time, warnings; warnings.filterwarnings('ignore')
import numpy as np, torch
from PIL import Image
from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'models/MMIF-CDDFuse/module_r'))
import evaluate_module_r as E
from module_r import CDDFuseR, SUM, Balanced, MODALS
from criteria import all_criteria, merge_l, NAMES
dev, t0 = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), time.time()
net = CDDFuseR(SUM).to(dev).eval(); net.load(torch.load(sys.argv[1], map_location=dev, weights_only=True))
G = [-.2, -.1, -.05, 0., .05, .1, .2, .3, .5]; P = [(p, q) for p in G for q in G]; V, of = [], []
for m, pm, ps in E.images('dev', 0):
    a = np.array(Image.open(pm).convert('L')); b = Image.open(ps); g = np.array(b.convert('L')); cb, cr = [np.array(q) for q in b.convert('YCbCr').split()[1:]] if m != 'CT' else [np.full_like(a, 128)] * 2
    a, g, cb, cr = (torch.from_numpy(q.copy()).float()[None, None].to(dev) for q in (a, g, cb, cr)); of.append(m)
    with torch.no_grad():
        fb, fd, _ = net.features(g / 255, a / 255); u = torch.logit(net.decoder(None, fb, fd)[0].double())
        f = torch.cat([Balanced.stretch(torch.sigmoid(u + p * g / 255 + q * a / 255).float()).floor() for p, q in P]); n = len(P)
        V.append(all_criteria(a.expand(n, -1, -1, -1), g.expand(n, -1, -1, -1), merge_l(f, cb.expand(n, -1, -1, -1), cr.expand(n, -1, -1, -1)), soft=False)[:, :8].cpu().numpy())
of, V = np.array(of), np.stack(V); r = P.index((0., 0.)); print(f'{len(of)} slices, {len(P)} pairs, {time.time() - t0:.0f}s; metrics {NAMES[:8]}')
D = np.stack([100 * (V[of == m].mean(0) / V[of == m].mean(0)[r] - 1) for m in MODALS])             # modality x pair x metric
c = (D > 1e-4).sum(2); k = [i for i in range(len(P)) if i != r]
j = max(k, key=lambda i: (c[:, i].sum(), D[:, i].min())); print(f'one pair for all modalities: best {c[:, j].sum()}/24 at source x{P[j][0]}, MRI x{P[j][1]}, worst cell {D[:, j].min():+.1f}%')
tot = 0
for i, m in enumerate(MODALS):
    j = max(k, key=lambda t: (c[i, t], D[i, t].min())); tot += c[i, j]
    print(f'{m:5s} best {c[i, j]}/8 at source x{P[j][0]}, MRI x{P[j][1]}: ' + ' '.join(f'{n} {v:+.2f}' for n, v in zip(NAMES, D[i, j])) + f' | pairs with 8/8: {int((c[i, k] == 8).sum())}, with 7/8: {int((c[i, k] == 7).sum())}')
print(f'best pair picked separately for each modality: {tot}/24, {time.time() - t0:.0f}s')
