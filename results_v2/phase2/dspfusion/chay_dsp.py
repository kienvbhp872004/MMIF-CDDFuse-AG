"""Run the released DSPFusion v1.0 weights (github.com/Linfeng-Tang/DSPFusion, commit 032c061) without their option parser.
   DSP_HOME is the folder that holds their repository (DSPFusion/) and their released weights (dsp_ckpt/net_g.pth, net_dp.pth, net_sp.pth, net_dm.pth).
   chay_dsp.py mau            their own sample pictures, my output against the pictures they ship
   chay_dsp.py test OUT       our 72 test pairs; fixed beforehand: IR = MRI, VI = CT / PET / SPECT (OUT/chinh); for CT also the other way round (OUT/ct_doi/CT)
The sampler is ldm/cddpm.py rewritten: 10 steps, x0 prediction, mean only, so the start noise is the only random part."""
import os, sys, types, time, importlib.util as iu; from pathlib import Path; import numpy as np, torch; from PIL import Image
H = Path(os.environ.get('DSP_HOME', '.')).resolve(); D = H / 'DSPFusion'; C = H / 'dsp_ckpt'; R = Path(__file__).resolve().parents[3]
class Reg:                                                                                              # stands in for basicsr's registry, which the network files import only for a decorator
    def register(self, *a, **k): return lambda c: c
for n in ('basicsr', 'basicsr.utils', 'basicsr.utils.registry'): sys.modules[n] = types.ModuleType(n)
sys.modules['basicsr.utils.registry'].ARCH_REGISTRY = Reg()
def load(f, cls, ck, **k):
    s = iu.spec_from_file_location(f, D / f'DSPF/archs/{f}.py'); m = iu.module_from_spec(s); s.loader.exec_module(m); net = getattr(m, cls)(**k)
    w = torch.load(C / ck, map_location='cpu', weights_only=True); net.load_state_dict({k: v for k, v in w.get('params', w).items() if k.split('.')[-1] not in ('total_ops', 'total_params')}, strict=True); print(f'{cls}: {sum(p.numel() for p in net.parameters()):,} parameters, strict load ok'); return net.cuda().eval()
G = load('Transformer_DSPF_arch', 'Transformer_DSPF', 'net_g.pth', inp_channels=3, out_channels=3, dim=32, num_blocks=[2, 2, 4, 4], num_refinement_blocks=1, heads=[1, 1, 2, 2], ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias', dual_pixel_task=False, embed_dim=64, type_embed_dim=32, group=4, with_contra=False, with_SFP=False)
DP = load('degradation_encoder_arch', 'degradation_encoder_gelu', 'net_dp.pth', in_chans=3, embed_dim=32, block_num=4, group=4, stage=1, patch_expansion=.5, channel_expansion=4)
SP = load('semantic_encoder_arch', 'semantic_encoder_gelu', 'net_sp.pth', in_chans=6, embed_dim=64, block_num=6, group=4, stage=1, patch_expansion=.5, channel_expansion=4)
DM = load('denoising_arch', 'denoising', 'net_dm.pth', in_channel=256, out_channel=256, inner_channel=512, block_num=6, group=4, patch_expansion=.5, channel_expansion=2, dp_channel=128)
b = np.linspace(.1 ** .5, .99 ** .5, 10) ** 2; al = 1 - b; ac = np.cumprod(al); ap = np.append(1., ac[:-1]); c1 = b * ap ** .5 / (1 - ac); c2 = (1 - ap) * al ** .5 / (1 - ac)
rgb = lambda p: torch.from_numpy(np.array(Image.open(p).convert('RGB'))).permute(2, 0, 1)[None].float().cuda() / 255
@torch.no_grad()
def fuse(ir, vi, seed=100):
    h, w = ir.shape[-2:]; pad = lambda x: torch.nn.functional.pad(x, (0, -w % 8, 0, -h % 8), 'reflect'); a, v = pad(ir), pad(vi); da, dv = DP(a)[0], DP(v)[0]; c = torch.cat([SP(torch.cat([a, v], 1)), da, dv], -1)
    x = torch.randn((1, 16, 256), device='cuda', generator=torch.Generator('cuda').manual_seed(seed))
    for i in range(9, -1, -1): x = float(c1[i]) * DM(x, c, torch.full((1, 16), i, device='cuda', dtype=torch.long)) + float(c2[i]) * x
    y = G(a, v, da, dv, x)['fusion']; y = (y - y.min()) / (y.max() - y.min()); y = y[..., :h, :w]; return (y - y.min()) / (y.max() - y.min())
def save(y, o): o.parent.mkdir(parents=True, exist_ok=True); im = (y[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8); Image.fromarray(im).save(o); return im
if sys.argv[1] == 'mau':
    S = D / 'datasets/Hybrid_Datasets/test'; pair = {'vi_Blur': ('ir', 'vi_Blur'), 'vi_OE': ('ir', 'vi_OE'), 'vi_Rain': ('ir', 'vi_Rain'), 'vi_RN': ('ir', 'vi_RN'), 'ir_LC': ('ir_LC', 'vi'), 'ir_RN': ('ir_RN', 'vi'), 'ir_SN': ('ir_SN', 'vi'), 'vi_LL': ('ir', 'vi_LL'), 'LL_LC': ('ir_LC', 'vi_LL'), 'LL_SN': ('ir_SN', 'vi_LL'), 'Rain_SN': ('ir_SN', 'vi_Rain')}
    for t in sorted((D / 'Results/DSPF').rglob('*.*')):
        k = t.parent.name; i, v = pair[k]; a, u = S / i / t.name, S / v / t.name
        if not (a.exists() and u.exists()): print(k, t.name, 'no input'); continue
        x, y = rgb(a), rgb(u); torch.cuda.empty_cache(); o = H / f'dsp_chay/mau/{k}_{t.stem}.png'; im = save(fuse(x, y), o).astype(int); r = np.array(Image.open(t).convert('RGB')).astype(int)
        print(f'{k:8s} {t.name:12s} {im.shape} mean |difference| to their picture', f'{np.abs(im - r).mean():.2f}' if r.shape == im.shape else r.shape, f'(their picture against the visible input {np.abs(r - np.array(Image.open(u).convert("RGB")).astype(int)).mean():.1f})' if r.shape == im.shape else '')
else:
    O = Path(sys.argv[2]); T = R / 'data/test_split'; n = 0; t = time.time(); dd = []
    for m in ('CT', 'PET', 'SPECT'):
        for p in sorted((T / f'{m}-MRI/MRI').glob('*.png')):
            a, u = rgb(p), rgb(T / f'{m}-MRI' / m / p.name); y = fuse(a, u); save(y, O / 'chinh' / m / p.name); n += 1; dd.append(float((fuse(a, u, 7) - y).abs().mean() * 255))
            if m == 'CT': save(fuse(u, a), O / 'ct_doi/CT' / p.name)
    print(n, 'pairs', f'{time.time() - t:.0f}s; another start noise changes a picture by {np.mean(dd):.3f} grey levels on average, at most {np.max(dd):.3f}')
