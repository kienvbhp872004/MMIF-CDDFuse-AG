"""VIF --- Visual Information Fidelity for fusion (Han et al. 2013).

VIF = VIFF(A, F) + VIFF(B, F), trong đó VIFF là visual information fidelity
đo trên 4 scale với Gaussian pyramid. Cao tốt hơn.

Port nguyên văn từ `models/MMIF-CDDFuse/utils/Evaluator.py::compare_viff` để số
liệu khớp với bảng Table 5 của paper CDDFuse (CVPR 2023).
"""
import numpy as np
from scipy.signal import convolve2d


def _compare_viff(ref, dist):
    """VIF của một cặp ảnh (reference, distorted). Cả hai là 2D float."""
    ref = ref.astype(np.float64)
    dist = dist.astype(np.float64)

    sigma_nsq = 2
    eps = 1e-10

    num = 0.0
    den = 0.0
    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        sd = N / 5.0

        # Gaussian kernel giống MATLAB fspecial('gaussian', N, sd)
        m, n = [(ss - 1.) / 2. for ss in (N, N)]
        y, x = np.ogrid[-m:m + 1, -n:n + 1]
        h = np.exp(-(x * x + y * y) / (2. * sd * sd))
        h[h < np.finfo(h.dtype).eps * h.max()] = 0
        sumh = h.sum()
        if sumh != 0:
            win = h / sumh

        if scale > 1:
            ref = convolve2d(ref, np.rot90(win, 2), mode='valid')
            dist = convolve2d(dist, np.rot90(win, 2), mode='valid')
            ref = ref[::2, ::2]
            dist = dist[::2, ::2]

        mu1 = convolve2d(ref, np.rot90(win, 2), mode='valid')
        mu2 = convolve2d(dist, np.rot90(win, 2), mode='valid')
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = convolve2d(ref * ref, np.rot90(win, 2), mode='valid') - mu1_sq
        sigma2_sq = convolve2d(dist * dist, np.rot90(win, 2), mode='valid') - mu2_sq
        sigma12 = convolve2d(ref * dist, np.rot90(win, 2), mode='valid') - mu1_mu2

        sigma1_sq[sigma1_sq < 0] = 0
        sigma2_sq[sigma2_sq < 0] = 0

        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < eps] = 0
        sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
        sigma1_sq[sigma1_sq < eps] = 0

        g[sigma2_sq < eps] = 0
        sv_sq[sigma2_sq < eps] = 0

        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0
        sv_sq[sv_sq <= eps] = eps

        num += np.sum(np.log10(1 + g * g * sigma1_sq / (sv_sq + sigma_nsq)))
        den += np.sum(np.log10(1 + sigma1_sq / sigma_nsq))

    vifp = num / den
    return 1.0 if np.isnan(vifp) else float(vifp)


def vif(A, B, F):
    """Visual Information Fidelity cho ảnh hợp nhất.

    Input: 2D grayscale arrays (uint8 hoặc float), cùng shape.
    Output: scalar, cao tốt hơn. Paper CDDFuse báo ~0.50 (MRI-CT), ~0.66 (MRI-PET).
    """
    return _compare_viff(A, F) + _compare_viff(B, F)
