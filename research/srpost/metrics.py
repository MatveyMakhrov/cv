import numpy as np
from skimage.metrics import structural_similarity
from .utils import rgb2y

def _shave(x, n):
    return x[n: x.shape[0] - n, n: x.shape[1] - n] if n > 0 else x

def psnr_y(a, b, shave=4):
    ya, yb = _shave(rgb2y(a), shave), _shave(rgb2y(b), shave)
    mse = float(np.mean((ya - yb) ** 2))
    return 99.0 if mse == 0 else 10.0 * np.log10(1.0 / mse)

def ssim_y(a, b, shave=4):
    ya, yb = _shave(rgb2y(a), shave), _shave(rgb2y(b), shave)
    return float(structural_similarity(ya, yb, data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))

class Lpips:
    """LPIPS (AlexNet) через пакет lpips; требует torch."""
    def __init__(self, device="cpu"):
        import torch, lpips
        from .models import pick_device
        device = pick_device(device)
        self.torch, self.device = torch, device
        # веса линейных слоёв внутри пакета lpips сохранены в старом формате; в PyTorch >= 2.6 их нужно открывать с weights_only=False
        orig_load = torch.load
        torch.load = lambda *a, **k: orig_load(*a, **{**k, "weights_only": False})
        try:
            self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        finally:
            torch.load = orig_load
    def __call__(self, a, b):
        t = self.torch
        f = lambda x: t.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float().unsqueeze(0).to(self.device) * 2 - 1
        with t.no_grad():
            return float(self.net(f(a), f(b)).item())
