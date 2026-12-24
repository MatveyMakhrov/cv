"""Обёртки SOTA-моделей сверхразрешения ×4. Запускать на GPU (Colab). Каждая модель — функция f(lr: HxWx3 float32 [0,1]) -> HRx3."""
import os, sys, subprocess, numpy as np

def _torch():
    import torch
    return torch

def pick_device(name="auto"):
    """auto: cuda -> mps (Mac с Apple Silicon) -> cpu."""
    if name != "auto":
        return name
    torch = _torch()
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def _load_ckpt(path):
    torch = _torch()
    try:
        return torch.load(path, map_location="cpu")
    except Exception:  # старые чекпоинты (источник — официальные релизы авторов моделей)
        return torch.load(path, map_location="cpu", weights_only=False)

def _download(url, dst):
    if not os.path.exists(dst):
        import urllib.request, ssl
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        print("download", url, flush=True)
        try:  # на macOS с Homebrew-Python системные сертификаты часто не подхватываются
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        with urllib.request.urlopen(url, context=ctx) as r, open(dst + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(dst + ".part", dst)
    return dst

def tiled(fn, lr, scale=4, tile=128, overlap=16):
    """Обработка плитками с перекрытием: экономит память GPU на больших кадрах."""
    h, w, c = lr.shape
    if h <= tile and w <= tile:
        return fn(lr)
    out = np.zeros((h * scale, w * scale, c), np.float32); cnt = np.zeros((h * scale, w * scale, 1), np.float32)
    step = tile - overlap
    ys = list(range(0, max(h - tile, 0) + 1, step)); xs = list(range(0, max(w - tile, 0) + 1, step))
    if ys[-1] + tile < h: ys.append(h - tile)
    if xs[-1] + tile < w: xs.append(w - tile)
    for y in ys:
        for x in xs:
            patch = fn(lr[y:y + tile, x:x + tile])
            out[y * scale:(y + tile) * scale, x * scale:(x + tile) * scale] += patch
            cnt[y * scale:(y + tile) * scale, x * scale:(x + tile) * scale] += 1
    return out / np.maximum(cnt, 1)

# ---------------- Real-ESRGAN (RRDBNet ×4, архитектура воспроизведена из опубликованного описания) ----------------
def _rrdbnet():
    import torch, torch.nn as nn, torch.nn.functional as F
    class RDB(nn.Module):
        def __init__(s, nf=64, gc=32):
            super().__init__()
            s.conv1 = nn.Conv2d(nf, gc, 3, 1, 1); s.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
            s.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1); s.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
            s.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1); s.lrelu = nn.LeakyReLU(0.2, True)
        def forward(s, x):
            x1 = s.lrelu(s.conv1(x)); x2 = s.lrelu(s.conv2(torch.cat((x, x1), 1)))
            x3 = s.lrelu(s.conv3(torch.cat((x, x1, x2), 1))); x4 = s.lrelu(s.conv4(torch.cat((x, x1, x2, x3), 1)))
            return s.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x
    class RRDB(nn.Module):
        def __init__(s, nf=64, gc=32):
            super().__init__(); s.rdb1, s.rdb2, s.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)
        def forward(s, x):
            return s.rdb3(s.rdb2(s.rdb1(x))) * 0.2 + x
    class RRDBNet(nn.Module):
        def __init__(s, nf=64, nb=23, gc=32):
            super().__init__()
            s.conv_first = nn.Conv2d(3, nf, 3, 1, 1); s.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
            s.conv_body = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
            s.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1); s.conv_last = nn.Conv2d(nf, 3, 3, 1, 1); s.lrelu = nn.LeakyReLU(0.2, True)
        def forward(s, x):
            f = s.conv_first(x); f = f + s.conv_body(s.body(f))
            f = s.lrelu(s.conv_up1(F.interpolate(f, scale_factor=2, mode="nearest")))
            f = s.lrelu(s.conv_up2(F.interpolate(f, scale_factor=2, mode="nearest")))
            return s.conv_last(s.lrelu(s.conv_hr(f)))
    return RRDBNet()

def load_realesrgan(device="auto", weights_dir="weights"):
    torch = _torch()
    device = pick_device(device)
    path = _download("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth", f"{weights_dir}/RealESRGAN_x4plus.pth")
    net = _rrdbnet(); sd = _load_ckpt(path)
    net.load_state_dict(sd.get("params_ema", sd.get("params", sd)), strict=True); net.eval().to(device)
    def run(lr):
        x = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad(): y = net(x).clamp(0, 1)
        return y.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return lambda lr: tiled(run, lr)

# ---------------- SwinIR (classical SR ×4, DF2K) ----------------
def load_swinir(device="auto", weights_dir="weights", repo_dir="SwinIR"):
    torch = _torch()
    device = pick_device(device)
    if not os.path.exists(repo_dir):
        subprocess.check_call(["git", "clone", "-q", "https://github.com/JingyunLiang/SwinIR.git", repo_dir])
    sys.path.insert(0, os.path.abspath(repo_dir))
    from models.network_swinir import SwinIR
    path = _download("https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth", f"{weights_dir}/swinir_classical_x4.pth")
    net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1., depths=[6] * 6, embed_dim=180,
                 num_heads=[6] * 6, mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv")
    sd = _load_ckpt(path); net.load_state_dict(sd.get("params", sd), strict=True); net.eval().to(device)
    def run(lr):
        x = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1))).unsqueeze(0).to(device)
        _, _, h, w = x.shape; ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.no_grad(): y = net(x)[..., : h * 4, : w * 4].clamp(0, 1)
        return y.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return lambda lr: tiled(run, lr, tile=128, overlap=16)

# ---------------- EDSR (пакет super-image, веса eugenesiow/edsr, ×4) ----------------
def load_edsr(device="auto"):
    torch = _torch()
    device = pick_device(device)
    from super_image import EdsrModel
    net = EdsrModel.from_pretrained("eugenesiow/edsr", scale=4).eval().to(device)
    def run(lr):
        x = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1))).unsqueeze(0).to(device)
        with torch.no_grad(): y = net(x).clamp(0, 1)
        return y.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return lambda lr: tiled(run, lr)

LOADERS = {"swinir": load_swinir, "realesrgan": load_realesrgan, "edsr": load_edsr}

# ---------------- SwinIR-GAN (real-world SR, GAN-обучение, ×4) ----------------
def load_swinir_gan(device="auto", weights_dir="weights", repo_dir="SwinIR"):
    torch = _torch()
    device = pick_device(device)
    if not os.path.exists(repo_dir):
        subprocess.check_call(["git", "clone", "-q", "https://github.com/JingyunLiang/SwinIR.git", repo_dir])
    sys.path.insert(0, os.path.abspath(repo_dir))
    from models.network_swinir import SwinIR
    path = _download("https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth", f"{weights_dir}/swinir_realsr_gan_x4.pth")
    net = SwinIR(upscale=4, in_chans=3, img_size=64, window_size=8, img_range=1., depths=[6] * 6, embed_dim=180,
                 num_heads=[6] * 6, mlp_ratio=2, upsampler="nearest+conv", resi_connection="1conv")
    sd = _load_ckpt(path); net.load_state_dict(sd.get("params_ema", sd.get("params", sd)), strict=True); net.eval().to(device)
    def run(lr):
        x = torch.from_numpy(np.ascontiguousarray(lr.transpose(2, 0, 1))).unsqueeze(0).to(device)
        _, _, h, w = x.shape; ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        with torch.no_grad(): y = net(x)[..., : h * 4, : w * 4].clamp(0, 1)
        return y.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return lambda lr: tiled(run, lr, tile=128, overlap=16)
LOADERS["swinir_gan"] = load_swinir_gan

# ---------------- ЗАГЛУШКА ТОЛЬКО ДЛЯ ПРОВЕРКИ КОДА НА CPU (не SOTA, результаты не использовать в статье) ----------------
def load_fake(kind="unsharp", **_):
    import cv2
    from .utils import up_bic
    def run(lr):
        bic = up_bic(lr, 4)
        blur = cv2.GaussianBlur(bic, (0, 0), 2.0)
        amount = 1.6 if kind == "unsharp" else 0.9
        return np.clip(bic + amount * (bic - blur), 0, 1).astype(np.float32)
    return run
LOADERS["fake_unsharp"] = lambda device="cpu", **k: load_fake("unsharp")
LOADERS["fake_mild"] = lambda device="cpu", **k: load_fake("mild")
