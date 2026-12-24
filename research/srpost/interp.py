"""Классические интерполяторы с общей геометрией (центры пикселей), чтобы результаты совпадали с эталоном по сетке."""
import numpy as np
from PIL import Image
from skimage.transform import resize as sk_resize
from .utils import pil_resize

def knn_idw(lr, s, k=4, power=1.0, chunk=64):
    """k ближайших соседей с весами, обратными расстоянию (расстояние до центра пикселя исходной сетки)."""
    h, w, c = lr.shape
    H, W = h * s, w * s
    ys = (np.arange(H) + 0.5) / s - 0.5
    xs = (np.arange(W) + 0.5) / s - 0.5
    offs = np.arange(-1, 3)
    cand_y = np.floor(ys).astype(int)[:, None] + offs[None, :]
    cand_x = np.floor(xs).astype(int)[:, None] + offs[None, :]
    out = np.empty((H, W, c), np.float32)
    for r0 in range(0, H, chunk):
        r1 = min(H, r0 + chunk)
        dy = ys[r0:r1, None] - cand_y[r0:r1]
        dx = xs[:, None] - cand_x
        d = np.sqrt(dy[:, None, :, None] ** 2 + dx[None, :, None, :] ** 2).reshape(r1 - r0, W, 16)
        cy = np.clip(cand_y[r0:r1], 0, h - 1)
        cx = np.clip(cand_x, 0, w - 1)
        vals = lr[cy[:, None, :, None], cx[None, :, None, :]].reshape(r1 - r0, W, 16, c)
        idx = np.argsort(d, axis=2)[:, :, :k]
        dk = np.take_along_axis(d, idx, axis=2)
        vk = np.take_along_axis(vals, idx[..., None], axis=2)
        wgt = 1.0 / (dk + 1e-6) ** power
        wgt /= wgt.sum(axis=2, keepdims=True)
        out[r0:r1] = (vk * wgt[..., None]).sum(axis=2)
    return out

METHODS = ["nearest", "knn", "bilinear", "biquadratic", "bicubic", "lanczos"]

def upscale(lr, s, method):
    h, w = lr.shape[:2]
    size = (w * s, h * s)
    if method == "nearest":
        return pil_resize(lr, size, Image.NEAREST)
    if method == "knn":
        return knn_idw(lr, s)
    if method == "bilinear":
        return pil_resize(lr, size, Image.BILINEAR)
    if method == "biquadratic":
        return sk_resize(lr, (h * s, w * s, lr.shape[2]), order=2, mode="edge", anti_aliasing=False).astype(np.float32).clip(0, 1)
    if method == "bicubic":
        return pil_resize(lr, size, Image.BICUBIC)
    if method == "lanczos":
        return pil_resize(lr, size, Image.LANCZOS)
    raise ValueError(method)
