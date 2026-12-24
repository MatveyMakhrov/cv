"""Постобработка: адаптивное смешивание результата модели с классической интерполяцией по карте достоверности."""
import cv2, numpy as np
from .utils import down, up_bic, rgb2y, local_std

def guided_filter(guide, src, r=8, eps=1e-3):
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = mean(guide), mean(src)
    cov = mean(guide * src) - mI * mp
    var = mean(guide * guide) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return mean(a) * guide + mean(b)

def back_projection(x, lr, s, iters=1):
    for _ in range(iters):
        x = np.clip(x + up_bic(lr - down(x, s), s), 0, 1)
    return x

def blend(sr, base, p_artifact, guide_y, t=0.5, gamma=1.0, r=8, eps=1e-3):
    """alpha — доля базового (классического) результата; растёт вместе с вероятностью артефакта."""
    pa = guided_filter(guide_y.astype(np.float32), p_artifact.astype(np.float32), r, eps)
    alpha = np.clip((pa - t) / max(1e-6, 1 - t), 0, 1) ** gamma
    return (1 - alpha[..., None]) * sr + alpha[..., None] * base, alpha

# ---- базовые варианты постобработки для сравнения ----
def pp_global_blend(sr, base, a=0.2):
    return (1 - a) * sr + a * base

def pp_variance_replace(sr, base, k=7, thr=2.0, r=8):
    """Аналог идеи DeSRA без дообучения: замена там, где локальная дисперсия результата сильно выше, чем у базового."""
    ysr, yb = rgb2y(sr), rgb2y(base)
    ratio = local_std(ysr, k) / (local_std(yb, k) + 1e-3)
    p = (ratio > thr).astype(np.float32)
    return blend(sr, base, p, yb, t=0.5, r=r)[0]
