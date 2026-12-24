"""Карта достоверности без эталона: признаки по паре (исходное LR, результат модели) и классификатор поверх них."""
import cv2, numpy as np
from .utils import down, up_bic, rgb2y, box, local_std

FEATURE_NAMES = ["lr_consistency", "diff_to_bicubic", "overshoot", "detail_ratio", "diff_local_std", "edge_strength", "model_disagreement"]

def features(sr, lr, s, others=None, k=7):
    bic = up_bic(lr, s)
    ysr, ybic = rgb2y(sr), rgb2y(bic)
    cons = box(up_bic(np.abs(down(sr, s) - lr), s).mean(-1), k)
    diff = box(np.abs(ysr - ybic), k)
    ker = np.ones((5, 5), np.uint8)
    lmax, lmin = cv2.dilate(ybic, ker), cv2.erode(ybic, ker)
    over = box(np.maximum(ysr - lmax, 0) + np.maximum(lmin - ysr, 0), k)
    ratio = local_std(ysr, k) / (local_std(ybic, k) + 1e-3)
    ratio = np.clip(ratio, 0, 10)
    dstd = local_std(ysr - ybic, k)
    gx, gy = cv2.Sobel(ybic, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ybic, cv2.CV_32F, 0, 1, ksize=3)
    edge = box(np.sqrt(gx ** 2 + gy ** 2), k)
    if others:
        stack = np.stack([rgb2y(o) for o in others] + [ysr], 0)
        dis = box(stack.std(0), k)
    else:
        dis = np.zeros_like(ysr)
    return np.stack([cons, diff, over, ratio, dstd, edge, dis], -1).astype(np.float32)

class ConfidenceModel:
    """Градиентный бустинг по признакам; цель — метка «результат хуже бикубической» (из эталона, только при обучении)."""
    def __init__(self, max_iter=200, max_depth=6, per_image=20000, seed=0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.clf = HistGradientBoostingClassifier(max_iter=max_iter, max_depth=max_depth, random_state=seed)
        self.per_image, self.rng = per_image, np.random.default_rng(seed)
    def fit(self, feats, labels):
        X, y = [], []
        for f, l in zip(feats, labels):
            f2, l2 = f.reshape(-1, f.shape[-1]), l.reshape(-1)
            idx = self.rng.choice(len(l2), size=min(self.per_image, len(l2)), replace=False)
            X.append(f2[idx]); y.append(l2[idx])
        X, y = np.concatenate(X), np.concatenate(y).astype(int)
        self.clf.fit(X, y)
        return self
    def predict_artifact_prob(self, f, chunk=500000):
        flat = f.reshape(-1, f.shape[-1])
        out = np.concatenate([self.clf.predict_proba(flat[i:i + chunk])[:, 1] for i in range(0, len(flat), chunk)])
        return out.reshape(f.shape[:2]).astype(np.float32)
