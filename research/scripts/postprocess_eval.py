"""Шаг 3. Обучение карты достоверности, подбор параметров, оценка постобработки и сравнение с базовыми вариантами."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, itertools
from pathlib import Path
import numpy as np, pandas as pd
from srpost.data import load_pairs
from srpost.interp import upscale
from srpost.metrics import psnr_y, ssim_y, Lpips
from srpost.artifacts import worse_mask
from srpost.confidence import features, ConfidenceModel
from srpost.postprocess import blend, back_projection, pp_global_blend, pp_variance_replace
from srpost.utils import imread, imsave, rgb2y

ap = argparse.ArgumentParser()
ap.add_argument("--train-set", default="DIV2K_val")
ap.add_argument("--test-sets", nargs="+", default=["Set5", "Set14", "BSD100", "Urban100"])
ap.add_argument("--models", nargs="+", default=["swinir", "realesrgan", "edsr"])
ap.add_argument("--root", default="data"); ap.add_argument("--out", default="work"); ap.add_argument("--scale", type=int, default=4)
ap.add_argument("--crop", type=int, default=512); ap.add_argument("--train-frac", type=float, default=0.7)
ap.add_argument("--lpips", action="store_true"); ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--margin", type=float, default=0.02)
a = ap.parse_args(); S = a.scale; out = Path(a.out); rng = np.random.default_rng(a.seed)
lp = Lpips(a.device) if a.lpips else None
sr_path = lambda m, ds, n: out / "sr" / m / ds / f"{n}.png"

def crop_all(hr, lr, srs, size):
    H, W = hr.shape[:2]
    if H <= size and W <= size:
        return hr, lr, srs
    y = int(rng.integers(0, max(1, (H - size) // S))) * S; x = int(rng.integers(0, max(1, (W - size) // S))) * S
    y, x = min(y, H - size), min(x, W - size); y -= y % S; x -= x % S
    sl = (slice(y, y + size), slice(x, x + size)); sl_lr = (slice(y // S, (y + size) // S), slice(x // S, (x + size) // S))
    return hr[sl], lr[sl_lr], {m: v[sl] for m, v in srs.items()}

def prep(ds, name, hr, lr, crop=None):
    srs = {m: imread(sr_path(m, ds, name)) for m in a.models}
    if crop: hr, lr, srs = crop_all(hr, lr, srs, crop)
    return hr, lr, srs

# ---------- 1. обучение карты достоверности (по модели) ----------
pairs = list(load_pairs(a.train_set, a.root, S)); ntr = max(1, int(len(pairs) * a.train_frac))
tr, tune = pairs[:ntr], pairs[ntr:] or pairs[:1]
cms = {}
for m in a.models:
    F, L = [], []
    for name, hr, lr in tr:
        hr_c, lr_c, srs = prep(a.train_set, name, hr, lr, a.crop)
        others = [v for k, v in srs.items() if k != m]
        F.append(features(srs[m], lr_c, S, others)); L.append(worse_mask(srs[m], upscale(lr_c, S, "bicubic"), hr_c, a.margin))
    cms[m] = ConfidenceModel(seed=a.seed).fit(F, L); print("trained", m, "pos-rate", round(float(np.mean([l.mean() for l in L])), 4), flush=True)

def predict(m, sr, lr, others): return cms[m].predict_artifact_prob(features(sr, lr, S, others))

# ---------- 2. подбор параметров на валидационной части ----------
best = {}
for m in a.models:
    data = []
    for name, hr, lr in tune:
        hr_c, lr_c, srs = prep(a.train_set, name, hr, lr, a.crop)
        bic = upscale(lr_c, S, "bicubic")
        data.append((hr_c, lr_c, srs[m], bic, predict(m, srs[m], lr_c, [v for k, v in srs.items() if k != m])))
    res = {}
    for t, g, r in itertools.product([0.3, 0.5, 0.7], [1.0, 2.0], [4, 8]):
        res[(t, g, r)] = np.mean([psnr_y(blend(sr, bic, p, rgb2y(bic), t, g, r)[0], hr, S) for hr, lr, sr, bic, p in data])
    best[m] = dict(blend=max(res, key=res.get))
    best[m]["global_a"] = max([0.1, 0.2, 0.3, 0.5], key=lambda al: np.mean([psnr_y(pp_global_blend(sr, bic, al), hr, S) for hr, lr, sr, bic, p in data]))
    best[m]["var_thr"] = max([1.5, 2.0, 3.0], key=lambda th: np.mean([psnr_y(pp_variance_replace(sr, bic, thr=th), hr, S) for hr, lr, sr, bic, p in data]))
    print("tuned", m, best[m], flush=True)

# ---------- 3. оценка на тестовых наборах ----------
rows = []; fig_dir = out / "figs"; shown = 0
def metr(x, hr, bic):
    return dict(psnr=psnr_y(x, hr, S), ssim=ssim_y(x, hr, S), worse_fraction=float(worse_mask(x, bic, hr, a.margin).mean()),
                lpips=(lp(x, hr) if lp else float("nan")))
for ds in a.test_sets:
    for name, hr, lr in load_pairs(ds, a.root, S):
        srs = {m: imread(sr_path(m, ds, name)) for m in a.models}; bic = upscale(lr, S, "bicubic")
        for m in a.models:
            sr = srs[m]; p = predict(m, sr, lr, [v for k, v in srs.items() if k != m]); t, g, r = best[m]["blend"]
            ours, alpha = blend(sr, bic, p, rgb2y(bic), t, g, r)
            v = {"sr": sr, "bicubic": bic, "global_blend": pp_global_blend(sr, bic, best[m]["global_a"]),
                 "variance_replace": pp_variance_replace(sr, bic, thr=best[m]["var_thr"]), "ibp": back_projection(sr, lr, S, 1),
                 "ours": ours, "ours_ibp": back_projection(ours, lr, S, 1)}
            for k, x in v.items(): rows.append(dict(set=ds, image=name, model=m, variant=k, **metr(x, hr, bic)))
            if shown < 12 and ds in ("Set14", "Urban100", "Set5"):
                mask = np.clip((p > 0.5)[..., None] * np.array([1, 0, 0], np.float32), 0, 1)
                over = 0.6 * sr + 0.4 * mask * (p > 0.5)[..., None]
                row = np.concatenate([bic, sr, hr, over, np.repeat(alpha[..., None], 3, 2), ours], 1)
                imsave(fig_dir / f"{ds}_{name}_{m}.png", row); shown += 1
df = pd.DataFrame(rows); df.to_csv(out / "postproc_per_image.csv", index=False)
g = df.groupby(["model", "variant"])[["psnr", "ssim", "lpips", "worse_fraction"]].mean()
base = g.xs("sr", level="variant")
g["d_psnr_vs_sr"] = g.psnr - base.psnr.reindex(g.index.get_level_values("model")).values
g["worse_rel_pct_vs_sr"] = 100 * (g.worse_fraction / base.worse_fraction.reindex(g.index.get_level_values("model")).values - 1)
g.round(4).to_csv(out / "postproc_summary.csv"); print(g.round(4))
pd.DataFrame({m: {"t,gamma,r": best[m]["blend"], "global_a": best[m]["global_a"], "var_thr": best[m]["var_thr"]} for m in a.models}).to_csv(out / "tuned_params.csv")
