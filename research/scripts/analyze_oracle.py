"""Шаг 2. Верхняя граница: доля пикселей, где модель хуже бикубической интерполяции, и PSNR идеального выбора пиксель за пикселем."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from srpost.data import load_pairs
from srpost.interp import upscale
from srpost.metrics import psnr_y
from srpost.artifacts import worse_mask, oracle_select
from srpost.utils import imread

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["Set5", "Set14", "BSD100", "Urban100"])
ap.add_argument("--models", nargs="+", default=["swinir", "realesrgan", "edsr"])
ap.add_argument("--root", default="data"); ap.add_argument("--out", default="work"); ap.add_argument("--scale", type=int, default=4)
ap.add_argument("--margin", type=float, default=0.02); ap.add_argument("--win", type=int, default=9)
a = ap.parse_args(); S = a.scale
rows = []
for ds in a.sets:
    for name, hr, lr in load_pairs(ds, a.root, S):
        bic = upscale(lr, S, "bicubic")
        for m in a.models:
            sr = imread(Path(a.out) / "sr" / m / ds / f"{name}.png")
            frac = float(worse_mask(sr, bic, hr, a.margin, a.win).mean())
            orc, _ = oracle_select(sr, bic, hr, a.win)
            rows.append(dict(set=ds, image=name, model=m, worse_fraction=frac,
                             psnr_sr=psnr_y(sr, hr, S), psnr_bicubic=psnr_y(bic, hr, S), psnr_oracle=psnr_y(orc, hr, S)))
df = pd.DataFrame(rows); df.to_csv(Path(a.out) / "oracle_per_image.csv", index=False)
g = df.groupby(["set", "model"])[["worse_fraction", "psnr_sr", "psnr_bicubic", "psnr_oracle"]].mean()
g["oracle_gain_pct_of_sr_error"] = 100 * (1 - 10 ** (-(g.psnr_oracle - g.psnr_sr) / 10))
g.round(4).to_csv(Path(a.out) / "oracle_summary.csv"); print(g.round(3))
