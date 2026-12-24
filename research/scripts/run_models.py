"""Шаг 1. Запуск SOTA-моделей и классических интерполяторов на наборах; сохранение результатов и метрик."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, csv, time
from pathlib import Path
import numpy as np
from srpost.data import load_pairs
from srpost.interp import METHODS, upscale
from srpost.models import LOADERS
from srpost.metrics import psnr_y, ssim_y, Lpips
from srpost.utils import imsave

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["Set5", "Set14", "BSD100", "Urban100", "DIV2K_val"])
ap.add_argument("--models", nargs="+", default=["swinir", "realesrgan", "edsr"])
ap.add_argument("--root", default="data"); ap.add_argument("--out", default="work")
ap.add_argument("--device", default="auto"); ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--lpips", action="store_true"); ap.add_argument("--scale", type=int, default=4)
a = ap.parse_args()
S = a.scale
lp = Lpips(a.device) if a.lpips else None
from srpost.models import pick_device
dev = pick_device(a.device); print("device:", dev, flush=True)
nets = {m: LOADERS[m](device=dev) for m in a.models}
rows = []
for ds in a.sets:
    for name, hr, lr in load_pairs(ds, a.root, S, a.limit):
        outs = {m: upscale(lr, S, m) for m in METHODS}
        for m, f in nets.items():
            t0 = time.time(); outs[m] = f(lr).astype(np.float32); dt = time.time() - t0
            imsave(Path(a.out) / "sr" / m / ds / f"{name}.png", outs[m])
        for m, x in outs.items():
            rows.append(dict(set=ds, image=name, method=m, psnr=psnr_y(x, hr, S), ssim=ssim_y(x, hr, S),
                             lpips=(lp(x, hr) if lp else float("nan"))))
    print("done", ds, flush=True)
Path(a.out).mkdir(exist_ok=True, parents=True)
with open(Path(a.out) / "benchmark_per_image.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
import pandas as pd
df = pd.DataFrame(rows)
summ = df.groupby(["set", "method"])[["psnr", "ssim", "lpips"]].mean().round(4)
summ.to_csv(Path(a.out) / "benchmark_summary.csv"); print(summ)
