"""Шаг 4. Пакет для собственной разметки артефактов: фрагменты 256x256 с автоматической предразметкой и таблица для заполнения."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse, csv
from pathlib import Path
import numpy as np
from srpost.data import load_pairs
from srpost.interp import upscale
from srpost.artifacts import worse_mask
from srpost.utils import imread, imsave

ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["Set14", "BSD100", "Urban100", "DIV2K_val"])
ap.add_argument("--models", nargs="+", default=["swinir", "realesrgan", "edsr"])
ap.add_argument("--root", default="data"); ap.add_argument("--work", default="work"); ap.add_argument("--out", default="annotation")
ap.add_argument("--n-hard", type=int, default=3); ap.add_argument("--n-rand", type=int, default=1)
ap.add_argument("--size", type=int, default=256); ap.add_argument("--scale", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); S, Z = a.scale, a.size; rng = np.random.default_rng(a.seed)
out = Path(a.out); rows = []
for ds in a.sets:
    for name, hr, lr in load_pairs(ds, a.root, S):
        bic = upscale(lr, S, "bicubic"); H, W = hr.shape[:2]
        if H < Z or W < Z: continue
        for m in a.models:
            sr = imread(Path(a.work) / "sr" / m / ds / f"{name}.png")
            mask = worse_mask(sr, bic, hr)
            cand = [(float(mask[y:y + Z, x:x + Z].mean()), y, x) for y in range(0, H - Z + 1, Z // 2) for x in range(0, W - Z + 1, Z // 2)]
            cand.sort(reverse=True)
            picks = cand[: a.n_hard] + [cand[int(i)] for i in rng.choice(len(cand), size=min(a.n_rand, len(cand)), replace=False)]
            for area, y, x in picks:
                pid = f"{ds}_{name}_{m}_{y}_{x}"
                sl = (slice(y, y + Z), slice(x, x + Z))
                over = sr[sl].copy(); mk = mask[sl]; over[mk] = 0.5 * over[mk] + 0.5 * np.array([1, 0, 0], np.float32)
                imsave(out / "patches" / f"{pid}_sr.png", sr[sl]); imsave(out / "patches" / f"{pid}_gt.png", hr[sl])
                imsave(out / "patches" / f"{pid}_bicubic.png", bic[sl]); imsave(out / "patches" / f"{pid}_prelabel.png", over)
                imsave(out / "masks" / f"{pid}_prelabel_mask.png", mk.astype(np.float32))
                rows.append(dict(patch_id=pid, set=ds, image=name, model=m, y=y, x=x, prelabel_area=round(area, 4),
                                 artifact_present="", types="", prelabel_ok="", comment=""))
out.mkdir(exist_ok=True, parents=True)
with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
(out / "GUIDE.md").write_text("""# Правила разметки
Для каждого фрагмента сравните *_sr.png с *_gt.png (эталон) и *_bicubic.png.
- artifact_present: 1 — на фрагменте есть видимые артефакты результата модели; 0 — нет.
- types (через ;): halo (ореолы вокруг контуров), texture (ложные или лишние текстуры), smooth (потеря деталей, пластиковое сглаживание), alias (лесенки, муар), other.
- prelabel_ok: 1 — красная автоматическая маска (*_prelabel.png) совпадает с реальными артефактами, 0 — нет.
- comment: любые пояснения.
""", encoding="utf-8")
print("patches:", len(rows), "->", out)
