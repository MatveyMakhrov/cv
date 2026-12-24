"""Рисунок исходного датасета: примеры эталонных изображений из тестовых наборов."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
import numpy as np, cv2
from srpost.data import hr_paths
from srpost.utils import imread, imsave
ap = argparse.ArgumentParser()
ap.add_argument("--sets", nargs="+", default=["Set14", "BSD100", "Urban100", "DIV2K_val"]); ap.add_argument("--root", default="data")
ap.add_argument("--out", default="work/figs/dataset_examples.png"); ap.add_argument("--cell", type=int, default=300)
a = ap.parse_args(); tiles = []
for ds in a.sets:
    ps = hr_paths(ds, a.root)
    row = []
    for p in [ps[0], ps[len(ps) // 2], ps[-1]]:
        im = imread(p); h, w = im.shape[:2]; s = a.cell / min(h, w)
        im = cv2.resize(im, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)[: a.cell, : a.cell]
        pad = np.zeros((a.cell, a.cell, 3), np.float32); pad[: im.shape[0], : im.shape[1]] = im; row.append(pad)
    tiles.append(np.concatenate(row, 1))
imsave(a.out, np.concatenate(tiles, 0)); print("saved", a.out)
