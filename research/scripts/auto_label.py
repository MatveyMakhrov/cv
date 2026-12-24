"""Предварительная оценка по яркости (0–255). Запуск из корня проекта."""
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2 as cv
import numpy as np

root = Path('annotation')
cv.setNumThreads(1)

def mean(x):
    return cv.blur(x, (9, 9))

def detail(x):
    return mean(abs(x - cv.GaussianBlur(x, (7, 7), 1.2)))

def label(pid):
    def load(suffix):
        return cv.imread(str(root/'patches'/f'{pid}_{suffix}.png'), 0).astype('float32')
    sr, gt, bic = map(load, ('sr','gt','bicubic'))
    mask = cv.imread(str(root/'masks'/f'{pid}_prelabel_mask.png'), 0) > 0
    s, g, b = map(detail, (sr,gt,bic))
    err = mean(abs(sr-gt))
    excess = err - mean(abs(bic-gt))
    kernel = np.ones((5,5), np.uint8)
    overshoot = np.maximum(sr-cv.dilate(gt,kernel),cv.erode(gt,kernel)-sr)
    regions = {
        'smooth': (g > 5) & (s < .65*g) & (err > 6),
        'texture': (s > 1.45*g+2) & (s > b+3) & (err > 6),
        'halo': (mean((overshoot>10).astype('float32'))>.18) & (cv.dilate(gt,kernel)-cv.erode(gt,kernel)>45),
        'other': (excess>4) & (err>9)
    }
    active = {k:v for k,v in regions.items() if v.sum()>=196}
    area = np.zeros_like(mask)
    for v in active.values():
        area |= v
    if len(active)>1:
        active.pop('other',None)
    overlap = 2*(mask & area).sum()/max(1,mask.sum()+area.sum())
    ok = overlap>=.5 if active else mask.sum()<64
    return int(bool(active)), ';'.join(active), int(ok), f'Автооценка. Зоны {area.mean():.1%}, маска {mask.mean():.1%}'

if __name__ == '__main__':
    path = root/'labels.csv'
    with path.open(newline='') as f:
        rows = list(csv.reader(f))
    ids = list(dict.fromkeys(r[0] for r in rows[1:] if not any(r[7:])))
    with ThreadPoolExecutor(5) as pool:
        labels = dict(zip(ids, pool.map(label, ids)))
    for r in rows[1:]:
        if not any(r[7:]):
            r[7:] = labels[r[0]]
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        csv.writer(f).writerows(rows)
    tmp.replace(path)
