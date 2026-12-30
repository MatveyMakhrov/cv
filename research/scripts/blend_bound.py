"""Upper bound for convex blending in luminance, without back projection."""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from srpost.data import load_pairs
from srpost.interp import upscale
from srpost.utils import imread, rgb2y
from srpost.metrics import psnr_y

parser = argparse.ArgumentParser()
parser.add_argument('--root', default='data')
parser.add_argument('--outputs', default='rerun', type=Path)
parser.add_argument('--tables', default='work', type=Path)
args = parser.parse_args()
keys = ['set', 'image', 'model']
base = pd.read_csv(args.tables/'oracle_per_image.csv', dtype={'image':str}).set_index(keys)
scores = pd.read_csv(args.tables/'postproc_per_image.csv', dtype={'image':str})
blend = scores.query("variant=='ours'").set_index(keys).psnr
assert base.index.is_unique and blend.index.is_unique and set(base.index)==set(blend.index)
rows = []
for ds in base.index.unique('set'):
    for name, hr, lr in load_pairs(ds, args.root, 4):
        bic = upscale(lr, 4, 'bicubic')
        y, b = rgb2y(hr), rgb2y(bic)
        for model in base.index.unique('model'):
            key = (ds, name, model)
            sr = imread(args.outputs/'sr'/model/ds/(name+'.png'))
            s = rgb2y(sr)
            ref = base.loc[key]
            assert abs(psnr_y(sr, hr)-ref.psnr_sr)<1e-5, key
            assert abs(psnr_y(bic, hr)-ref.psnr_bicubic)<1e-5, key
            closest = np.clip(y, np.minimum(s,b), np.maximum(s,b))
            mse = np.mean((y-closest)[4:-4,4:-4].astype(float)**2)
            bound = -10*np.log10(mse)
            assert bound+1e-4 >= max(ref.psnr_sr,ref.psnr_bicubic,ref.psnr_oracle,blend.loc[key]), key
            rows.append((*key,ref.psnr_sr,blend.loc[key],ref.psnr_oracle,bound))
df = pd.DataFrame(rows, columns=keys+['original','adaptive','local_choice','bound'])
assert len(df)==len(base) and not df.duplicated(keys).any()
df.to_csv(args.tables/'blend_bound.csv',index=False)
print(df.groupby('model')[list(df.columns[3:])].mean())
