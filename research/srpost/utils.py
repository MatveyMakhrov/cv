import numpy as np, cv2
from pathlib import Path
from PIL import Image

def imread(p):
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

def imsave(p, x):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    x8 = (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    if x8.ndim == 2:
        cv2.imwrite(str(p), x8)
    else:
        cv2.imwrite(str(p), cv2.cvtColor(x8, cv2.COLOR_RGB2BGR))

def modcrop(x, s):
    h, w = x.shape[:2]
    return x[: h - h % s, : w - w % s]

def _pil(x):
    return Image.fromarray((np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8))

def pil_resize(x, size_wh, resample):
    return np.asarray(_pil(x).resize(size_wh, resample), dtype=np.float32) / 255.0

def down(x, s):
    """Бикубическое уменьшение в s раз (стандартная деградация для пар LR-HR)."""
    h, w = x.shape[:2]
    return pil_resize(x, (w // s, h // s), Image.BICUBIC)

def up_bic(x, s):
    h, w = x.shape[:2]
    return pil_resize(x, (w * s, h * s), Image.BICUBIC)

def rgb2y(x):
    """Яркость BT.601 в диапазоне [16/255, 235/255], как в бенчмарках сверхразрешения."""
    return (65.481 * x[..., 0] + 128.553 * x[..., 1] + 24.966 * x[..., 2] + 16.0) / 255.0

def box(x, k):
    return cv2.blur(x, (k, k), borderType=cv2.BORDER_REFLECT)

def local_std(x, k):
    m = box(x, k)
    return np.sqrt(np.maximum(box(x * x, k) - m * m, 0.0))
