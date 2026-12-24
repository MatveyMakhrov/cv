"""Области ухудшения: пиксели, где результат модели локально хуже бикубической интерполяции относительно эталона."""
import numpy as np
from .utils import box, rgb2y

def local_error(x, gt, win=9):
    return box(np.abs(x - gt).mean(-1), win)

def worse_mask(x, bic, gt, margin=0.02, win=9):
    """True там, где локальная ошибка результата x больше ошибки бикубической интерполяции больше чем на margin."""
    return (local_error(x, gt, win) - local_error(bic, gt, win)) > margin

def oracle_select(sr, bic, gt, win=9):
    """Верхняя граница: в каждом пикселе берётся тот из двух вариантов, у которого локальная ошибка меньше."""
    use_sr = local_error(sr, gt, win) <= local_error(bic, gt, win)
    return np.where(use_sr[..., None], sr, bic), use_sr
