"""Загрузка наборов: сначала локальная папка root/<name>/HR, иначе Hugging Face (eugenesiow/<name>) с кэшированием в PNG."""
import numpy as np
from pathlib import Path
from PIL import Image
from .utils import imread, imsave, modcrop

# Крупные кадры DIV2K обрезаются по центру: ускоряет расчёт моделей на ноутбуке; применяется везде одинаково.
CENTER_CROP = {"DIV2K_val": 512}

HF_NAMES = {"Set5": "eugenesiow/Set5", "Set14": "eugenesiow/Set14", "BSD100": "eugenesiow/BSD100",
            "Urban100": "eugenesiow/Urban100", "DIV2K_val": "eugenesiow/Div2k"}

def _to_pil(v):
    if isinstance(v, Image.Image):
        return v
    if isinstance(v, (str, Path)):
        return Image.open(v)
    if isinstance(v, dict):
        if v.get("bytes"):
            import io
            return Image.open(io.BytesIO(v["bytes"]))
        if v.get("path"):
            return Image.open(v["path"])
    raise TypeError(type(v))

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

def _extract_images(archive, out):
    """Распаковывает архив (tar.gz или zip) и копирует все изображения в out с последовательными именами."""
    import tarfile, zipfile, tempfile, shutil
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        a = str(archive)
        if a.endswith((".tar.gz", ".tgz", ".tar")):
            with tarfile.open(a) as t:
                t.extractall(tmp)
        elif a.endswith(".zip"):
            with zipfile.ZipFile(a) as z:
                z.extractall(tmp)
        else:
            raise ValueError(f"неизвестный формат архива: {a}")
        imgs = sorted(p for p in Path(tmp).rglob("*") if p.suffix.lower() in IMG_EXT and "__MACOSX" not in p.parts and not p.name.startswith("._"))
        for i, p in enumerate(imgs):
            Image.open(p).convert("RGB").save(out / f"{i:04d}.png")
    return len(imgs)

def fetch_hf(name, root):
    """Скачивает архив с HR-изображениями напрямую из репозитория Hugging Face (без библиотеки datasets)."""
    from huggingface_hub import list_repo_files, hf_hub_download
    repo = HF_NAMES[name]
    out = Path(root) / name / "HR"
    files = list_repo_files(repo, repo_type="dataset")
    arch = [f for f in files if f.lower().endswith((".tar.gz", ".tgz", ".zip")) and "HR" in Path(f).name.upper()
            and "LR" not in Path(f).name.upper().replace("HR", "")]
    if name == "DIV2K_val":
        arch = [f for f in arch if "valid" in f.lower() or "val" in f.lower()]
    else:
        arch = [f for f in arch if "train" not in f.lower()]
    if not arch:
        raise RuntimeError(f"В {repo} не найден архив HR для {name}. Файлы репозитория: {files}\n"
                           f"Скачайте изображения вручную и положите PNG в {out}")
    local = hf_hub_download(repo, arch[0], repo_type="dataset")
    n = _extract_images(local, out)
    print(f"{name}: {n} изображений -> {out}", flush=True)
    return out

def hr_paths(name, root):
    d = Path(root) / name / "HR"
    if not d.exists() or not any(d.iterdir()):
        fetch_hf(name, root)
    return sorted([p for p in d.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}])

def load_pairs(name, root, scale=4, limit=None):
    from .utils import down
    paths = hr_paths(name, root)[: limit or None]
    for p in paths:
        hr = imread(p)
        cs = CENTER_CROP.get(name)
        if cs and min(hr.shape[:2]) > cs:
            y0, x0 = (hr.shape[0] - cs) // 2, (hr.shape[1] - cs) // 2
            hr = hr[y0:y0 + cs, x0:x0 + cs]
        hr = modcrop(hr, scale)
        yield p.stem, hr, down(hr, scale)
