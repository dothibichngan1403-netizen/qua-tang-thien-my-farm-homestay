# -*- coding: utf-8 -*-
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ["PYTHONUTF8"] = "1"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def ensure_packages():
    missing = []
    for mod, pkg in [("PIL", "pillow"), ("cv2", "opencv-python-headless"), ("numpy", "numpy")]:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[PIP] Installing missing packages: {missing}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_packages()

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

SCRIPT_DIR = Path(__file__).resolve().parent
IMAGES_DIR = SCRIPT_DIR / "assets" / "images"
BACKUP_RAW_DIR = Path(r"D:\AntiGravity\Temp\qua-tang-thien-my-farm-homestay\raw_images")
REPORT_PATH = Path(r"D:\AntiGravity\Temp\qua-tang-thien-my-farm-homestay\enhance_report.json")


def pil_to_bgr(im: Image.Image) -> np.ndarray:
    arr = np.array(im, dtype=np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def enhance_single_image(src_path: Path, dst_path: Path) -> dict:
    with Image.open(src_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        orig_w, orig_h = im.size

    bgr = pil_to_bgr(im)

    # 1. Khử nhiễu hạt nhẹ
    if max(orig_w, orig_h) > 2200:
        denoised = cv2.bilateralFilter(bgr, d=5, sigmaColor=20, sigmaSpace=20)
    else:
        denoised = cv2.fastNlMeansDenoisingColored(
            bgr, None, h=3, hColor=3, templateWindowSize=7, searchWindowSize=21
        )

    # 2. Cân bằng tương phản cục bộ dịu (CLAHE khử lớp sương mờ trên kênh L)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_ch)
    l_out = cv2.addWeighted(l_clahe, 0.55, l_ch, 0.45, 0)
    balanced_bgr = cv2.cvtColor(cv2.merge((l_out, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    im_out = bgr_to_pil(balanced_bgr)
    upscaled = False

    # 3. Nếu chiều rộng < 1000px -> nâng độ phân giải 2x bằng Lanczos + làm mịn viền nhẹ
    if orig_w < 1000:
        upscaled = True
        new_size = (orig_w * 2, orig_h * 2)
        im_up = im_out.resize(new_size, Image.Resampling.LANCZOS)
        up_bgr = pil_to_bgr(im_up)
        smooth_bgr = cv2.bilateralFilter(up_bgr, d=5, sigmaColor=18, sigmaSpace=18)
        blended_bgr = cv2.addWeighted(smooth_bgr, 0.35, up_bgr, 0.65, 0)
        im_out = bgr_to_pil(blended_bgr)

    # 4. Tăng độ sắc nét biên vừa phải (Unsharp Mask) + độ tươi tự nhiên +5%
    if upscaled:
        im_out = im_out.filter(ImageFilter.UnsharpMask(radius=1.6, percent=105, threshold=5))
    else:
        im_out = im_out.filter(ImageFilter.UnsharpMask(radius=1.4, percent=115, threshold=4))

    im_out = ImageEnhance.Color(im_out).enhance(1.05)

    # 5. Lưu JPEG tối ưu web
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    im_out.save(dst_path, "JPEG", quality=90, optimize=True, progressive=True, subsampling=0)
    if dst_path.stat().st_size > 1_200_000:
        im_out.save(dst_path, "JPEG", quality=84, optimize=True, progressive=True, subsampling=0)

    size_kb = round(dst_path.stat().st_size / 1024, 1)
    return {
        "file": dst_path.name,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "new_w": im_out.width,
        "new_h": im_out.height,
        "upscaled_2x": upscaled,
        "size_kb": size_kb,
    }


def main():
    if not IMAGES_DIR.exists():
        print(f"[ERROR] Missing images dir: {IMAGES_DIR}")
        sys.exit(1)

    BACKUP_RAW_DIR.mkdir(parents=True, exist_ok=True)
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    files = sorted([p for p in IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts])
    if not files:
        print("[WARN] No image files found in assets/images/")
        return

    report = []
    print(f"[ENHANCE] Processing {len(files)} images in {IMAGES_DIR}")
    for img_path in files:
        raw_copy = BACKUP_RAW_DIR / img_path.name
        if not raw_copy.exists():
            shutil.copy2(img_path, raw_copy)
        src = raw_copy if raw_copy.exists() else img_path
        dst = img_path.with_suffix(".jpg")
        info = enhance_single_image(src, dst)
        if dst != img_path and img_path.exists():
            img_path.unlink()
        report.append(info)
        tag = "2x" if info["upscaled_2x"] else "1x"
        print(
            f"  {info['file']:16s} | {info['orig_w']}x{info['orig_h']} -> {info['new_w']}x{info['new_h']} ({tag}) | {info['size_kb']} KB"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved enhancement report to {REPORT_PATH}")


if __name__ == "__main__":
    main()
