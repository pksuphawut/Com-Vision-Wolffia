"""
Preprocessing — Wolffia Computer Vision Project
Task 5: crop ถังและ normalize สีทุกภาพ

Usage:
    python src/preprocess.py              # preprocess ทุกภาพ → data/processed/
    python src/preprocess.py --image x.jpg
    python src/preprocess.py --no-wb     # ปิด white balance (ถ้าสีเพี้ยน)
"""


import cv2
import numpy as np
import json
import argparse
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from coverage_estimation import detect_tank_roi, build_shared_roi


def normalize_brightness(img: np.ndarray) -> np.ndarray:
    """CLAHE บน L channel (LAB) เพื่อลด over/under-exposure"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def white_balance_grayworld(img: np.ndarray) -> np.ndarray:
    """Gray World white balance — ปรับ B/G/R ให้ค่าเฉลี่ยเท่ากัน"""
    result = img.astype(np.float32)
    b_avg, g_avg, r_avg = (
        np.mean(result[:, :, 0]),
        np.mean(result[:, :, 1]),
        np.mean(result[:, :, 2]),
    )
    avg = (b_avg + g_avg + r_avg) / 3.0
    if b_avg > 0:
        result[:, :, 0] = np.clip(result[:, :, 0] * avg / b_avg, 0, 255)
    if g_avg > 0:
        result[:, :, 1] = np.clip(result[:, :, 1] * avg / g_avg, 0, 255)
    if r_avg > 0:
        result[:, :, 2] = np.clip(result[:, :, 2] * avg / r_avg, 0, 255)
    return result.astype(np.uint8)


def crop_to_roi(img: np.ndarray, tank_mask: np.ndarray) -> tuple[np.ndarray, tuple]:
    """Crop ภาพให้พอดีกับ bounding rect ของ tank mask"""
    contours, _ = cv2.findContours(tank_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, (0, 0, img.shape[1], img.shape[0])
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    return img[y : y + h, x : x + w], (x, y, w, h)


def preprocess_image(
    image_path: str | Path,
    tank_mask: np.ndarray | None = None,
    out_dir: str | Path = "data/processed",
    apply_wb: bool = True,
) -> dict:
    path = Path(image_path)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"ไม่พบภาพ: {path}")

    h_orig, w_orig = img.shape[:2]

    # ตรวจ tank ROI
    if tank_mask is None:
        tank_mask = detect_tank_roi(img)

    if tank_mask is not None:
        if tank_mask.shape[:2] != (h_orig, w_orig):
            tank_mask = cv2.resize(tank_mask, (w_orig, h_orig), interpolation=cv2.INTER_NEAREST)
        cropped, bbox = crop_to_roi(img, tank_mask)
    else:
        # fallback: margin crop 10%
        mh, mw = int(h_orig * 0.10), int(w_orig * 0.10)
        cropped = img[mh : h_orig - mh, mw : w_orig - mw]
        bbox = (mw, mh, w_orig - 2 * mw, h_orig - 2 * mh)

    # Normalize brightness (CLAHE)
    normalized = normalize_brightness(cropped)

    # White balance (Gray World)
    result = white_balance_grayworld(normalized) if apply_wb else normalized

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_processed.jpg"
    cv2.imwrite(str(out_path), result, [cv2.IMWRITE_JPEG_QUALITY, 95])

    return {
        "image":          path.name,
        "original_size":  [w_orig, h_orig],
        "crop_bbox":      list(bbox),
        "processed_size": [result.shape[1], result.shape[0]],
        "white_balance":  apply_wb,
        "output":         str(out_path),
    }


def run_all(
    image_dir: str | Path = ".",
    apply_wb: bool = True,
) -> list[dict]:
    image_dir = Path(image_dir)
    images = sorted(image_dir.glob("LINE_ALBUM*.jpg")) or (
        sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    )
    if not images:
        print(f"ไม่พบภาพใน {image_dir}")
        return []

    # สร้าง data/raw/ และ copy ต้นฉบับ
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)
    for p in images:
        dst = raw_dir / p.name
        if not dst.exists():
            shutil.copy2(p, dst)

    print(f"สร้าง shared tank ROI จาก {len(images)} ภาพ ...")
    shared_roi = build_shared_roi(images)
    if shared_roi is None:
        print("  [ROI] ตรวจไม่พบ Wolffia — ใช้ margin crop แทน")

    results = []
    for img_path in images:
        print(f"  preprocess: {img_path.name} ...", end=" ", flush=True)
        r = preprocess_image(img_path, shared_roi, apply_wb=apply_wb)
        results.append(r)
        x, y, w, h = r["crop_bbox"]
        print(f"crop ({x},{y},{w},{h}) -> {r['processed_size'][0]}x{r['processed_size'][1]}")

    out_json = Path("data/processed/preprocess_results.json")
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nบันทึกผล: {out_json}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wolffia Preprocessing")
    parser.add_argument("--image", type=str, default=None, help="วิเคราะห์ภาพเดียว")
    parser.add_argument("--dir",   type=str, default=".",  help="โฟลเดอร์ภาพ (default: .)")
    parser.add_argument("--no-wb", dest="no_wb", action="store_true",
                        help="ปิด Gray World white balance")
    args = parser.parse_args()

    if args.image:
        r = preprocess_image(args.image, apply_wb=not args.no_wb)
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        run_all(image_dir=args.dir, apply_wb=not args.no_wb)
