"""
Coverage Estimation — Wolffia Computer Vision Project
Task 1: คำนวณ % พื้นที่ผิวถังที่ถูกปกคลุมด้วย Wolffia

Usage:
    python src/coverage_estimation.py                  # วิเคราะห์ทุกภาพใน dir ปัจจุบัน
    python src/coverage_estimation.py --image path.jpg # วิเคราะห์ภาพเดียว
    python src/coverage_estimation.py --debug          # บันทึก debug masks
"""

import cv2
import numpy as np
import json
import argparse
from pathlib import Path

# HSV range สำหรับ Wolffia (สีเขียวสด–เขียวเข้ม)
WOLFFIA_HSV_LOWER = np.array([28, 40, 35])
WOLFFIA_HSV_UPPER = np.array([90, 255, 255])

# โฟม/แสงสะท้อนจากปั๊ม (ขาว: S ต่ำ, V สูง)
FOAM_HSV_LOWER = np.array([0, 0, 190])
FOAM_HSV_UPPER = np.array([180, 50, 255])


def detect_tank_roi(image: np.ndarray) -> np.ndarray:
    """
    ตรวจหา ROI ถังจาก Wolffia:
    1. Erode green mask อย่างหนักเพื่อเหลือแค่ dense core (ตัด false positive บน PVC)
    2. หา largest contour → bounding rect = ขอบถัง
    3. ขยาย bounding rect เล็กน้อยเพื่อรวม water gap และขอบถัง
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, w = image.shape[:2]

    green = cv2.inRange(hsv, WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER)
    foam = cv2.inRange(hsv, FOAM_HSV_LOWER, FOAM_HSV_UPPER)
    green = cv2.bitwise_and(green, cv2.bitwise_not(foam))

    # Erode อย่างหนักก่อน → ตัด small spots บน PVC/pump ออก
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
    eroded = cv2.erode(green, k_erode, iterations=3)

    # Close เล็กน้อยเพื่อเชื่อม blob ในถัง
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    eroded = cv2.morphologyEx(eroded, cv2.MORPH_CLOSE, k_close, iterations=2)

    contours, _ = cv2.findContours(eroded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < h * w * 0.05:
        return None

    # Bounding rect ของ dense Wolffia core
    x, y, bw, bh = cv2.boundingRect(largest)

    # ขยาย ~5% ของขนาดภาพรอบด้าน เพื่อรวม water gap และขอบถัง
    pad = int(min(h, w) * 0.05)
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w, x + bw + pad)
    y2 = min(h, y + bh + pad)

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    roi_mask[y1:y2, x1:x2] = 255
    return roi_mask


def estimate_coverage(image_path: str | Path, shared_roi: np.ndarray | None = None,
                      debug: bool = False) -> dict:
    path = Path(image_path)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"ไม่พบภาพ: {path}")

    h, w = img.shape[:2]

    # 1. ใช้ shared ROI ถ้ามี — resize ถ้า off-by-1px (เช่น 1477 vs 1478)
    if shared_roi is not None:
        if shared_roi.shape[:2] != (h, w):
            tank_mask = cv2.resize(shared_roi, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            tank_mask = shared_roi
        method = "shared_roi"
    else:
        tank_mask = detect_tank_roi(img)
        method = "tank_roi" if tank_mask is not None else "margin_crop"

    if tank_mask is None:
        mh, mw = int(h * 0.10), int(w * 0.10)
        tank_mask = np.zeros((h, w), dtype=np.uint8)
        tank_mask[mh:h - mh, mw:w - mw] = 255
        method = "margin_crop"

    roi_px = int(np.sum(tank_mask > 0))

    # 2. Wolffia mask (HSV threshold)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wolffia_mask = cv2.inRange(hsv, WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER)

    # 3. กรองโฟม/แสงสะท้อน
    foam_mask = cv2.inRange(hsv, FOAM_HSV_LOWER, FOAM_HSV_UPPER)
    wolffia_mask = cv2.bitwise_and(wolffia_mask, cv2.bitwise_not(foam_mask))

    # 4. Morphological cleanup
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wolffia_mask = cv2.morphologyEx(wolffia_mask, cv2.MORPH_CLOSE, k)
    wolffia_mask = cv2.morphologyEx(wolffia_mask, cv2.MORPH_OPEN, k)

    # 5. นับเฉพาะ Wolffia ภายใน ROI ถัง
    wolffia_in_tank = cv2.bitwise_and(wolffia_mask, tank_mask)
    wolffia_px = int(np.sum(wolffia_in_tank > 0))
    coverage_pct = round(wolffia_px / roi_px * 100, 2) if roi_px > 0 else 0.0

    # 6. สร้าง overlay image
    output_img = img.copy()
    # วาด tank ROI boundary (สีเหลือง)
    contours_roi, _ = cv2.findContours(tank_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output_img, contours_roi, -1, (0, 255, 255), 3)
    # Wolffia highlight (สีเขียวสว่าง)
    green_layer = np.zeros_like(output_img)
    green_layer[wolffia_in_tank > 0] = [0, 255, 0]
    output_img = cv2.addWeighted(output_img, 0.6, green_layer, 0.4, 0)

    # Label
    label = f"Coverage: {coverage_pct}%  [{method}]"
    cv2.putText(output_img, label, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)

    # 7. บันทึกผล
    out_dir = Path("outputs/coverage")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_coverage.jpg"
    cv2.imwrite(str(out_path), output_img)

    if debug:
        debug_dir = Path("outputs/debug")
        debug_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_dir / f"{path.stem}_tank_mask.jpg"), tank_mask)
        cv2.imwrite(str(debug_dir / f"{path.stem}_wolffia_mask.jpg"), wolffia_in_tank)

    return {
        "image": path.name,
        "coverage_pct": coverage_pct,
        "wolffia_px": wolffia_px,
        "tank_roi_px": roi_px,
        "method": method,
        "output": str(out_path),
    }


def build_shared_roi(images: list[Path]) -> np.ndarray | None:
    """
    สร้าง ROI ร่วมจากทุกภาพ:
    หาภาพที่มี green pixels มากที่สุด (coverage หนาแน่นที่สุด) แล้วใช้ ROI ของมัน
    เป็น reference สำหรับทุกภาพ → ROI คงที่ข้ามภาพ
    """
    best_img, best_green_px = None, 0
    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            continue
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        foam = cv2.inRange(hsv, FOAM_HSV_LOWER, FOAM_HSV_UPPER)
        green = cv2.inRange(hsv, WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER)
        green = cv2.bitwise_and(green, cv2.bitwise_not(foam))
        px = int(np.sum(green > 0))
        if px > best_green_px:
            best_green_px, best_img = px, img

    if best_img is None:
        return None

    print(f"  [ROI reference] ใช้ภาพที่มี green สูงสุด ({best_green_px:,} px)")
    return detect_tank_roi(best_img)


def run_all(image_dir: str | Path = ".", debug: bool = False) -> list[dict]:
    image_dir = Path(image_dir)
    images = sorted(image_dir.glob("LINE_ALBUM*.jpg")) or \
             sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))

    if not images:
        print(f"ไม่พบภาพใน {image_dir}")
        return []

    # สร้าง shared ROI จากภาพ reference (green หนาแน่นสุด)
    shared_roi = build_shared_roi(images)
    if shared_roi is None:
        print("  [ROI] ไม่พบ Wolffia — ใช้ margin crop แทน")

    results = []
    for img_path in images:
        print(f"  วิเคราะห์: {img_path.name} ...", end=" ", flush=True)
        result = estimate_coverage(img_path, shared_roi=shared_roi, debug=debug)
        results.append(result)
        print(f"coverage = {result['coverage_pct']}%  (method: {result['method']})")

    out_json = Path("outputs/coverage_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nบันทึกผล: {out_json}")

    avg = round(sum(r["coverage_pct"] for r in results) / len(results), 2)
    print(f"Coverage เฉลี่ย: {avg}%")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, default=None)
    parser.add_argument("--dir", type=str, default=".")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if args.image:
        r = estimate_coverage(args.image, debug=args.debug)
        print(json.dumps(r, indent=2, ensure_ascii=False))
    else:
        run_all(image_dir=args.dir, debug=args.debug)