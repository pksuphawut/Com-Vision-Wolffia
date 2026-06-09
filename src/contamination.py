"""
Contamination Detection — Wolffia Computer Vision Project
Task 4: ตรวจหา dark patches (non-Wolffia material) ภายใน green mass

กลยุทธ์:
  1. สร้าง "filled green zone" — dilate/close wolffia mask อย่างหนัก
     เพื่อให้ได้พื้นที่ที่ Wolffia ควรอยู่เต็ม
  2. หา "holes" ในพื้นที่นั้น = dark/non-green ที่ฝังอยู่ใน green mass
  3. แยกแยะ: holes ขนาดใหญ่ = water gap (ปกติ),
             holes ขนาดเล็กที่ฝังอยู่ในกลุ่มเขียว = contamination candidate
  4. คำนวณ contamination % ต่อ tank area

Usage:
    python src/contamination.py            # วิเคราะห์ทุกภาพ
    python src/contamination.py --image x.jpg
    python src/contamination.py --min-area 200   # ปรับ min blob size (px)
"""

import cv2
import numpy as np
import json
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from coverage_estimation import (
    WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER,
    FOAM_HSV_LOWER, FOAM_HSV_UPPER,
    detect_tank_roi, build_shared_roi,
)

# พื้นที่ขั้นต่ำของ contamination blob (pixel) — กรอง noise ออก
MIN_CONTAM_AREA_PX = 150

# พื้นที่สูงสุด (% ของ tank ROI) — blob ใหญ่กว่านี้ถือเป็น water gap
MAX_CONTAM_AREA_PCT = 5.0

# สีสำหรับวาด overlay
COLOR_CONTAM = (0, 0, 255)   # แดง
COLOR_WATER  = (255, 160, 0) # น้ำเงิน-ส้ม (water gap)
COLOR_TANK   = (0, 255, 255) # เหลือง (tank boundary)


def get_wolffia_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wolffia = cv2.inRange(hsv, WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER)
    foam    = cv2.inRange(hsv, FOAM_HSV_LOWER, FOAM_HSV_UPPER)
    wolffia = cv2.bitwise_and(wolffia, cv2.bitwise_not(foam))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wolffia = cv2.morphologyEx(wolffia, cv2.MORPH_CLOSE, k)
    wolffia = cv2.morphologyEx(wolffia, cv2.MORPH_OPEN, k)
    return wolffia


def get_filled_green_zone(wolffia_mask: np.ndarray) -> np.ndarray:
    """
    Close + dilate อย่างหนักเพื่อได้ "พื้นที่รวม" ที่ Wolffia ควรปกคลุม
    → ใช้เป็น reference region สำหรับหา holes ภายใน
    """
    k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    filled = cv2.morphologyEx(wolffia_mask, cv2.MORPH_CLOSE, k_big, iterations=3)
    filled = cv2.dilate(filled, k_big, iterations=1)
    return filled


def detect_contamination(
    image_path: str | Path,
    tank_mask: np.ndarray,
    min_area_px: int = MIN_CONTAM_AREA_PX,
    max_area_pct: float = MAX_CONTAM_AREA_PCT,
) -> dict:
    path = Path(image_path)
    img  = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"ไม่พบภาพ: {path}")

    h, w = img.shape[:2]
    if tank_mask.shape[:2] != (h, w):
        tank_mask = cv2.resize(tank_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    tank_px = int(np.sum(tank_mask > 0))

    # 1. Wolffia mask
    wolffia_mask = get_wolffia_mask(img)
    wolffia_in_tank = cv2.bitwise_and(wolffia_mask, tank_mask)

    # 2. Filled green zone (วงล้อมที่ Wolffia น่าจะอยู่เต็ม)
    filled_zone = get_filled_green_zone(wolffia_in_tank)
    filled_in_tank = cv2.bitwise_and(filled_zone, tank_mask)

    # 3. Holes = filled_zone ลบ wolffia_mask
    #    → พื้นที่ที่ควรเป็นเขียวแต่ไม่ใช่เขียว
    holes = cv2.bitwise_and(filled_in_tank, cv2.bitwise_not(wolffia_in_tank))

    # 4. แบ่ง connected components
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(holes, connectivity=8)

    max_area_px = tank_px * max_area_pct / 100.0
    contam_blobs = []
    water_blobs  = []
    blob_id_counter = 1

    for lbl in range(1, n_labels):  # skip background (0)
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue  # noise
        x1  = int(stats[lbl, cv2.CC_STAT_LEFT])
        y1  = int(stats[lbl, cv2.CC_STAT_TOP])
        bw  = int(stats[lbl, cv2.CC_STAT_WIDTH])
        bh  = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx  = float(centroids[lbl, 0])
        cy  = float(centroids[lbl, 1])

        aspect_ratio = round(max(bw, bh) / max(min(bw, bh), 1), 3)

        # solidity = area / convex hull area
        blob_mask = (labels == lbl).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity = 1.0
        if cnts:
            hull = cv2.convexHull(cnts[0])
            hull_area = cv2.contourArea(hull)
            solidity = round(area / hull_area, 3) if hull_area > 0 else 1.0

        blob = {
            "blob_id":      blob_id_counter,
            "area_px":      area,
            "pct_of_tank":  round(area / tank_px * 100, 3),
            "area_pct":     round(area / tank_px * 100, 3),
            "center":       [round(cx, 1), round(cy, 1)],
            "bbox":         [x1, y1, bw, bh],
            "aspect_ratio": aspect_ratio,
            "solidity":     solidity,
        }

        if area <= max_area_px:
            contam_blobs.append(blob)
            blob_id_counter += 1
        else:
            water_blobs.append(blob)

    # ─── Contamination mask ───────────────────────────────────────────────────
    contam_mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if min_area_px <= area <= max_area_px:
            contam_mask[labels == lbl] = 255

    contam_px  = int(np.sum(contam_mask > 0))
    contam_pct = round(contam_px / tank_px * 100, 3) if tank_px > 0 else 0.0

    # ─── Overlay image ────────────────────────────────────────────────────────
    output_img = img.copy()

    # Tank boundary
    tank_contours, _ = cv2.findContours(tank_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(output_img, tank_contours, -1, COLOR_TANK, 3)

    # Water gaps (น้ำเงิน-ส้ม, โปร่งใส)
    water_layer = np.zeros_like(output_img)
    for lbl in range(1, n_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area > max_area_px:
            water_layer[labels == lbl] = COLOR_WATER
    output_img = cv2.addWeighted(output_img, 0.75, water_layer, 0.25, 0)

    # Contamination (แดง, เข้มกว่า)
    contam_layer = np.zeros_like(output_img)
    contam_layer[contam_mask > 0] = COLOR_CONTAM
    output_img = cv2.addWeighted(output_img, 0.6, contam_layer, 0.4, 0)

    # วาด bounding boxes ของ contamination blobs
    for blob in contam_blobs:
        x1, y1, x2, y2 = blob["bbox"]
        cv2.rectangle(output_img, (x1, y1), (x2, y2), (0, 50, 255), 2)

    # Label
    label = (f"Contam: {contam_pct:.2f}%  "
             f"({len(contam_blobs)} blobs, {contam_px:,} px)")
    cv2.putText(output_img, label, (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    # Legend
    legend = [
        ("Contamination", COLOR_CONTAM),
        ("Water Gap",     COLOR_WATER),
    ]
    for i, (text, color) in enumerate(legend):
        ly = 90 + i * 30
        cv2.rectangle(output_img, (20, ly - 12), (38, ly + 4), color, -1)
        cv2.putText(output_img, text, (44, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

    # ─── บันทึกผล ─────────────────────────────────────────────────────────────
    out_dir = Path("outputs/contamination")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_contamination.jpg"
    cv2.imwrite(str(out_path), output_img)

    # บันทึก contamination mask เพื่อ debug
    debug_dir = Path("outputs/debug")
    debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(debug_dir / f"{path.stem}_contam_mask.jpg"), contam_mask)

    alert_threshold_pct = 5.0
    alert = contam_pct >= alert_threshold_pct

    return {
        "image":                  path.name,
        "tank_px":                tank_px,
        "contam_px":              contam_px,
        "contam_pct":             contam_pct,
        # aliases used by app.py
        "total_contamination_px":  contam_px,
        "total_contamination_pct": contam_pct,
        "alert_threshold_pct":     alert_threshold_pct,
        "alert":                   alert,
        "n_contam_blobs":          len(contam_blobs),
        "n_water_blobs":           len(water_blobs),
        "contam_blobs":            contam_blobs,
        "blobs":                   contam_blobs,
        "output":                  str(out_path),
    }


def run_all(image_dir: str | Path = ".") -> None:
    image_dir = Path(image_dir)
    images    = sorted(image_dir.glob("LINE_ALBUM*.jpg"))
    if not images:
        images = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    if not images:
        print(f"ไม่พบภาพใน {image_dir}")
        return

    print(f"สร้าง shared tank ROI จาก {len(images)} ภาพ ...")
    shared_roi = build_shared_roi(images)
    if shared_roi is None:
        print("  [ROI] ไม่สามารถตรวจหา tank ROI ได้")
        return

    all_results = []
    for img_path in images:
        print(f"  วิเคราะห์: {img_path.name} ...", end=" ", flush=True)
        r = detect_contamination(img_path, shared_roi)
        all_results.append(r)
        print(f"contam = {r['contam_pct']:.2f}%  "
              f"({r['n_contam_blobs']} blobs | "
              f"{r['n_water_blobs']} water gaps)")

    # บันทึก summary JSON (ไม่รวม blob list)
    summary = [{k: v for k, v in r.items() if k != "contam_blobs"} for r in all_results]
    out_json = Path("outputs/contamination/contamination_summary.json")
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # บันทึก full JSON (per-image)
    for r in all_results:
        stem = Path(r["image"]).stem
        per_path = Path("outputs/contamination") / f"{stem}_contamination.json"
        per_path.write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nบันทึกผล: outputs/contamination/")
    print(f"\n--- สรุป Contamination Detection ---")
    print(f"{'Image':<35} {'Contam%':>9} {'Blobs':>7} {'WaterGap':>10}")
    print("-" * 65)
    for r in all_results:
        flag = " (!)" if r["contam_pct"] > 2.0 else ""
        print(f"{r['image']:<35} "
              f"{r['contam_pct']:>8.2f}%  "
              f"{r['n_contam_blobs']:>6}  "
              f"{r['n_water_blobs']:>9}{flag}")
    avg_c = sum(r["contam_pct"] for r in all_results) / len(all_results)
    print(f"\nContamination เฉลี่ย: {avg_c:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wolffia Contamination Detection")
    parser.add_argument("--image",     type=str,   default=None)
    parser.add_argument("--dir",       type=str,   default=".")
    parser.add_argument("--min-area",  type=int,   default=MIN_CONTAM_AREA_PX,
                        dest="min_area", help="minimum contamination blob size (px)")
    parser.add_argument("--max-pct",   type=float, default=MAX_CONTAM_AREA_PCT,
                        dest="max_pct",  help="max blob area as %% of tank (above = water gap)")
    args = parser.parse_args()

    if args.image:
        import cv2 as _cv2
        img = _cv2.imread(args.image)
        if img is None:
            print(f"ไม่พบภาพ: {args.image}")
            sys.exit(1)
        tank = detect_tank_roi(img)
        if tank is None:
            print("ตรวจไม่พบ tank ROI")
            sys.exit(1)
        r = detect_contamination(args.image, tank,
                                 min_area_px=args.min_area,
                                 max_area_pct=args.max_pct)
        print(json.dumps({k: v for k, v in r.items() if k != "contam_blobs"},
                         indent=2, ensure_ascii=False))
    else:
        run_all(image_dir=args.dir)
