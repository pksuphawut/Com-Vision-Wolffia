"""
Contamination Detection — Wolffia Computer Vision Project
Task 4: ตรวจหา dark patches (วัสดุที่ไม่ใช่ Wolffia) ภายใน biomass สีเขียว

Algorithm:
  1. สร้าง local green density map (convolution-based)
  2. หา dark pixels ที่อยู่ภายใน green neighborhood (= ฝังตัวในชีวมวล)
  3. กรอง water trails ออกด้วย aspect ratio และ solidity
  4. รายงาน blob ที่เหลือเป็น contamination

Usage:
    python src/contamination_detection.py               # วิเคราะห์ทุกภาพ
    python src/contamination_detection.py --image path.jpg
    python src/contamination_detection.py --threshold 5.0
    python src/contamination_detection.py --debug
"""

import cv2
import numpy as np
import json
import argparse
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))
from coverage_estimation import (
    WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER,
    FOAM_HSV_LOWER, FOAM_HSV_UPPER,
    detect_tank_roi, build_shared_roi,
)

# --- Parameters ---
DARK_V_MAX        = 75     # V channel threshold: pixels with V < this → "dark"
MIN_BLOB_AREA     = 400    # px² ขั้นต่ำ (กรอง noise)
MAX_ASPECT_RATIO  = 4.5    # minAreaRect aspect ratio > นี้ = water trail (skip)
MIN_SOLIDITY      = 0.25   # convex-hull fill ratio < นี้ = elongated trail (skip)
MIN_LOCAL_GREEN   = 0.15   # local green density >= นี้ = pixel อยู่ใน green zone
GREEN_WINDOW      = 81     # kernel size สำหรับ local green density (px, ต้องเป็นคี่)
DEFAULT_THRESHOLD = 5.0    # % of tank area → trigger alert


def _get_wolffia_mask(img: np.ndarray) -> np.ndarray:
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER)
    foam = cv2.inRange(hsv, FOAM_HSV_LOWER, FOAM_HSV_UPPER)
    mask = cv2.bitwise_and(mask, cv2.bitwise_not(foam))
    k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
    return mask


def _classify_blobs(candidate: np.ndarray, tank_area_px: int) -> list[dict]:
    """
    หา connected components, กรอง water trails / noise,
    และคืน list of blob dicts
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        candidate, connectivity=8
    )

    blobs = []
    blob_id = 1
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_BLOB_AREA:
            continue

        x  = int(stats[i, cv2.CC_STAT_LEFT])
        y  = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx = float(centroids[i][0])
        cy = float(centroids[i][1])

        # blob pixel coordinates (x, y)
        rows, cols = np.where(labels == i)
        pts = np.column_stack((cols, rows)).astype(np.float32)

        # Aspect ratio จาก minAreaRect (แม่นกว่า axis-aligned bbox สำหรับ tilted shapes)
        if len(pts) >= 5:
            _, (mw, mh), _ = cv2.minAreaRect(pts.reshape(-1, 1, 2))
            aspect = max(mw, mh) / max(min(mw, mh), 1.0)
        else:
            aspect = max(bw, bh) / max(min(bw, bh), 1.0)

        if aspect > MAX_ASPECT_RATIO:
            continue  # น่าจะเป็น water trail → skip

        # Solidity = area / convex-hull area (compact blob → solidity สูง)
        hull = cv2.convexHull(pts.reshape(-1, 1, 2))
        hull_area = cv2.contourArea(hull)
        solidity = area / max(hull_area, 1.0)

        if solidity < MIN_SOLIDITY:
            continue  # elongated curved trail → skip

        pct_of_tank = round(area / max(tank_area_px, 1) * 100, 4)

        blobs.append({
            "blob_id":      blob_id,
            "area_px":      area,
            "center":       [round(cx, 1), round(cy, 1)],
            "bbox":         [x, y, bw, bh],
            "pct_of_tank":  pct_of_tank,
            "aspect_ratio": round(float(aspect), 2),
            "solidity":     round(float(solidity), 3),
        })
        blob_id += 1

    return blobs


def detect_contamination(
    image_path: str | Path,
    tank_mask: np.ndarray | None = None,
    alert_threshold: float = DEFAULT_THRESHOLD,
    debug: bool = False,
) -> dict:
    path = Path(image_path)
    img  = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"ไม่พบภาพ: {path}")

    h, w = img.shape[:2]

    # 1. Tank ROI
    if tank_mask is None:
        tank_mask = detect_tank_roi(img)
    if tank_mask is None:
        mh_, mw_ = int(h * 0.10), int(w * 0.10)
        tank_mask = np.zeros((h, w), dtype=np.uint8)
        tank_mask[mh_:h - mh_, mw_:w - mw_] = 255
    if tank_mask.shape[:2] != (h, w):
        tank_mask = cv2.resize(tank_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    tank_area_px = int(np.sum(tank_mask > 0))

    # 2. Wolffia (green) mask ภายใน tank
    wolffia_mask = _get_wolffia_mask(img)
    wolffia_mask = cv2.bitwise_and(wolffia_mask, tank_mask)

    # 3. Dark pixel mask ภายใน tank (foam/bright excluded by wolffia_mask complement)
    hsv       = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]),
                            np.array([180, 255, DARK_V_MAX]))
    dark_mask = cv2.bitwise_and(dark_mask, tank_mask)

    # 4. Local green density map (box filter เร็วกว่า Gaussian สำหรับ uniform kernel)
    kernel      = np.ones((GREEN_WINDOW, GREEN_WINDOW), dtype=np.float32) / (GREEN_WINDOW ** 2)
    green_dens  = cv2.filter2D(wolffia_mask.astype(np.float32) / 255.0, -1, kernel)
    in_green_zone = (green_dens >= MIN_LOCAL_GREEN).astype(np.uint8) * 255

    # 5. Candidate = dark ∩ in_green_zone − wolffia เอง
    candidate = cv2.bitwise_and(dark_mask, in_green_zone)
    candidate = cv2.bitwise_and(candidate, cv2.bitwise_not(wolffia_mask))

    # 6. Morphological cleanup
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (12, 12))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN,  k_open)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, k_close)

    # 7. Classify blobs
    blobs = _classify_blobs(candidate, tank_area_px)

    # 8. Aggregate stats
    total_contam_px  = sum(b["area_px"] for b in blobs)
    total_contam_pct = round(total_contam_px / max(tank_area_px, 1) * 100, 2)
    alert            = total_contam_pct > alert_threshold

    # 9. Visualize ─────────────────────────────────────────────────
    vis = img.copy()

    # Semi-transparent red overlay บน candidate pixels ทั้งหมด
    red_layer = np.zeros_like(vis)
    red_layer[candidate > 0] = [0, 0, 200]
    vis = cv2.addWeighted(vis, 0.78, red_layer, 0.22, 0)

    # Wolffia highlight (เขียวจาง) เพื่อ context
    green_layer = np.zeros_like(vis)
    green_layer[wolffia_mask > 0] = [0, 180, 0]
    vis = cv2.addWeighted(vis, 0.85, green_layer, 0.15, 0)

    # Tank ROI boundary
    roi_cnts, _ = cv2.findContours(tank_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, roi_cnts, -1, (0, 255, 255), 2)

    # Bounding boxes + labels
    for blob in blobs:
        bx, by, bw, bh = blob["bbox"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
        label = f"#{blob['blob_id']}  {blob['pct_of_tank']:.3f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(by - 4, th + 4)
        cv2.rectangle(vis, (bx, ly - th - 4), (bx + tw + 4, ly), (0, 0, 180), -1)
        cv2.putText(vis, label, (bx + 2, ly - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    # Status bar (ด้านบน)
    status_color  = (0, 0, 255) if alert else (0, 210, 0)
    status_prefix = "ALERT" if alert else "OK"
    status_text   = (f"{status_prefix}: {total_contam_pct:.2f}% contamination  "
                     f"({len(blobs)} blob{'s' if len(blobs) != 1 else ''})  "
                     f"threshold={alert_threshold:.1f}%")
    cv2.rectangle(vis, (0, 0), (w, 56), (30, 30, 30), -1)
    cv2.putText(vis, status_text, (12, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, status_color, 2, cv2.LINE_AA)

    # บันทึก output image
    out_dir  = Path("outputs/contamination")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{path.stem}_contamination.jpg"
    cv2.imwrite(str(out_path), vis)

    if debug:
        dbg = Path("outputs/debug")
        dbg.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dbg / f"{path.stem}_dark_mask.jpg"),   dark_mask)
        cv2.imwrite(str(dbg / f"{path.stem}_green_zone.jpg"),  in_green_zone)
        cv2.imwrite(str(dbg / f"{path.stem}_candidate.jpg"),   candidate)

    return {
        "image":                   path.name,
        "blobs":                   blobs,
        "total_contamination_px":  total_contam_px,
        "total_contamination_pct": total_contam_pct,
        "tank_roi_px":             tank_area_px,
        "alert":                   alert,
        "alert_threshold_pct":     alert_threshold,
        "output":                  str(out_path),
    }


def run_all(
    image_dir: str | Path = ".",
    alert_threshold: float = DEFAULT_THRESHOLD,
    debug: bool = False,
) -> list[dict]:
    image_dir = Path(image_dir)
    images = sorted(image_dir.glob("LINE_ALBUM*.jpg"))
    if not images:
        images = sorted(image_dir.glob("*.jpg")) + sorted(image_dir.glob("*.png"))
    if not images:
        print(f"ไม่พบภาพใน {image_dir}")
        return []

    print(f"สร้าง shared tank ROI จาก {len(images)} ภาพ ...")
    shared_roi = build_shared_roi(images)
    if shared_roi is None:
        print("  [ROI] ไม่พบ Wolffia — ใช้ margin crop แทน")

    results = []
    for img_path in images:
        print(f"  วิเคราะห์: {img_path.name} ...", end=" ", flush=True)
        r = detect_contamination(
            img_path,
            tank_mask=shared_roi,
            alert_threshold=alert_threshold,
            debug=debug,
        )
        results.append(r)
        status = "ALERT" if r["alert"] else "OK"
        print(f"{status:5s}  {r['total_contamination_pct']:.2f}%  ({len(r['blobs'])} blobs)")

    out_dir = Path("outputs/contamination")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Summary JSON
    summary      = [{k: v for k, v in r.items() if k != "blobs"} for r in results]
    summary_path = out_dir / "contamination_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Per-image JSON
    for r in results:
        stem = Path(r["image"]).stem
        (out_dir / f"{stem}_contamination.json").write_text(
            json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Alert log
    alerts    = [r for r in results if r["alert"]]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_lines = [
        "Contamination Detection Alert Log",
        f"Generated : {timestamp}",
        f"Threshold : {alert_threshold:.1f}%",
        "=" * 60,
        "",
    ]
    if alerts:
        for r in alerts:
            log_lines.append(f"[ALERT] {r['image']}")
            log_lines.append(f"  Total contamination : {r['total_contamination_pct']:.2f}%  "
                             f"({r['total_contamination_px']:,} px)")
            log_lines.append(f"  Blobs detected      : {len(r['blobs'])}")
            for b in r["blobs"]:
                log_lines.append(
                    f"    blob_id={b['blob_id']:2d}  area={b['area_px']:,} px  "
                    f"center=({b['center'][0]:.0f},{b['center'][1]:.0f})  "
                    f"pct_of_tank={b['pct_of_tank']:.3f}%  "
                    f"aspect={b['aspect_ratio']:.2f}  solidity={b['solidity']:.3f}"
                )
            log_lines.append("")
    else:
        log_lines.append("ไม่พบ contamination เกิน threshold ในทุกภาพ")

    (out_dir / "alert_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    print(f"\nบันทึกผล:")
    print(f"  Summary JSON : {summary_path}")
    print(f"  Alert log    : {out_dir / 'alert_log.txt'}")
    print(f"  Overlays     : {out_dir}/*_contamination.jpg")

    print(f"\n--- สรุปผล Contamination Detection (threshold={alert_threshold}%) ---")
    print(f"{'Image':<35} {'Contam%':>8} {'Blobs':>6} {'Status':>8}")
    print("-" * 64)
    for r in results:
        status = "ALERT" if r["alert"] else "OK"
        print(f"{r['image']:<35} {r['total_contamination_pct']:>7.2f}%  "
              f"{len(r['blobs']):>5}  {status:>8}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wolffia Contamination Detection")
    parser.add_argument("--image",     type=str,   default=None,             help="วิเคราะห์ภาพเดียว")
    parser.add_argument("--dir",       type=str,   default=".",              help="โฟลเดอร์ภาพ")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="alert threshold %%")
    parser.add_argument("--debug",     action="store_true",                  help="บันทึก debug masks")
    args = parser.parse_args()

    if args.image:
        img_ = cv2.imread(args.image)
        if img_ is None:
            print(f"ไม่พบภาพ: {args.image}")
            sys.exit(1)
        tank_ = detect_tank_roi(img_)
        r_ = detect_contamination(
            args.image, tank_mask=tank_,
            alert_threshold=args.threshold, debug=args.debug,
        )
        print(json.dumps({k: v for k, v in r_.items() if k != "blobs"},
                         indent=2, ensure_ascii=False))
        print(f"\nBlobs ({len(r_['blobs'])}):")
        for b in r_["blobs"]:
            print(json.dumps(b, ensure_ascii=False))
    else:
        run_all(image_dir=args.dir, alert_threshold=args.threshold, debug=args.debug)
