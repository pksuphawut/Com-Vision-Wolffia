"""
Density Analysis — Wolffia Computer Vision Project
Task 2: วิเคราะห์ความหนาแน่น Wolffia ด้วย grid-based heatmap

Usage:
    python src/density_analysis.py                  # วิเคราะห์ทุกภาพ
    python src/density_analysis.py --image path.jpg
    python src/density_analysis.py --grid 20        # ขนาด grid NxN (default: 20)
"""

import cv2
import numpy as np
import json
import csv
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from coverage_estimation import (
    WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER,
    FOAM_HSV_LOWER, FOAM_HSV_UPPER,
    detect_tank_roi, build_shared_roi,
)

DENSE_THRESHOLD  = 66.0  # coverage_pct >= ค่านี้ = Dense
SPARSE_THRESHOLD = 33.0  # coverage_pct <  ค่านี้ = Sparse (ระหว่าง = Moderate)

ZONE_COLOR_BGR = {
    "Dense":    (0,   0, 220),   # แดง
    "Moderate": (0, 165, 255),   # ส้ม
    "Sparse":   (220,  0,   0),  # น้ำเงิน
}


def classify_zone(coverage_pct: float) -> str:
    if coverage_pct >= DENSE_THRESHOLD:
        return "Dense"
    elif coverage_pct >= SPARSE_THRESHOLD:
        return "Moderate"
    return "Sparse"


def get_wolffia_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    wolffia = cv2.inRange(hsv, WOLFFIA_HSV_LOWER, WOLFFIA_HSV_UPPER)
    foam    = cv2.inRange(hsv, FOAM_HSV_LOWER, FOAM_HSV_UPPER)
    wolffia = cv2.bitwise_and(wolffia, cv2.bitwise_not(foam))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    wolffia = cv2.morphologyEx(wolffia, cv2.MORPH_CLOSE, k)
    wolffia = cv2.morphologyEx(wolffia, cv2.MORPH_OPEN, k)
    return wolffia


def build_heatmap_overlay(img: np.ndarray, cells: list[dict],
                          tank_contours, grid_n: int, bx: int, by: int,
                          bw: int, bh: int) -> np.ndarray:
    """วาด zone-colored grid บนภาพต้นฉบับ"""
    h, w = img.shape[:2]
    overlay = img.copy()

    for cell in cells:
        x1, y1, x2, y2 = cell["bbox"]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), ZONE_COLOR_BGR[cell["zone"]], -1)

    result = cv2.addWeighted(img, 0.45, overlay, 0.55, 0)

    # Grid lines
    row_edges = np.linspace(by, by + bh, grid_n + 1).astype(int)
    col_edges = np.linspace(bx, bx + bw, grid_n + 1).astype(int)
    for gy in row_edges:
        cv2.line(result, (bx, gy), (bx + bw, gy), (180, 180, 180), 1)
    for gx in col_edges:
        cv2.line(result, (gx, by), (gx, by + bh), (180, 180, 180), 1)

    cv2.drawContours(result, tank_contours, -1, (0, 255, 255), 2)

    # Legend
    legend = [
        (f"Dense   (>= {DENSE_THRESHOLD:.0f}%)",   "Dense"),
        (f"Moderate ({SPARSE_THRESHOLD:.0f}-{DENSE_THRESHOLD:.0f}%)", "Moderate"),
        (f"Sparse  (<  {SPARSE_THRESHOLD:.0f}%)",   "Sparse"),
    ]
    lx, ly = 15, 15
    for i, (label, zone) in enumerate(legend):
        cy = ly + i * 28
        cv2.rectangle(result, (lx, cy), (lx + 16, cy + 16), ZONE_COLOR_BGR[zone], -1)
        cv2.rectangle(result, (lx, cy), (lx + 16, cy + 16), (255, 255, 255), 1)
        cv2.putText(result, label, (lx + 22, cy + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    n_dense    = sum(1 for c in cells if c["zone"] == "Dense")
    n_moderate = sum(1 for c in cells if c["zone"] == "Moderate")
    n_sparse   = sum(1 for c in cells if c["zone"] == "Sparse")
    footer = (f"Grid {grid_n}x{grid_n}  |  "
              f"Dense:{n_dense}  Moderate:{n_moderate}  Sparse:{n_sparse}")
    cv2.putText(result, footer, (15, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return result


def build_pure_heatmap(img: np.ndarray, cells: list[dict]) -> np.ndarray:
    """สร้าง Jet colormap heatmap (0%=น้ำเงิน, 100%=แดง)"""
    canvas = np.zeros_like(img)
    for cell in cells:
        x1, y1, x2, y2 = cell["bbox"]
        val = int(cell["coverage_pct"] / 100.0 * 255)
        val = max(0, min(255, val))
        gray_px = np.array([[[val]]], dtype=np.uint8)
        color = cv2.applyColorMap(gray_px, cv2.COLORMAP_JET)[0, 0].tolist()
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)

    # Colorbar ด้านขวา
    h, w = img.shape[:2]
    bar_x  = w - 35
    bar_y1 = 30
    bar_y2 = h - 30
    bar_h  = bar_y2 - bar_y1
    for py in range(bar_h):
        val = int((1.0 - py / bar_h) * 255)
        gray_px = np.array([[[val]]], dtype=np.uint8)
        color = cv2.applyColorMap(gray_px, cv2.COLORMAP_JET)[0, 0].tolist()
        cv2.line(canvas, (bar_x, bar_y1 + py), (bar_x + 15, bar_y1 + py), color, 1)
    cv2.rectangle(canvas, (bar_x, bar_y1), (bar_x + 15, bar_y2), (200, 200, 200), 1)
    cv2.putText(canvas, "100%", (bar_x - 38, bar_y1 + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, " 50%", (bar_x - 38, bar_y1 + bar_h // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, "  0%", (bar_x - 38, bar_y2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def analyze_density(image_path: str | Path, tank_mask: np.ndarray,
                    grid_n: int = 20) -> dict:
    path = Path(image_path)
    img  = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"ไม่พบภาพ: {path}")

    h, w = img.shape[:2]
    if tank_mask.shape[:2] != (h, w):
        tank_mask = cv2.resize(tank_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    wolffia_mask    = get_wolffia_mask(img)
    wolffia_in_tank = cv2.bitwise_and(wolffia_mask, tank_mask)

    # Bounding rect ของ tank mask
    contours, _ = cv2.findContours(tank_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError(f"ไม่พบ tank ROI ใน {path.name}")
    bx, by, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))

    # Grid edges (linspace ให้แน่นอน ไม่ล้นขอบ)
    row_edges = np.linspace(by, by + bh, grid_n + 1).astype(int)
    col_edges = np.linspace(bx, bx + bw, grid_n + 1).astype(int)

    cells = []
    for row in range(grid_n):
        for col in range(grid_n):
            y1 = int(row_edges[row])
            y2 = int(row_edges[row + 1])
            x1 = int(col_edges[col])
            x2 = int(col_edges[col + 1])

            tank_px    = int(np.sum(tank_mask[y1:y2, x1:x2] > 0))
            if tank_px == 0:
                continue  # cell อยู่นอก ROI

            wolffia_px = int(np.sum(wolffia_in_tank[y1:y2, x1:x2] > 0))
            cov_pct    = round(wolffia_px / tank_px * 100, 2)

            cells.append({
                "cell":         [row, col],
                "zone":         classify_zone(cov_pct),
                "coverage_pct": cov_pct,
                "wolffia_px":   wolffia_px,
                "tank_px":      tank_px,
                "bbox":         [x1, y1, x2, y2],
            })

    n_dense    = sum(1 for c in cells if c["zone"] == "Dense")
    n_moderate = sum(1 for c in cells if c["zone"] == "Moderate")
    n_sparse   = sum(1 for c in cells if c["zone"] == "Sparse")

    out_dir = Path("outputs/density")
    out_dir.mkdir(parents=True, exist_ok=True)

    overlay_img = build_heatmap_overlay(
        img, cells, contours, grid_n, bx, by, bw, bh)
    heatmap_img = build_pure_heatmap(img, cells)

    overlay_path = out_dir / f"{path.stem}_density_overlay.jpg"
    heatmap_path = out_dir / f"{path.stem}_heatmap.jpg"
    cv2.imwrite(str(overlay_path), overlay_img)
    cv2.imwrite(str(heatmap_path), heatmap_img)

    return {
        "image":        path.name,
        "grid_size":    [grid_n, grid_n],
        "total_cells":  len(cells),
        "n_dense":      n_dense,
        "n_moderate":   n_moderate,
        "n_sparse":     n_sparse,
        "overlay_path": str(overlay_path),
        "heatmap_path": str(heatmap_path),
        "cells":        cells,
    }


def run_all(image_dir: str | Path = ".", grid_n: int = 20) -> None:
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
        result = analyze_density(img_path, shared_roi, grid_n=grid_n)
        all_results.append(result)
        print(f"Dense:{result['n_dense']:3d}  Moderate:{result['n_moderate']:3d}  "
              f"Sparse:{result['n_sparse']:3d}  (จาก {result['total_cells']} cells)")

    out_dir = Path("outputs/density")

    # JSON รวม (ไม่รวม cell list ขนาดใหญ่ในไฟล์ summary)
    summary = [
        {k: v for k, v in r.items() if k != "cells"}
        for r in all_results
    ]
    json_summary_path = out_dir / "density_summary.json"
    json_summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # JSON เต็ม (per-image, บันทึกแยกไฟล์)
    for r in all_results:
        stem = Path(r["image"]).stem
        per_img_path = out_dir / f"{stem}_density.json"
        per_img_path.write_text(
            json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # CSV รวม (cell-level ทุกภาพ)
    csv_path = out_dir / "density_cells.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "image", "row", "col", "zone", "coverage_pct",
            "wolffia_px", "tank_px", "x1", "y1", "x2", "y2",
        ])
        writer.writeheader()
        for r in all_results:
            for cell in r["cells"]:
                writer.writerow({
                    "image":        r["image"],
                    "row":          cell["cell"][0],
                    "col":          cell["cell"][1],
                    "zone":         cell["zone"],
                    "coverage_pct": cell["coverage_pct"],
                    "wolffia_px":   cell["wolffia_px"],
                    "tank_px":      cell["tank_px"],
                    "x1":           cell["bbox"][0],
                    "y1":           cell["bbox"][1],
                    "x2":           cell["bbox"][2],
                    "y2":           cell["bbox"][3],
                })

    print(f"\nบันทึกผล:")
    print(f"  JSON summary : {json_summary_path}")
    print(f"  CSV cells    : {csv_path}")
    print(f"  Overlays     : {out_dir}/*_density_overlay.jpg")
    print(f"  Heatmaps     : {out_dir}/*_heatmap.jpg")

    # สรุปผล
    print("\n--- สรุปผล Density Analysis ---")
    print(f"{'Image':<35} {'Dense':>6} {'Mod':>6} {'Sparse':>7}")
    print("-" * 58)
    for r in all_results:
        total = r["total_cells"]
        print(f"{r['image']:<35} "
              f"{r['n_dense']:>5} ({r['n_dense']/total*100:4.1f}%)  "
              f"{r['n_moderate']:>5} ({r['n_moderate']/total*100:4.1f}%)  "
              f"{r['n_sparse']:>5} ({r['n_sparse']/total*100:4.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Wolffia Density Analysis")
    parser.add_argument("--image", type=str, default=None, help="วิเคราะห์ภาพเดียว")
    parser.add_argument("--dir",   type=str, default=".",  help="โฟลเดอร์ภาพ")
    parser.add_argument("--grid",  type=int, default=20,   help="ขนาด grid NxN")
    args = parser.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"ไม่พบภาพ: {args.image}")
            sys.exit(1)
        tank = detect_tank_roi(img)
        if tank is None:
            print("ตรวจไม่พบ tank ROI")
            sys.exit(1)
        r = analyze_density(args.image, tank, grid_n=args.grid)
        print(json.dumps({k: v for k, v in r.items() if k != "cells"},
                         indent=2, ensure_ascii=False))
    else:
        run_all(image_dir=args.dir, grid_n=args.grid)
