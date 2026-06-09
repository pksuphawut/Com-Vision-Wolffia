"""
Wolffia Vision — Pipeline Validation Tests
รัน: python -m pytest tests/ -v

ทดสอบ:
  1. Coverage estimation สำหรับทุกภาพ (ผล +/- 5% จาก reference)
  2. Preprocessing pipeline ไม่ crash และ output size ถูกต้อง
  3. Contamination detection ไม่ crash และ contam_pct อยู่ในช่วง [0, 100]
  4. Density analysis structure ถูกต้อง
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from coverage_estimation import estimate_coverage, detect_tank_roi, build_shared_roi
from preprocess import preprocess_image, normalize_brightness, white_balance_grayworld
from contamination import detect_contamination
from density_analysis import analyze_density

IMAGES = sorted(ROOT.glob("LINE_ALBUM*.jpg"))

# ─── Reference values จากการรันครั้งแรก (expected +/- TOLERANCE) ─────────────
COVERAGE_REFERENCE = {
    "LINE_ALBUM_4669_260604_1.jpg": 67.08,
    "LINE_ALBUM_4669_260604_2.jpg": 71.60,
    "LINE_ALBUM_4669_260604_3.jpg": 80.50,
    "LINE_ALBUM_4669_260604_4.jpg": 88.09,
    "LINE_ALBUM_4669_260604_5.jpg": 86.20,
    "LINE_ALBUM_4669_260604_6.jpg": 76.70,
    "LINE_ALBUM_4669_260604_7.jpg": 71.57,
}
TOLERANCE = 5.0  # ± percentage points


# ─── Fixtures ─────────────────────────────────────────────────────────────────
@pytest.fixture(scope="session")
def shared_roi():
    assert IMAGES, "ไม่พบภาพ LINE_ALBUM*.jpg ใน project root"
    roi = build_shared_roi(IMAGES)
    assert roi is not None, "build_shared_roi คืนค่า None"
    return roi


@pytest.fixture(scope="session")
def first_image():
    return IMAGES[0]


# ─── Coverage Tests ───────────────────────────────────────────────────────────
class TestCoverage:
    def test_images_found(self):
        assert len(IMAGES) == 7, f"คาดหวัง 7 ภาพ แต่พบ {len(IMAGES)}"

    def test_tank_roi_detected(self, shared_roi):
        assert shared_roi is not None
        assert shared_roi.ndim == 2
        nonzero = np.sum(shared_roi > 0)
        assert nonzero > 100_000, f"ROI เล็กเกินไป: {nonzero} px"

    @pytest.mark.parametrize("img_path", IMAGES)
    def test_coverage_within_reference(self, img_path, shared_roi, tmp_path):
        result = estimate_coverage(img_path, shared_roi=shared_roi, debug=False)
        expected = COVERAGE_REFERENCE.get(img_path.name)
        assert expected is not None, f"ไม่มี reference สำหรับ {img_path.name}"
        diff = abs(result["coverage_pct"] - expected)
        assert diff <= TOLERANCE, (
            f"{img_path.name}: coverage={result['coverage_pct']:.2f}% "
            f"expected={expected}% diff={diff:.2f}%"
        )

    def test_coverage_result_keys(self, first_image, shared_roi):
        result = estimate_coverage(first_image, shared_roi=shared_roi)
        for key in ("image", "coverage_pct", "wolffia_px", "tank_roi_px", "method"):
            assert key in result, f"ขาด key: {key}"

    def test_coverage_pct_in_range(self, shared_roi):
        for img_path in IMAGES:
            r = estimate_coverage(img_path, shared_roi=shared_roi)
            assert 0.0 <= r["coverage_pct"] <= 100.0, (
                f"{img_path.name}: coverage_pct={r['coverage_pct']} ออกนอกช่วง [0,100]"
            )


# ─── Preprocessing Tests ──────────────────────────────────────────────────────
class TestPreprocess:
    def test_normalize_brightness_shape(self, first_image):
        img = cv2.imread(str(first_image))
        result = normalize_brightness(img)
        assert result.shape == img.shape

    def test_white_balance_shape(self, first_image):
        img = cv2.imread(str(first_image))
        result = white_balance_grayworld(img)
        assert result.shape == img.shape

    def test_preprocess_output_exists(self, first_image, shared_roi, tmp_path):
        r = preprocess_image(first_image, tank_mask=shared_roi, out_dir=tmp_path)
        assert Path(r["output"]).exists(), "ไม่พบไฟล์ output"

    def test_preprocess_crop_reduces_size(self, first_image, shared_roi, tmp_path):
        r = preprocess_image(first_image, tank_mask=shared_roi, out_dir=tmp_path)
        orig_w, orig_h = r["original_size"]
        proc_w, proc_h = r["processed_size"]
        assert proc_w <= orig_w and proc_h <= orig_h, (
            f"processed ({proc_w}x{proc_h}) ใหญ่กว่า original ({orig_w}x{orig_h})"
        )

    def test_preprocess_result_keys(self, first_image, shared_roi, tmp_path):
        r = preprocess_image(first_image, tank_mask=shared_roi, out_dir=tmp_path)
        for key in ("image", "original_size", "crop_bbox", "processed_size", "output"):
            assert key in r


# ─── Contamination Tests ──────────────────────────────────────────────────────
class TestContamination:
    def test_contam_pct_in_range(self, shared_roi):
        for img_path in IMAGES:
            r = detect_contamination(img_path, shared_roi)
            assert 0.0 <= r["contam_pct"] <= 100.0, (
                f"{img_path.name}: contam_pct={r['contam_pct']} ออกนอกช่วง"
            )

    def test_contam_result_keys(self, first_image, shared_roi):
        r = detect_contamination(first_image, shared_roi)
        for key in ("image", "tank_px", "contam_px", "contam_pct",
                    "n_contam_blobs", "n_water_blobs", "output"):
            assert key in r

    def test_contam_output_exists(self, first_image, shared_roi):
        r = detect_contamination(first_image, shared_roi)
        assert Path(r["output"]).exists()

    def test_contam_px_consistent(self, first_image, shared_roi):
        r = detect_contamination(first_image, shared_roi)
        assert r["contam_px"] <= r["tank_px"], "contam_px > tank_px"
        calc_pct = r["contam_px"] / r["tank_px"] * 100
        assert abs(calc_pct - r["contam_pct"]) < 0.1


# ─── Density Tests ────────────────────────────────────────────────────────────
class TestDensity:
    def test_density_cells_sum(self, first_image, shared_roi):
        r = analyze_density(first_image, shared_roi, grid_n=10)
        assert r["n_dense"] + r["n_moderate"] + r["n_sparse"] == r["total_cells"]

    def test_density_grid_size(self, first_image, shared_roi):
        r = analyze_density(first_image, shared_roi, grid_n=10)
        assert r["grid_size"] == [10, 10]
        assert r["total_cells"] <= 100  # 10x10 grid (บาง cell อาจอยู่นอก ROI)

    def test_density_result_keys(self, first_image, shared_roi):
        r = analyze_density(first_image, shared_roi, grid_n=10)
        for key in ("image", "grid_size", "total_cells",
                    "n_dense", "n_moderate", "n_sparse"):
            assert key in r


# ─── Saved outputs validation ─────────────────────────────────────────────────
class TestSavedOutputs:
    def test_coverage_json_exists(self):
        p = ROOT / "outputs" / "coverage_results.json"
        assert p.exists()

    def test_coverage_json_has_7_entries(self):
        p = ROOT / "outputs" / "coverage_results.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        assert len(data) == 7

    def test_density_summary_exists(self):
        p = ROOT / "outputs" / "density" / "density_summary.json"
        assert p.exists()

    def test_contamination_summary_exists(self):
        p = ROOT / "outputs" / "contamination" / "contamination_summary.json"
        assert p.exists()

    def test_growth_json_exists(self):
        p = ROOT / "outputs" / "growth" / "growth_tracking.json"
        assert p.exists()

    def test_processed_images_exist(self):
        proc_dir = ROOT / "data" / "processed"
        proc_images = list(proc_dir.glob("*_processed.jpg"))
        assert len(proc_images) == 7, f"คาดหวัง 7 processed images แต่พบ {len(proc_images)}"

    def test_raw_images_copied(self):
        raw_dir = ROOT / "data" / "raw"
        raw_images = list(raw_dir.glob("LINE_ALBUM*.jpg"))
        assert len(raw_images) == 7
