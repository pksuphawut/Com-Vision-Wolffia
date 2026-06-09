# Task 5 — Pipeline & Infrastructure
> งานสนับสนุนสำหรับทุก task ใน project

## งานที่ต้องทำ

- [x] เลือก stack: **Python + OpenCV** (HSV threshold + Shared ROI, ไม่ต้อง GPU)
- [x] สร้าง script `preprocess.py` สำหรับ crop ถังและ normalize สีทุกภาพ
      → CLAHE brightness normalization + Gray World white balance
      → output: `data/processed/*_processed.jpg` (cropped 1266×857)
- [ ] สร้าง script `annotate.py` สำหรับ label mask (ใช้ LabelMe หรือ CVAT)
      → ยังไม่ได้ implement (ต้องการ UI library — ใช้ LabelMe CLI แยกต่างหากได้)
- [x] สร้าง `requirements.txt` พร้อม version pin (รวม pytest)
- [x] เพิ่มชุดทดสอบด้วยภาพตัวอย่างที่รู้ค่า coverage อยู่แล้ว
      → `tests/test_pipeline.py` — 30 tests ผ่านทั้งหมด

## Output ที่คาดหวัง / สิ่งที่สร้างแล้ว

- [x] `src/preprocess.py` — crop ROI + CLAHE + Gray World WB → `data/processed/`
- [x] `src/contamination.py` — ตรวจ dark patches ใน Wolffia zone → `outputs/contamination/`
- [x] `requirements.txt` — dependencies พร้อม version pin (รวม pytest)
- [x] `tests/test_pipeline.py` — 30 tests ครอบคลุม coverage / preprocess / contamination / density
- [x] โครงสร้างโฟลเดอร์มาตรฐาน:

```
Com-Vision-Wolffia/
├── data/
│   ├── raw/          ✓ 7 ภาพต้นฉบับ (copy)
│   ├── processed/    ✓ 7 ภาพ cropped+normalized (1266×857)
│   └── annotations/  (ยังว่าง — รอ LabelMe annotation)
├── src/
│   ├── preprocess.py       ✓
│   ├── coverage_estimation.py ✓
│   ├── density_analysis.py    ✓
│   ├── growth_tracking.py     ✓
│   └── contamination.py       ✓
├── outputs/
│   ├── coverage/      ✓ 7 overlay images + JSON
│   ├── density/       ✓ 7 heatmap + overlay + CSV + JSON
│   ├── contamination/ ✓ 7 overlay images + JSON
│   └── growth/        ✓ 3 PNG charts + HTML report + JSON
├── tests/
│   └── test_pipeline.py ✓ 30 tests passed
└── app.py             ✓ Streamlit dashboard (3 tabs)
```

## ผลการวิเคราะห์ภาพทั้ง 7 ภาพ (2026-06-04)

| ภาพ | Coverage | Dense Zone | Moderate | Sparse | Contamination |
|-----|----------|-----------|----------|--------|---------------|
| 1   | 67.08%   | 65.0%     | 3.0%     | 32.0%  | 4.75% (5 blobs) |
| 2   | 71.60%   | 72.0%     | 1.75%    | 26.25% | 8.09% (12 blobs) |
| 3   | 80.50%   | 78.0%     | 5.5%     | 16.5%  | 0.43% (5 blobs) |
| 4   | 88.09%   | 86.25%    | 4.25%    | 9.5%   | 7.19% (13 blobs) |
| 5   | 86.20%   | 85.25%    | 5.25%    | 9.5%   | 7.79% (33 blobs) |
| 6   | 76.70%   | 74.0%     | 5.75%    | 20.25% | 10.24% (11 blobs) |
| 7   | 71.57%   | 69.0%     | 6.75%    | 24.25% | 10.84% (14 blobs) |

**Coverage เฉลี่ย: 77.39%** | **Peak: ภาพ 4 (88.09%)** | **Trend: overall +4.49%**

## หมายเหตุ

- ควรทำ task นี้ **ก่อน** task 1–4 เพราะทุก task ใช้ preprocess ร่วมกัน
- ถ้าเลือก deep learning (SAM) ต้องการ GPU — ตรวจสอบ environment ก่อน
