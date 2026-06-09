# Task 2 — Density Analysis
> แยกแยะบริเวณที่ Wolffia หนาแน่นและเบาบาง

## งานที่ต้องทำ

- [ ] สร้าง heatmap ความหนาแน่นจากการกระจายตัวของ Wolffia ในภาพ
- [ ] แบ่งภาพเป็น grid และคำนวณ coverage ต่อ cell
- [ ] จำแนก zone เป็น Dense / Moderate / Sparse ตาม threshold
- [ ] บันทึก spatial distribution เป็น JSON หรือ CSV สำหรับแต่ละภาพ
- [ ] Visualize density map ทับบนภาพต้นฉบับ

## Output ที่คาดหวัง

- Heatmap image (color-coded: แดง = หนาแน่น, น้ำเงิน = เบาบาง)
- CSV/JSON: `{"cell": [row, col], "zone": "Dense", "coverage_pct": 94.1}`

## หมายเหตุ

- ต้องรัน `01_coverage_estimation.md` ก่อนเพื่อได้ mask ของ Wolffia
- ขนาด grid cell ควรทดลองปรับ (เช่น 10×10, 20×20) เพื่อหา resolution ที่เหมาะสม
