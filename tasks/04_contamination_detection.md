# Task 4 — Contamination Detection
> ตรวจหา dark patches (วัสดุที่ไม่ใช่ Wolffia) ภายใน biomass สีเขียว

## งานที่ต้องทำ

- [ ] กำหนดเกณฑ์แยก contamination (dark irregular patches) ออกจาก water gap ปกติ
- [ ] ใช้ morphological operations เพื่อกรอง noise และตรวจหา blob ที่ผิดปกติ
- [ ] วาด bounding box หรือ highlight บริเวณที่ detect ได้
- [ ] คำนวณ area และ location ของ contamination แต่ละจุด
- [ ] สร้าง alert เมื่อ contamination เกินเปอร์เซ็นต์ที่กำหนด

## Output ที่คาดหวัง

- ภาพที่มี bounding box ทับบน contamination zone
- JSON: `{"blob_id": 1, "area_px": 342, "center": [x, y], "pct_of_tank": 0.4}`
- Alert log เมื่อ contamination รวม > threshold (เช่น 5% ของพื้นที่ถัง)

## หมายเหตุ

- Dark patch ที่เกิดจากร่องรอยน้ำ (water trail) ต่างจาก contamination — ดูรูปร่างและ context
- ต้องรัน `01_coverage_estimation.md` ก่อนเพื่อแยกพื้นที่ถังก่อน detect
- ควรทดสอบกับภาพที่มี streak pattern (ภาพ 2, 3, 5) ซึ่งมี dark trail ชัดเจน
