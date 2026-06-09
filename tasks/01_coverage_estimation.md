# Task 1 — Coverage Estimation
> คำนวณเปอร์เซ็นต์พื้นที่ผิวถังที่ถูกปกคลุมด้วย Wolffia

## งานที่ต้องทำ

- [ ] ตัด (crop) บริเวณถังออกจากภาพ ตัดส่วน PVC, ปั๊ม และขอบออก
- [ ] แปลงภาพเป็น HSV/Lab color space เพื่อแยก Wolffia (สีเขียว) จากน้ำ (สีดำ)
- [ ] กำหนด threshold สีเขียวสำหรับ Wolffia
- [ ] คำนวณสัดส่วน pixel สีเขียว / pixel ทั้งหมดในพื้นที่ถัง
- [ ] แสดงผลเป็นเปอร์เซ็นต์ coverage และ overlay บนภาพ

## Output ที่คาดหวัง

- ภาพ overlay แสดง mask สีเขียวทับบนภาพต้นฉบับ
- ค่า coverage (%) ต่อภาพ เช่น `{"image": "..._1.jpg", "coverage_pct": 87.3}`

## หมายเหตุ

- โฟม/แสงสะท้อนจากปั๊มอาจปรากฏเป็นสีขาว — ไม่ใช่ Wolffia ต้องกรองออก
- ขึ้นอยู่กับ task นี้: `02_density_analysis.md`, `03_growth_tracking.md`
