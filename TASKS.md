# TASKS.md — Wolffia Computer Vision Project

## 1. Coverage Estimation
> คำนวณเปอร์เซ็นต์พื้นที่ผิวถังที่ถูกปกคลุมด้วย Wolffia

- [ ] ตัด (crop) บริเวณถังออกจากภาพ ตัดส่วน PVC, ปั๊ม และขอบออก
- [ ] แปลงภาพเป็น HSV/Lab color space เพื่อแยก Wolffia (สีเขียว) จากน้ำ (สีดำ)
- [ ] กำหนด threshold สีเขียวสำหรับ Wolffia
- [ ] คำนวณสัดส่วน pixel สีเขียว / pixel ทั้งหมดในพื้นที่ถัง
- [ ] แสดงผลเป็นเปอร์เซ็นต์ coverage และ overlay บนภาพ

---

## 2. Density Analysis
> แยกแยะบริเวณที่ Wolffia หนาแน่นและเบาบาง

- [ ] สร้าง heatmap ความหนาแน่นจากการกระจายตัวของ Wolffia ในภาพ
- [ ] แบ่งภาพเป็น grid และคำนวณ coverage ต่อ cell
- [ ] จำแนก zone เป็น Dense / Moderate / Sparse ตาม threshold
- [ ] บันทึก spatial distribution เป็น JSON หรือ CSV สำหรับแต่ละภาพ
- [ ] Visualize density map ทับบนภาพต้นฉบับ

---

## 3. Growth Tracking
> เปรียบเทียบภาพตามเวลาเพื่อวัดการเพิ่มขึ้นของ biomass

- [ ] จัดระเบียบชุดภาพตาม timestamp (ตั้งชื่อไฟล์ให้มีวันที่)
- [ ] กำหนด reference frame (มุมกล้อง/ตำแหน่งถัง) ให้คงที่
- [ ] คำนวณ coverage change ระหว่างภาพคู่ (t → t+1)
- [ ] Plot กราฟ coverage (%) เทียบกับเวลา
- [ ] Export รายงาน growth rate (% ต่อวัน)

---

## 4. Contamination Detection
> ตรวจหา dark patches (วัสดุที่ไม่ใช่ Wolffia) ภายใน biomass สีเขียว

- [ ] กำหนดเกณฑ์แยก contamination (dark irregular patches) ออกจาก water gap ปกติ
- [ ] ใช้ morphological operations เพื่อกรอง noise และตรวจหา blob ที่ผิดปกติ
- [ ] วาด bounding box หรือ highlight บริเวณที่ detect ได้
- [ ] คำนวณ area และ location ของ contamination แต่ละจุด
- [ ] สร้าง alert เมื่อ contamination เกินเปอร์เซ็นต์ที่กำหนด

---

## 5. Pipeline & Infrastructure
> งานสนับสนุนสำหรับทุก task ข้างต้น

- [ ] เลือก stack: Python + OpenCV / scikit-image (หรือ deep learning: YOLO / SAM)
- [ ] สร้าง script `preprocess.py` สำหรับ crop ถังและ normalize สีทุกภาพ
- [ ] สร้าง script `annotate.py` สำหรับ label mask (ใช้ LabelMe หรือ CVAT)
- [ ] สร้าง `requirements.txt` / `pyproject.toml`
- [ ] เพิ่มชุดทดสอบด้วยภาพตัวอย่างที่รู้ค่า coverage อยู่แล้ว
