# Coverage Estimation Report
**วันที่วิเคราะห์:** 2026-06-08
**ชุดภาพ:** LINE_ALBUM_4669_260604 (7 ภาพ, ถ่ายเมื่อ 2026-06-04)
**วิธีวิเคราะห์:** Visual inspection (Claude Vision) — รอ Python/OpenCV สำหรับ pixel-level analysis

---

## ผลวิเคราะห์รายภาพ

| ภาพ | Coverage (%) | สภาพผิวน้ำ | หมายเหตุ |
|-----|-------------|------------|---------|
| `_1.jpg` | ~92–95% | สงบ, หนาแน่น | มุมเฉียงจากด้านใน ปั๊มกลาง-ซ้าย |
| `_2.jpg` | ~65–70% | กระแส + โฟม | dark trail ข้ามถัง, โฟมจากปั๊ม |
| `_3.jpg` | ~68–72% | กระแสแรง | dark streak เส้นใหญ่ผ่ากลางถัง |
| `_4.jpg` | ~60–65% | ถูกรบกวนมาก | coverage ต่ำสุด, น้ำเปิดด้านขวา |
| `_5.jpg` | ~68–72% | กระแสปานกลาง | dark streak แนวตั้งชัดเจน |
| `_6.jpg` | ~90–93% | สงบ, สม่ำเสมอ | coverage สูงสุด, surface เรียบ |
| `_7.jpg` | ~62–67% | ถูกรบกวน | โฟมกลางถัง, หลาย streak |

**Coverage เฉลี่ย:** ~72–76%
**Coverage สูงสุด:** ~92–95% (ภาพ 1)
**Coverage ต่ำสุด:** ~60–65% (ภาพ 4)

---

## การวิเคราะห์ Pattern

### ลำดับ Disturbance (ภาพ 2–5 → 7)
ภาพส่วนใหญ่ถ่ายขณะปั๊มทำงาน — กระแสน้ำพัด Wolffia ออกจากศูนย์กลาง ทำให้เกิด:
- **Dark streak/trail** — ร่องน้ำที่ Wolffia ถูกพัดออก (ไม่ใช่ contamination)
- **โฟมขาว** — ฟองอากาศจาก outlet ของปั๊ม ปรากฏเป็น white patch

### ภาพที่ Coverage สูง (ภาพ 1, 6)
- ผิวน้ำสงบ Wolffia กระจายสม่ำเสมอ
- สีเขียวสม่ำเสมอ ไม่มี streak
- ภาพ 6 คือ reference ที่ดีที่สุดสำหรับ "healthy full coverage"

---

## ข้อสังเกตสำคัญสำหรับ Algorithm

| ปัญหา | ลักษณะในภาพ | วิธีจัดการ |
|--------|------------|-----------|
| โฟมปั๊ม | white patch, V สูง, S ต่ำ | กรองด้วย HSV: V>200, S<40 |
| Water trail | dark streak รูปร่างยาว linear | ไม่ใช่ contamination — ดู context |
| PVC pipe | ฟ้าสด บริเวณขอบ | crop margin 8–10% ทุกด้าน |
| มุมเฉียง (ภาพ 1) | perspective distortion | ต้อง homography ก่อนวัด pixel coverage |
| แสงสะท้อน | bright spot กลางถัง | normalize brightness ก่อน threshold |

---

## คำแนะนำสำหรับ Dataset ถัดไป

1. **ถ่ายจาก Top-down เสมอ** — ภาพ 1 มีมุมเฉียงทำให้ประเมิน coverage คลาดเคลื่อน
2. **ถ่ายตอนปั๊มหยุด 2–3 นาที** — Wolffia จะกลับสู่สมดุล ลด false-negative จาก water trail
3. **เพิ่ม reference marker** — ติด marker มุมถัง 4 จุด เพื่อ auto-crop และ perspective correction
4. **เก็บภาพหลายวัน** — ชุดนี้มีแค่วันเดียว ไม่สามารถ track growth rate ได้

---

## Next Step

- [ ] ติดตั้ง Python + OpenCV เพื่อรัน `src/coverage_estimation.py` และได้ค่า pixel-level จริง
- [ ] ทดสอบ HSV threshold range `[30,40,40]–[90,255,255]` กับภาพ 6 (reference)
- [ ] ปรับ margin crop สำหรับภาพ 1 (ต้อง homography เพิ่ม)
- [ ] Label ground-truth mask ด้วยมือ 2–3 ภาพ เพื่อ validate accuracy
