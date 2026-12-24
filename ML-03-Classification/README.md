# ML-03-Classification: การจำแนกระดับความรุนแรงของแผ่นดินไหวด้วย Decision Tree

โปรเจกต์นี้เป็นการสร้างแบบจำลอง **Multi-class Classification** เพื่อจำแนกระดับความรุนแรงของแผ่นดินไหวออกเป็น 3 ระดับ ได้แก่ `Low`, `Medium` และ `High` โดยใช้อัลกอริทึม **Decision Tree** พร้อมปรับแต่ง Hyperparameter ด้วย `GridSearchCV` เพื่อลดปัญหา Overfitting

---

## วัตถุประสงค์
1. เข้าใจหลักการของการจำแนกประเภทข้อมูลแบบหลายกลุ่ม (Multi-class Classification)
2. เตรียมข้อมูล จัดการค่าว่าง และป้องกันปัญหา Data Leakage ก่อนฝึกแบบจำลอง
3. สร้างแบบจำลอง Decision Tree เปรียบเทียบก่อนและหลังการปรับจูน (Baseline vs Tuned) พร้อมประเมินด้วยตัวชี้วัด `Accuracy`, `Precision`, `Recall`, `F1-Score` และ `Confusion Matrix`
4. วิเคราะห์ประสิทธิภาพ ข้อจำกัดของชุดข้อมูล และแนวทางการประยุกต์ใช้งาน

---

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── Data/
│   └── earthquake1826_2026.csv     # ชุดข้อมูลแผ่นดินไหวต้นฉบับ
├── model/
│   ├── dt_baseline.pkl             # โมเดล Decision Tree (ก่อนจูน)
│   └── dt_tuned.pkl                # โมเดล Decision Tree (หลังจูน)
├── result_csv/
│   ├── 01_data_summary.csv         # สรุปข้อมูลเบื้องต้น
│   ├── train_data.csv              # ข้อมูลสำหรับฝึกโมเดล
│   └── test_data.csv               # ข้อมูลสำหรับทดสอบโมเดล
├── result_plot/
│   ├── confusion_matrix.png        # ตาราง Confusion Matrix (Tuned Model)
│   └── feature_importance.png      # กราฟความสำคัญของแต่ละฟีเจอร์
├── load_data.py                    # โหลดและสำรวจข้อมูล
├── preprocess.py                   # ทำความสะอาดข้อมูลและสร้าง Target
├── decision_tree.py                # เทรนโมเดล Baseline
├── fine_tune.py                    # ปรับจูนโมเดลด้วย GridSearchCV
├── plot_result.py                  # สร้างกราฟผลลัพธ์
├── run_project.py                  # สคริปต์สำหรับรันโปรเจกต์
└── README.md
```

---

## ชุดข้อมูลและการเตรียมข้อมูล (`preprocess.py`)
* **ชุดข้อมูล:** `Data/earthquake1826_2026.csv`
* **การกรองและจัดการค่าว่าง:** เลือกเฉพาะเหตุการณ์ประเภท `type == "earthquake"` และเติมค่าว่างด้วยค่ามัธยฐาน (`median`)
* **การสร้างตัวแปรเป้าหมาย (`mag_class`):** ใช้ `pd.qcut` แบ่งค่า `mag` ออกเป็น 3 กลุ่มที่มีจำนวนข้อมูลใกล้เคียงกัน (กลุ่มละ ~33.3%) ได้แก่ `Low`, `Medium` และ `High`
  * *หมายเหตุ: ตัดคอลัมน์ `mag` ออกจาก `X` หลังสร้าง `mag_class` เพื่อป้องกันปัญหา Data Leakage*
* **คุณลักษณะ (Features) ที่ใช้ฝึกโมเดล:** `Year`, `Month`, `latitude`, `longitude`, `depth`, `depthError`, `rms`
* **การปรับมาตราส่วนข้อมูล (Feature Scaling):** ไม่จำเป็นต้องทำ Scaling เนื่องจาก Decision Tree แบ่งข้อมูลด้วยเกณฑ์ค่าตัวเลข (Threshold) ของแต่ละฟีเจอร์แยกจากกันโดยตรง

---

## วิธีการใช้งาน

### 1. ติดตั้งไลบรารีที่จำเป็น
```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

### 2. รันสคริปต์ตามลำดับ
```bash
python preprocess.py
python decision_tree.py
python fine_tune.py
python plot_result.py
```

---

## ผลการทดลอง

### ตารางเปรียบเทียบ Baseline vs Tuned Model (Test Set: 20,995 แถว)

| ตัวชี้วัด | Baseline (ก่อนจูน) | Tuned (หลังจูน) | เปลี่ยนแปลง |
| :--- | :---: | :---: | :---: |
| **Tree Depth** | 49 | 10 | -39 |
| **Num Leaves** | 27,556 | 470 | -27,086 |
| **Train Accuracy** | 0.9999 | 0.5564 | -0.4435 |
| **Test Accuracy** | 0.4872 | **0.5407** | **+0.0535** |
| **Precision (macro)** | 0.4897 | **0.5853** | **+0.0956** |
| **Recall (macro)** | 0.4900 | **0.5406** | **+0.0506** |
| **F1-Score (macro)** | 0.4898 | **0.5511** | **+0.0613** |

*ค่า Best CV F1-Macro จาก `GridSearchCV` (5-fold): `0.5475`*

### ผลประเมินรายคลาสของ Tuned Model (Test Set)

| คลาส | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **High** | 0.8054 | 0.5276 | 0.6376 | 6,673 |
| **Low** | 0.5179 | 0.5542 | 0.5354 | 7,007 |
| **Medium** | 0.4328 | 0.5398 | 0.4804 | 7,315 |
| **Macro Avg** | 0.5853 | 0.5406 | 0.5511 | 20,995 |

---

## แผนภาพผลลัพธ์

### 1. Confusion Matrix (Tuned Decision Tree)
![Confusion Matrix](result_plot/confusion_matrix.png)

### 2. Feature Importance (Tuned Decision Tree)
![Feature Importance](result_plot/feature_importance.png)

---

## วิเคราะห์และอภิปรายผลการทดลอง

1. **การแก้ไขปัญหา Overfitting**
   * โมเดล **Baseline** มีปัญหา Overfitting ชัดเจน (`Tree Depth = 49`, `Num Leaves = 27,556`) ทำให้ `Train Accuracy` สูงถึง `0.9999` แต่ `Test Accuracy` ลดลงเหลือ `0.4872` (ห่างกันกว่า 51%)
   * หลังปรับจูนด้วย **`GridSearchCV`** ความลึกของต้นไม้ลดลงเหลือ `10` ชั้น และ `Num Leaves` เหลือ `470` ทำให้ช่องว่างระหว่าง Train (`0.5564`) และ Test (`0.5407`) แคบลงเหลือเพียง `1.57%` พร้อมทั้งเพิ่ม `Test Accuracy` และ `F1-Score (macro)` ได้อย่างชัดเจน

2. **รูปแบบความผิดพลาดจาก Confusion Matrix**
   * โมเดลทายผิดข้ามขั้นน้อยมาก (เช่น ของจริง `Low` แต่ทายว่า `High` มีเพียง `182` ครั้ง) โดยความสับสนส่วนใหญ่เกิดขึ้นระหว่างกลุ่มที่อยู่ติดกัน (`Low` ↔ `Medium` และ `Medium` ↔ `High`)
   * คลาส `High` มีค่า **Precision สูงถึง `0.8054`** (ทายถูก `3,521` จากทั้งหมดที่ทายว่า High `4,372` ครั้ง) ส่วนคลาส `Medium` จำแนกยากที่สุดเนื่องจากมีข้อมูลคาบเกี่ยวกับอีกสองกลุ่ม

3. **ข้อจำกัดของแบบจำลองและชุดข้อมูล**
   * จากกราฟ `Feature Importance` พบว่า **`Year`** มีความสำคัญสูงที่สุด (เกือบ `0.6`) รองลงมาคือ `depthError` และ `depth` ซึ่งสะท้อนถึง **อคติการบันทึกข้อมูลตามยุคสมัย (Sampling Bias)** ในอดีตเครื่องมือวัดมีความละเอียดต่ำกว่าจึงบันทึกได้เฉพาะแผ่นดินไหวขนาดใหญ่เป็นหลัก ขณะที่ยุคปัจจุบันสามารถบันทึกแผ่นดินไหวขนาดเล็กได้จำนวนมาก
   * การใช้เพียงพิกัด ความลึก และเวลา โดยไม่มีข้อมูลทางกายภาพของคลื่นแผ่นดินไหวโดยตรง ทำให้มีความซ้อนทับของข้อมูลตามธรรมชาติ

4. **แนวทางการพัฒนาและประยุกต์ใช้งาน**
   * ทดลองใช้โมเดลแบบ Ensemble เช่น **Random Forest** หรือ **Gradient Boosting** เพื่อเพิ่มความแม่นยำในการจำแนก
   * พิจารณาตัด `Year` ออก หรือแยกข้อมูลตามช่วงปีที่เทคโนโลยีการตรวจวัดคงที่ เพื่อให้โมเดลเรียนรู้จากลักษณะทางภูมิศาสตร์และธรณีวิทยาอย่างแท้จริง
   * สามารถนำไปต่อยอดเป็นระบบประเมินระดับความเสี่ยงเบื้องต้นจากพื้นที่และลักษณะความลึกของแผ่นดินไหวได้