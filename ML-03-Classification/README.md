# ML-03-Classification: การจำแนกระดับความรุนแรงของแผ่นดินไหวด้วย Decision Tree

โปรเจกต์นี้เป็นการสร้างแบบจำลอง **Multi-class Classification** เพื่อจำแนกระดับความรุนแรงของแผ่นดินไหวออกเป็น 3 ระดับ ได้แก่ `Low`, `Medium` และ `High` โดยใช้อัลกอริทึม **Decision Tree** ครอบคลุมตั้งแต่การโหลดข้อมูล การเตรียมข้อมูล การฝึกแบบจำลอง การปรับแต่ง Hyperparameter ด้วย `GridSearchCV` ไปจนถึงการประเมินผล โดยบันทึกผลลัพธ์เป็นไฟล์ `.csv`, โมเดล (`.pkl`) และแผนภาพประกอบ

---

## วัตถุประสงค์
1. เข้าใจหลักการของการจำแนกประเภทข้อมูลแบบหลายกลุ่ม (Multi-class Classification)
2. เตรียมข้อมูล จัดการค่าว่าง และป้องกันปัญหา Data Leakage ก่อนฝึกแบบจำลอง
3. สร้างแบบจำลอง Decision Tree เปรียบเทียบก่อนและหลังการปรับจูน (Baseline vs Tuned) พร้อมประเมินด้วยตัวชี้วัด `Accuracy`, `Precision`, `Recall`, `F1-Score` และ `Confusion Matrix`
4. วิเคราะห์ประสิทธิภาพ ข้อจำกัดของชุดข้อมูล และแนวทางการประยุกต์ใช้งาน

---

## ชุดข้อมูลและการตั้งค่าการทดลอง

| การตั้งค่า | รายละเอียด |
| :--- | :--- |
| ชุดข้อมูล | [200 Years of Global Major Earthquakes (1826-2026)](https://www.kaggle.com/datasets/dhrubangtalukdar/200-years-of-global-major-earthquakes-18262026) |
| ข้อมูลดิบ | `Data/earthquake1826_2026.csv` (`<total_rows>` แถว, ปี 1826–2026) |
| ค่าว่าง (Missing Values) | เติมค่าว่างด้วยค่ามัธยฐาน (`median`) ของแต่ละคอลัมน์ |
| การเตรียมข้อมูล | กรองเฉพาะเหตุการณ์ `type == "earthquake"` → เติมค่าว่าง → แบ่งตัวแปรเป้าหมายเป็น 3 กลุ่มเท่าๆ กัน |
| คุณลักษณะ (Features) | 7 คอลัมน์: `Year`, `Month`, `latitude`, `longitude`, `depth`, `depthError`, `rms` |
| คอลัมน์ที่ตัดออก | `mag` (ใช้สำหรับสร้าง `mag_class` เท่านั้น และตัดออกก่อนฝึกโมเดลเพื่อป้องกัน Data Leakage) |
| ป้ายกำกับคลาส (Class Label) | แบ่งค่า `mag` ด้วย `pd.qcut` เป็น 3 กลุ่มใกล้เคียงกัน (กลุ่มละ ~33.3%): `Low` `<min–max>` · `Medium` `<min–max>` · `High` `5.51–9.50` (33,367 แถว) |
| การแบ่งข้อมูล (Train / Test) | 80 / 20 (`<train_rows>` แถวสำหรับ Train / `20,995` แถวสำหรับ Test) |
| สภาพแวดล้อม (Environment) | **Python 3.11** (แนะนำ) |
| อัลกอริทึม | `DecisionTreeClassifier`, `random_state=42` |
| แบบจำลองที่ทดลอง | Baseline (ค่าเริ่มต้น) และ Tuned (`GridSearchCV`) |
| การปรับจูน (Tuning) | `GridSearchCV`, 5-fold CV, 90 ชุดพารามิเตอร์ (`criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`), `scoring="f1_macro"` |
| ตัวชี้วัด (Metrics) | Accuracy, Precision, Recall, F1-Score (macro), Confusion Matrix |

*หมายเหตุ: ไม่จำเป็นต้องทำ Feature Scaling เนื่องจากอัลกอริทึม Decision Tree แบ่งข้อมูลด้วยเกณฑ์ค่าตัวเลข (Threshold) ของแต่ละฟีเจอร์แยกจากกันโดยตรง*

---

## โครงสร้างโปรเจกต์

```text
ML-03-Classification/
├── run_project.py                  # รันทุกขั้นตอนของโปรเจกต์ในคำสั่งเดียว
├── load_data.py                    # ขั้นที่ 1: โหลดข้อมูล csv -> result_csv/01_data_summary.csv
├── preprocess.py                   # ขั้นที่ 2: ทำความสะอาดข้อมูลและสร้าง Target -> result_csv/train_data.csv, test_data.csv
├── decision_tree.py                # ขั้นที่ 3: ฝึกโมเดล Baseline -> model/dt_baseline.pkl
├── fine_tune.py                    # ขั้นที่ 4: ปรับจูนด้วย GridSearchCV -> model/dt_tuned.pkl
├── plot_result.py                  # ขั้นที่ 5: สร้างกราฟผลลัพธ์ -> result_plot/*.png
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
└── README.md
```

---

## วิธีการใช้งาน

### 1. ติดตั้ง Python 3.11 (แนะนำ)

โปรเจกต์นี้พัฒนาและทดสอบบน **Python 3.11**

* **เว็บไซต์ทางการ (Windows / macOS / Linux):**
  1. เข้าไปที่ [python.org/downloads](https://www.python.org/downloads/) แล้วเลือกดาวน์โหลดรุ่น **Python 3.11**
  2. เปิดไฟล์ตัวติดตั้งตามระบบปฏิบัติการที่ใช้งาน
  3. **สำคัญ (Windows):** ติ๊กเลือก **"Add python.exe to PATH"** ด้านล่างหน้าต่างตัวติดตั้งก่อนกด **Install Now**
* **ทางเลือกสำหรับ Windows (Microsoft Store):**
  1. เปิดแอป **Microsoft Store**
  2. ค้นหา **Python 3.11** แล้วกด **Install**
* **ทางเลือกสำหรับ macOS / Linux:** ติดตั้งผ่านตัวจัดการแพ็กเกจของระบบ เช่น Homebrew หรือ `apt`

ตรวจสอบเวอร์ชันหลังติดตั้งผ่าน Terminal:

```bash
python --version
```

*(หากในเครื่องมี Python หลายเวอร์ชัน สามารถตรวจสอบด้วยคำสั่ง `python3.11 --version` หรือ `py -3.11 --version`)*

### 2. ติดตั้งไลบรารีที่จำเป็น

```bash
pip install pandas numpy scikit-learn matplotlib joblib
```

*(หากเรียกใช้ Python 3.11 แบบระบุเวอร์ชัน ให้ใช้ `python3.11 -m pip install pandas numpy scikit-learn matplotlib joblib`)*

### 3. รันโปรเจกต์

**รันทุกขั้นตอนในคำสั่งเดียว:**

```bash
python run_project.py
```

**หรือรันแยกทีละไฟล์ตามลำดับ:**

```bash
python load_data.py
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

| คลาส | Precision | Recall | F1-Score | จำนวนข้อมูล (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **High** | 0.8054 | 0.5276 | 0.6376 | 6,673 |
| **Low** | 0.5179 | 0.5542 | 0.5354 | 7,007 |
| **Medium** | 0.4328 | 0.5398 | 0.4804 | 7,315 |
| **ค่าเฉลี่ยแบบ Macro** | **0.5853** | **0.5406** | **0.5511** | **20,995** |
| **ค่าเฉลี่ยแบบ Weighted** | **0.5796** | **0.5407** | **0.5487** | **20,995** |

---

## แผนภาพผลลัพธ์

### 1. Confusion Matrix (Tuned Decision Tree)
![Confusion Matrix](result_plot/confusion_matrix.png)

### 2. Feature Importance (Tuned Decision Tree)
![Feature Importance](result_plot/feature_importance.png)

---

## วิเคราะห์และอภิปรายผลการทดลอง

1. **การแก้ไขปัญหา Overfitting**
   * โมเดล **Baseline** มีปัญหา Overfitting ชัดเจน (`Tree Depth = 49`, `Num Leaves = 27,556`) ทำให้ `Train Accuracy` สูงถึง `0.9999` แต่ `Test Accuracy` ลดลงเหลือ `0.4872` (ห่างกัน `51.27%`)
   * หลังปรับจูนด้วย **`GridSearchCV`** ความลึกของต้นไม้ลดลงเหลือ `10` ชั้น และ `Num Leaves` เหลือ `470` ทำให้ช่องว่างระหว่าง Train (`0.5564`) และ Test (`0.5407`) แคบลงเหลือเพียง `1.57%` พร้อมทั้งเพิ่ม `Test Accuracy` และ `F1-Score (macro)` ได้อย่างชัดเจน

2. **รูปแบบความผิดพลาดจาก Confusion Matrix**
   * โมเดลทายผิดข้ามขั้นน้อยมาก (เช่น ของจริง `Low` แต่ทายว่า `High` มีเพียง `182` ครั้ง) โดยความสับสนส่วนใหญ่เกิดขึ้นระหว่างกลุ่มที่อยู่ติดกัน (`Low` ↔ `Medium` และ `Medium` ↔ `High`)
   * คลาส `High` มีค่า **Precision สูงถึง `0.8054`** (ทายถูก `3,521` จากทั้งหมดที่ทายว่า `High` `4,372` ครั้ง) ส่วนคลาส `Medium` จำแนกยากที่สุดเนื่องจากมีข้อมูลคาบเกี่ยวกับอีกสองกลุ่ม

3. **ข้อจำกัดของแบบจำลองและชุดข้อมูล**
   * จากกราฟ `Feature Importance` พบว่า **`Year`** มีความสำคัญสูงที่สุด (เกือบ `0.6`) รองลงมาคือ `depthError` และ `depth` ซึ่งสะท้อนถึง **อคติการบันทึกข้อมูลตามยุคสมัย (Sampling Bias)** ในอดีตเครื่องมือวัดมีความละเอียดต่ำกว่าจึงบันทึกได้เฉพาะแผ่นดินไหวขนาดใหญ่เป็นหลัก ขณะที่ยุคปัจจุบันสามารถบันทึกแผ่นดินไหวขนาดเล็กได้จำนวนมาก
   * การใช้เพียงพิกัด ความลึก และเวลา โดยไม่มีข้อมูลทางกายภาพของคลื่นแผ่นดินไหวโดยตรง ทำให้มีความซ้อนทับของข้อมูลตามธรรมชาติ

4. **แนวทางการพัฒนาและประยุกต์ใช้งาน**
   * ทดลองใช้โมเดลแบบ Ensemble เช่น **Random Forest** หรือ **Gradient Boosting** เพื่อเพิ่มความแม่นยำในการจำแนก
   * พิจารณาตัด `Year` ออก หรือแยกข้อมูลตามช่วงปีที่เทคโนโลยีการตรวจวัดคงที่ เพื่อให้โมเดลเรียนรู้จากลักษณะทางภูมิศาสตร์และธรณีวิทยาอย่างแท้จริง
   * สามารถนำไปต่อยอดเป็นระบบประเมินระดับความเสี่ยงเบื้องต้นจากพื้นที่และลักษณะความลึกของแผ่นดินไหวได้
