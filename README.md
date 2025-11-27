# 🔍 Intelligent License Plate Reader (LPR)

An end-to-end system that detects vehicle number plates using **YOLOv8**, extracts text using **Tesseract OCR**, and provides a full **Streamlit Web Dashboard** for real-time monitoring, image uploads, webcam processing, and plate logging.

This project is built to automate the recognition of license plates from images and videos, useful for:
- Parking management
- Toll automation
- Security systems
- Traffic monitoring

---

## 🚀 Features

### 🔹 1. Robust Plate Detection  
- Custom YOLOv8 model trained on Indian license plates  
- Works with images, videos, and live webcam

### 🔹 2. High-accuracy OCR  
- Tesseract OCR for clean plate text extraction  
- Preprocessing steps (thresholding, grayscale, noise removal)

### 🔹 3. Streamlit Web Application  
- Upload image & detect plate  
- Live webcam detection  
- Auto-logging of detected plates  
- Analytics dashboard  
  - Recent plates  
  - Most frequent plates  
  - Daily detections

### 🔹 4. CSV Logging  
- Every detection stored in `plates_log.csv`  
- Timestamp, raw OCR, cleaned text

---

## 🛠 Tech Stack

| Component | Technology |
|----------|------------|
| Model | YOLOv8 (Ultralytics) |
| OCR | Tesseract |
| UI | Streamlit |
| Backend | Python |
| Training | Google Colab / CPU / GPU |
| Storage | CSV / MongoDB (optional) |

---

## 📂 Project Structure

project/
│── data/
│ ├── raw/ # Original images & labels
│ ├── processed/ # Train/val split
│ └── logs/ # CSV logs
│
│── runs/ # YOLO training outputs
│── model/
│ └── best.pt # Final trained model
│
│── streamlit_app/
│ └── LICENSE_APP.py # Main Streamlit application
│
│── notebooks/
│ └── training.ipynb # Full model training notebook
│
│── README.md
│── requirements.txt


## 📦 Installation
### 1️⃣ Clone the repository

### 2️⃣ Install dependencies

### 3️⃣ Install Tesseract OCR


## 📘 Training the YOLO Model
Training was done in Google Colab using this command:

python
Copy code
from ultralytics import YOLO

model = YOLO('yolov8n.pt')

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=16,
)
After training, the model file:

swift
Copy code
runs/detect/train/weights/best.pt
is moved to:

bash
Copy code
model/best.pt

## 🖥 Running the Streamlit Web App
bash
Copy code
streamlit run LICENSE_APP.py
Streamlit Features:
✔ Upload image
✔ Display detection & extracted text
✔ Live webcam detection
✔ Auto-logging to CSV
✔ Analytics dashboard
✔ Most frequent plates visualization

## 📊 Results
Detection accuracy: 95%+ (on validation set)

OCR accuracy: 85–90% after cleaning

Fast inference: < 50ms per image on GPU

Works on real-world Indian plates

## 🔮 Future Improvements
Add tracking for video streams

Support multi-plate detection

Integrate MongoDB / Firebase

Deploy on cloud (Streamlit Cloud / AWS EC2)

Replace Tesseract with EasyOCR or PaddleOCR

## 👨‍💻 Author
MANIMEKALAI R
Data Scientist
