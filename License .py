# NEW_LICENSE.py — Streamlit app with Upload + Live Webcam detection
import streamlit as st
from ultralytics import YOLO
import pytesseract
import cv2
import numpy as np
import pandas as pd
import datetime
import os
import time

st.set_page_config(page_title="LPR Dashboard (Webcam)", layout="wide")

# ---------------- CONFIG ----------------
MODEL_PATH = "C:\\Users\\manim\\OneDrive\\Documents\\Desktop\\Final\\License_best.pt"   # change if needed
LOG_FILE = "C:\\Users\\manim\\OneDrive\\Documents\\Desktop\\Final\\plates_log.csv"
TESSERACT_CMD = r"C:\\Users\\manim\\AppData\\Local\\Programs\\Tesseract-OCR\\tesseract.exe"  # change if needed

# ---------------- UTILITIES ----------------
pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

def ensure_log_file():
    if not os.path.exists(LOG_FILE):
        df0 = pd.DataFrame(columns=["timestamp", "plate_raw", "plate_clean"])
        df0.to_csv(LOG_FILE, index=False)

def safe_log(plate_raw, plate_clean):
    """Append a single detection to CSV safely."""
    ensure_log_file()
    ts = datetime.datetime.now().isoformat()
    row = pd.DataFrame([{"timestamp": ts, "plate_raw": plate_raw, "plate_clean": plate_clean}])
    # append
    df = pd.read_csv(LOG_FILE)
    df = pd.concat([df, row], ignore_index=True)
    df.to_csv(LOG_FILE, index=False)

def clean_text(raw):
    if raw is None:
        return ""
    s = str(raw).upper()
    s = "".join(ch for ch in s if ch.isalnum())
    s = s.replace("O", "0")  # heuristic
    return s

def ocr_plate_image(crop):
    """Preprocess + OCR (pytesseract). Returns cleaned, raw."""
    try:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        raw = pytesseract.image_to_string(th, config="--oem 1 --psm 7")
    except Exception:
        raw = pytesseract.image_to_string(crop, config="--oem 1 --psm 7")
    cleaned = clean_text(raw)
    return cleaned, raw.strip()

# ---------------- MODEL (cached) ----------------
@st.cache_resource
def load_model(path=MODEL_PATH):
    return YOLO(path)

model = load_model()

# auto-detect plate class index (best-effort)
def detect_plate_class_idx(model_obj):
    try:
        names = None
        if hasattr(model_obj, "model") and hasattr(model_obj.model, "names"):
            names = model_obj.model.names
        elif hasattr(model_obj, "names"):
            names = model_obj.names
        if names:
            for k, v in (names.items() if isinstance(names, dict) else enumerate(names)):
                nm = str(v).lower()
                if any(x in nm for x in ("plate","plate_no","license","licence","number","reg")):
                    return int(k)
    except Exception:
        pass
    return None

PLATE_CLASS_IDX = detect_plate_class_idx(model)

# ---------------- DETECTION ----------------
def run_detection_frame(img_bgr, prefer_class_idx=PLATE_CLASS_IDX, resize_w=640):
    """Run YOLO on an ndarray BGR image. Returns det_img, crop, cleaned_text, raw_text."""
    h0, w0 = img_bgr.shape[:2]
    if w0 > resize_w:
        scale = resize_w / w0
        img_small = cv2.resize(img_bgr, (resize_w, int(h0*scale)))
    else:
        img_small = img_bgr.copy()

    results = model(img_small)  # Ultralytics accepts ndarray
    res = results[0]
    if not hasattr(res, "boxes") or len(res.boxes) == 0:
        return None, None, None, None

    # prefer boxes matching plate class if known
    boxes = []
    if prefer_class_idx is not None:
        for box in res.boxes:
            if int(box.cls[0]) == prefer_class_idx:
                boxes.append(box)
    if not boxes:
        boxes = list(res.boxes)

    # choose highest confidence box
    best = max(boxes, key=lambda b: float(b.conf[0].cpu().numpy()))
    # coordinates in small image
    x1, y1, x2, y2 = map(int, best.xyxy[0].cpu().numpy())
    # scale back to original
    scale_x = img_bgr.shape[1] / img_small.shape[1]
    scale_y = img_bgr.shape[0] / img_small.shape[0]
    X1 = max(0, int(x1 * scale_x)); Y1 = max(0, int(y1 * scale_y))
    X2 = min(img_bgr.shape[1]-1, int(x2 * scale_x)); Y2 = min(img_bgr.shape[0]-1, int(y2 * scale_y))
    crop = img_bgr[Y1:Y2, X1:X2].copy() if (Y2>Y1 and X2>X1) else None
    # draw box
    det_img = img_bgr.copy()
    cv2.rectangle(det_img, (X1,Y1), (X2,Y2), (0,255,0), 2)
    # OCR
    if crop is not None and crop.size>0:
        cleaned, raw = ocr_plate_image(crop)
    else:
        cleaned, raw = "", ""
    return det_img, crop, cleaned, raw

# ---------------- UI ----------------
st.title("LPR — Upload or Live Webcam Detection")
st.write("Use Upload to test single images, or Start Webcam for live detection and logging.")

col1, col2 = st.columns(2)

with col1:
    st.header("Upload Image")
    uploaded = st.file_uploader("Upload vehicle image (jpg/png)", type=["jpg","jpeg","png"])
    if uploaded is not None:
        data = uploaded.read()
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), use_column_width=True, caption="Uploaded (BGR->RGB)")
        if st.button("Detect from Uploaded"):
            with st.spinner("Running detection..."):
                det_img, crop, cleaned, raw = run_detection_frame(img)
            if det_img is None:
                st.error("No plate detected.")
            else:
                st.success(f"Detected: {cleaned or 'UNKNOWN'}")
                st.image(cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB), caption="Detected (bbox)")
                if crop is not None:
                    st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption="Cropped plate")
                # log
                safe_log(raw, cleaned)

with col2:
    st.header("Live Webcam")
    st.write("Click Start Webcam to begin streaming. Click Stop Webcam to stop.")
    start = st.button("Start Webcam")
    stop = st.button("Stop Webcam")
    # session state to persist across reruns
    if "webcam_running" not in st.session_state:
        st.session_state.webcam_running = False
        st.session_state.last_logged = set()  # to avoid duplicates in same session

    if start:
        st.session_state.webcam_running = True
    if stop:
        st.session_state.webcam_running = False

    placeholder = st.empty()
    info_placeholder = st.empty()

    if st.session_state.webcam_running:
        # open camera 0
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # use CAP_DSHOW on Windows
        if not cap.isOpened():
            info_placeholder.error("Unable to open webcam (camera 0). Check permissions.")
            st.session_state.webcam_running = False
        else:
            info_placeholder.info("Webcam is running. Press Stop Webcam to finish.")
            last_log_time = time.time() - 5
            try:
                while st.session_state.webcam_running:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    # run detection every N frames or seconds for performance
                    det_img, crop, cleaned, raw = run_detection_frame(frame)
                    if det_img is None:
                        placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", caption="Live feed")
                    else:
                        placeholder.image(cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB), channels="RGB", caption=f"Detected: {cleaned}")
                        if cleaned and (time.time() - last_log_time) > 2:  # throttle logs
                            # avoid logging same plate repeatedly in immediate succession
                            unique_key = f"{cleaned}"
                            if unique_key not in st.session_state.last_logged:
                                safe_log(raw, cleaned)
                                st.session_state.last_logged.add(unique_key)
                            last_log_time = time.time()
                    # allow UI events
                    if stop:
                        st.session_state.webcam_running = False
                        break
                    time.sleep(0.05)  # small sleep to reduce CPU usage
            finally:
                cap.release()
                info_placeholder.info("Webcam stopped.")
                st.session_state.webcam_running = False

# ---------------- Analytics ----------------
st.markdown("---")
st.header("Analytics")
ensure_log_file()
df = pd.read_csv(LOG_FILE)

# normalize timestamp and drop bad rows (corrupted rows removed)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = df.dropna(subset=["timestamp"]).reset_index(drop=True)

if not df.empty:
    st.subheader("Recent detections (last 10)")
    st.dataframe(df.sort_values("timestamp", ascending=False).head(10))

    st.subheader("Most frequent plates")
    if "plate_clean" in df.columns:
        st.bar_chart(df["plate_clean"].value_counts().head(10))
    else:
        st.info("No plate_clean column available.")

    st.subheader("Daily counts")
    df["date_only"] = df["timestamp"].dt.date
    daily = df.groupby("date_only")["plate_clean"].count()
    st.line_chart(daily)
else:
    st.info("No detections logged yet. Use Upload or Webcam to detect plates.")