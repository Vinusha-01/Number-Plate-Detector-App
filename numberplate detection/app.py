import streamlit as st
import cv2
import numpy as np
import pytesseract

# Tesseract OCR path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Page config
st.set_page_config(page_title="✨ Number Plate Detector 🚘", page_icon="🚘")

# CSS Styling
st.markdown("""
<style>
.main {background-color: #111827; color: white;}
h1, h3 {color: #60A5FA; text-align: center;}
.stButton>button {color: white; background: linear-gradient(45deg, #1E3A8A, #2563EB); border-radius: 8px;}
</style>
""", unsafe_allow_html=True)

# Title
st.markdown("<h1 style='text-align: center; color: #60A5FA;'>🚘 Number Plate Detection 🚘</h1>", unsafe_allow_html=True)
st.markdown("#### <center>Detect and Recognize number plates from images! 💪</center>", unsafe_allow_html=True)

# Load Haar Cascade
plate_cascade = cv2.CascadeClassifier('haarcascade_russian_plate_number.xml')

# Image upload
uploaded_file = st.file_uploader("📤 Upload your Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    st.success("✅ Image uploaded successfully!")
    
    # Read the image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.resize(img, (400, 400))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plates = plate_cascade.detectMultiScale(gray, 1.1, 5)

    detected_texts = []
    for (x, y, w, h) in plates:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)
        
        # ROI preprocessing
        roi = img[y:y+h, x:x+w]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        roi_gray = cv2.bilateralFilter(roi_gray, 11, 17, 17)
        roi_gray = cv2.resize(roi_gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        roi_gray = cv2.adaptiveThreshold(roi_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 115, 1)
        
        # OCR with whitelist
        custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
        text = pytesseract.image_to_string(roi_gray, config=custom_config).strip()
        detected_texts.append(text)

    # Display processed image
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption='🔍 Processed Image', use_column_width=True)

    if len(plates) == 0:
        st.warning("😔 No number plates detected.")
    else:
        st.success(f"✅ Detected {len(plates)} number plate(s) 🔥")
        for i, t in enumerate(detected_texts, 1):
            st.write(f"📌 Plate {i} Text: **{t}**")
