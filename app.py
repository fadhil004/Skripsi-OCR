import asyncio
asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import time
import cv2
import numpy as np
import streamlit as st
import easyocr
import re
import unicodedata
from PIL import Image

st.set_page_config(page_title="OCR Dokumen Kependudukan", layout="centered")
st.title("🪪 OCR Dokumen Kependudukan (KTP & SIM)")
st.write("Upload gambar KTP atau SIM untuk membaca teks menggunakan EasyOCR dengan parameter teroptimasi.")

def normalize_text(text):
    """Normalisasi teks hasil OCR untuk merapikan penulisan"""
    if not isinstance(text, str):
        return ""

    text = text.upper()
    replacements = {
        "LAKI LAKI": "LAKI-LAKI",
        "LAKILAKI": "LAKI-LAKI",
        "JENISKELAMIN": "JENIS KELAMIN",
        "TEMPATTGL": "TEMPAT/TGL",
        "TEMPAT TGL": "TEMPAT/TGL",
        "TEMPAVTGL": "TEMPAT/TGL",
        "SEUMUR HIDUP.": "SEUMUR HIDUP",
        "RTRW" : "RT/RW",
        "RT RW": "RT/RW",
        "KEVDESA": "KEL/DESA",
        "KELDESA": "KEL/DESA",
        "KEL DESA": "KEL/DESA",
        "?": "7",
        "]": "1",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[^\w\s/.-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def ocr_easyocr(img_input):
    reader = easyocr.Reader(['id', 'en'], gpu=True)

    if isinstance(img_input, str):  
        image = img_input
    else:  # UploadedFile -> ubah ke numpy
        img_input.seek(0)
        file_bytes = np.asarray(bytearray(img_input.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    result = reader.readtext(
        image,
        detail=0,
        paragraph=True,
        contrast_ths=0.05,
        adjust_contrast=0.5,
        text_threshold=0.7,
        low_text=0.3,
        link_threshold=0.3,
        decoder='greedy'
    )
    return " ".join(result).strip()

uploaded_file = st.file_uploader("Upload Gambar KTP atau SIM", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Dokumen", use_column_width=True)

    # OCR
    with st.spinner("Sedang memproses teks menggunakan EasyOCR..."):
        ocr_text = ocr_easyocr(uploaded_file)
        start = time.time()
        ocr_text = ocr_easyocr(uploaded_file)
        duration = time.time() - start

    st.info(f"⏱️ Waktu proses OCR: {duration:.2f} detik")

    normalized_text = normalize_text(ocr_text)

    st.subheader("=== Hasil OCR: ===")
    st.text_area("Teks Setelah Normalisasi", normalized_text, height=200)

    st.success("Pemrosesan selesai! Hasil OCR dan teks terformat sudah ditampilkan di atas.")
else:
    st.info("Silakan upload gambar dokumen terlebih dahulu untuk memulai proses OCR.")
