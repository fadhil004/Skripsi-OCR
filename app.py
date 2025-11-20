import os
os.environ["STREAMLIT_WATCHER_TYPE"] = "none"

import time
import cv2
import numpy as np
import streamlit as st
import easyocr
import re
import unicodedata
from PIL import Image

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="OCR Dokumen Kependudukan", layout="centered")
st.title("🪪 OCR Dokumen Kependudukan (KTP & SIM)")
st.write("Pilih jenis dokumen dan upload gambar untuk membaca teks menggunakan EasyOCR teroptimasi.")

# --- PILIH JENIS DOKUMEN ---
doc_type = st.radio(
    "Pilih jenis dokumen:",
    ["KTP", "SIM Format Baru (2024+)", "SIM Format Lama"],
    captions=[
        "Kartu Tanda Penduduk (elektronik)",
        "SIM dengan format baru (dua bahasa)",
        "SIM lama dengan format numerik"
    ]
)

# --- PREVIEW DOKUMEN ---
if doc_type == "KTP":
    st.image("assets/ktp_preview.jpg", caption="Contoh Format KTP", width=300)
elif "Baru" in doc_type:
    st.image("assets/sim_baru_preview.jpg", caption="Contoh Format SIM Baru (2024+)", width=300)
else:
    st.image("assets/sim_lama_preview.jpg", caption="Contoh Format SIM Lama", width=300)

# --- FUNGSI NORMALISASI TEKS ---
def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = text.upper()
    replacements = {
        "LAKI LAKI": "LAKI-LAKI",
        "LAKILAKI": "LAKI-LAKI",
        "JENISKELAMIN": "JENIS KELAMIN",
        "TEMPAL": "TEMPAT",
        "TEMPATTGL": "TEMPAT/TGL",
        "TEMPAT TGL": "TEMPAT/TGL",
        "TEMPAVTGL": "TEMPAT/TGL",
        "TEMPAT/T9L": "TEMPAT/TGL",
        "ALAMAL": "ALAMAT",
        "SLALUS": "STATUS",
        "SLATUS": "STATUS",
        "RTRW": "RT/RW",
        "RT RW": "RT/RW",
        "KEVDESA": "KEL/DESA",
        "KELDESA": "KEL/DESA",
        "KEL DESA": "KEL/DESA",
        "BELUMITIDAK": "BELUM/TIDAK",
        "?": "7",
        "]": "1",
        "NAMALNAME": "NAMA/NAME",
        "PEKERJAANLOCCUPATION": "PEKERJAAN/LOCCUPATION",
        "KELAMINISEX": "KELAMIN/SEX",

    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = unicodedata.normalize("NFKD", text)
    text = re.sub(r"[^\w\s/.-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- FUNGSI OCR ---
def ocr_easyocr(img_input):
    reader = easyocr.Reader(['id', 'en'], gpu=True)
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

# --- FUNGSI PARSING TEKS BERDASARKAN DOKUMEN ---
import re

def parse_fields(text, doc_type):
    fields = {}

    # ============================
    #       PARSING KTP
    # ============================
    if doc_type == "KTP":

        labels = [
            "NIK", "NAMA", "TEMPAT/TGL LAHIR", "JENIS KELAMIN",
            "ALAMAT", "AGAMA", "STATUS PERKAWINAN", "PEKERJAAN",
            "GOL DARAH", "KEWARGANEGARAAN", "BERLAKU HINGGA"
        ]

        text_joined = " ".join(text.split())

        for i, label in enumerate(labels):
            pattern = fr"{label}\s*[:\-]?\s*([A-Z0-9/.,\-\s]+?)(?=\s+(?:{'|'.join(labels)})|$)"
            match = re.search(pattern, text_joined)
            if match:
                value = match.group(1).strip()
                # Hilangkan jika ketemu label lain
                for next_label in labels:
                    if next_label in value and next_label != label:
                        value = value.split(next_label)[0].strip()
                fields[label] = value
            else:
                fields[label] = "-"

        # SEMBUNYIKAN LABEL YANG TIDAK INGIN DITAMPILKAN
        HIDE_FIELDS = ["GOL DARAH", "KEWARGANEGARAAN", "BERLAKU HINGGA"]
        for h in HIDE_FIELDS:
            fields.pop(h, None)


    elif doc_type == "SIM Format Baru (2024+)":

        clean_text = text

        sim_pattern = r"\b(A|B1|B2|C|C1|C2|D|D1)\s*[0-9][0-9\-]{8,20}\b"
        sim_match = re.search(sim_pattern, clean_text)

        if sim_match:
            fields["NOMOR SIM"] = sim_match.group(0).strip()
            clean_text = clean_text.replace(sim_match.group(0), "")
        else:
            fields["NOMOR SIM"] = "-"

        remove_patterns = [
            r"SEPEDA MOTOR\s*\d+\s*CC",
            r"MOTORCYCLE\s*\d+\s*CC",
            r"SEPEDA\s*MOTOR\s*\d+\s*CC",
            r"MOBIL\s+PENUMPANG\s+PRIBADI",
            r"PASSENGER\s+CAR\s*\/?\s*PERSONAL\s+GOODS",
            r"MOBIL\s+PENUMPANG\s+PRIBADI.*?(?:CAR|PERSONAL|GOODS)", 
            r"PASSENGER\s+CAR.*?GOODS",
        ]
        for rp in remove_patterns:
            clean_text = re.sub(rp, " ", clean_text)

        final_labels = {
            "NAMA":  (
                r"(?:NAMA|NAME)[A-Z]*\s*"        
                r"([A-Z\s]+?)"
                r"(?=\s*(?:TEMPAT|PLACE))"
            ),

            "TEMPAT/TGL LAHIR": (
                r"(?:LAHIR|PLACE)[A-Z]*\s*"
                r"[:\-]?\s*([A-Z]+[\sA-Z]*\s+\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4})"
            ),

            "JENIS KELAMIN": (
                r"(?:JENIS KELAMIN|SEX)[:\-]?\s*(?:[A-Z]{1,2}\s*)?([A-Z]+)"
            ),

            "PEKERJAAN": r"(?:PEKERJAAN|OCCUPATION)[:\-]?\s*([A-Z\s]+)(?=\s*(?:DITERBITKAN))"
        }

        for label, pattern in final_labels.items():
            match = re.search(pattern, clean_text)
            fields[label] = match.group(1).strip() if match else "-"


    elif doc_type == "SIM Format Lama":
        clean_text = text
        sim_pattern = r"\b(A|B1|B2|C|C1|C2|D|D1)\s*[0-9]{3,5}[- ][0-9]{3,5}[- ][0-9]{4,6}\b"

        sim_match = re.search(sim_pattern, clean_text)
        if sim_match:
            fields["NOMOR SIM"] = sim_match.group(0).strip()
            clean_text = clean_text.replace(sim_match.group(0), "")
        else:
            fields["NOMOR SIM"] = "-"

        label_patterns = {
            "NAMA": r"(?<!\d)1\.?(?!\d)\s*([A-Z\s]+?)(?=\s*(?<!\d)2\.?(?!\d))",
            "TEMPAT/TGL LAHIR": r"(?<!\d)2\.?(?!\d)\s*([A-Z0-9\s/.,-]+?)(?=\s*(?<!\d)3\.?(?!\d))",
            "JENIS KELAMIN": r"(?<!\d)3\.?(?!\d)\s*(?:A|B|AB|O|0)?\s*-?\s*(PRIA|WANITA)(?=\s*(?<!\d)4\.?(?!\d))",
            "ALAMAT": r"(?<!\d)4\.?(?!\d)\s*([A-Z0-9\s/.,-]+?)(?=\s*(?<!NO\s)(?<!NO\.)(?<!\d)5\.?(?!\d))",
            "PEKERJAAN": r"(?<!\d)5\.?(?!\d)\s*([A-Z\s]+)"
        }

        for label, pattern in label_patterns.items():
            match = re.search(pattern, clean_text)
            if match:
                value = match.group(1).strip()
                fields[label] = value
                clean_text = clean_text.replace(match.group(0), "")
            else:
                fields[label] = "-"

    return fields


uploaded_file = st.file_uploader("Upload Gambar Dokumen", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Gambar Dokumen Diupload", use_container_width=True)

    with st.spinner("Sedang membaca teks dengan EasyOCR..."):
        start = time.time()
        ocr_text = ocr_easyocr(uploaded_file)
        duration = time.time() - start

    st.info(f"Waktu proses OCR: {duration:.2f} detik")

    normalized_text = normalize_text(ocr_text)
    parsed_fields = parse_fields(normalized_text, doc_type)

    st.subheader("Hasil OCR (Lengkap)")
    st.text_area("Teks Hasil OCR", normalized_text, height=200)

    st.subheader("Hasil Parsing Otomatis")
    for key, val in parsed_fields.items():
        st.write(f"**{key}:** {val}")

    st.success("Pemrosesan selesai. Hasil OCR dan parsing berhasil ditampilkan.")
else:
    st.info("Silakan pilih jenis dokumen dan upload gambar untuk mulai proses OCR.")
