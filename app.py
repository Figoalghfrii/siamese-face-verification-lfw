import tempfile
import streamlit as st
import os

from src.inference import verify

st.set_page_config(
    page_title="Face Verification",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Pengaturan CSS kustom untuk antarmuka bertema terang premium (Fintech Light Mode)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;800&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');

/* Penyesuaian gaya visual dasar halaman */
html, body, [data-testid="stAppViewContainer"] {
    background-color: #F8FAFC !important;
    background-image: 
        radial-gradient(at 0% 0%, rgba(0, 82, 255, 0.04) 0px, transparent 50%),
        radial-gradient(at 100% 100%, rgba(99, 102, 241, 0.03) 0px, transparent 50%) !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    color: #1E293B !important;
}

[data-testid="stHeader"] {
    background-color: transparent !important;
}

/* Sembunyikan menu dan footer default Streamlit */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Gaya visual kustom untuk area Header */
.header-container {
    text-align: center;
    margin-top: 30px;
    margin-bottom: 40px;
}
.header-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 800;
    color: #0052FF;
    font-size: 2.8rem;
    margin-bottom: 10px;
    letter-spacing: -0.5px;
}
.header-subtitle {
    color: #64748B;
    font-size: 1rem;
    font-weight: 500;
    letter-spacing: 0.5px;
}

/* Judul bagian unggahan */
.section-title {
    font-family: 'Outfit', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: #0F172A;
    margin-top: 10px;
    margin-bottom: 15px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Kustomisasi elemen File Uploader Streamlit */
[data-testid="stFileUploader"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 20px !important;
    padding: 24px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.02) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: #0052FF !important;
    box-shadow: 0 10px 35px rgba(0, 82, 255, 0.06) !important;
}

/* Dropzone (Area seret dan letakkan file) */
[data-testid="stFileUploaderDropzone"] {
    background-color: #F8FAFC !important;
    border: 1px dashed #CBD5E1 !important;
    border-radius: 14px !important;
    padding: 15px !important;
}

/* Warna teks di dalam File Uploader */
[data-testid="stFileUploader"] p, 
[data-testid="stFileUploader"] span, 
[data-testid="stFileUploader"] label, 
[data-testid="stFileUploader"] small {
    color: #475569 !important;
}

/* Tombol Upload bawaan Streamlit */
[data-testid="stFileUploader"] button {
    background-color: #0052FF !important;
    color: #FFFFFF !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    border: none !important;
    padding: 8px 18px !important;
    transition: background-color 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(0, 82, 255, 0.15) !important;
}
[data-testid="stFileUploader"] button * {
    color: #FFFFFF !important;
}
[data-testid="stFileUploader"] button:hover {
    background-color: #0045D8 !important;
    color: #FFFFFF !important;
    box-shadow: 0 4px 16px rgba(0, 82, 255, 0.25) !important;
}

/* Penyesuaian gambar pratinjau */
[data-testid="stImage"] img {
    border-radius: 16px !important;
    border: 1px solid #E2E8F0 !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.03) !important;
    margin-top: 15px !important;
}

/* Kartu hasil verifikasi bertema terang premium */
.match-card {
    border: 2px solid #10B981;
    box-shadow: 0 4px 25px rgba(16, 185, 129, 0.12);
    background: #ECFDF5;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin-top: 30px;
    transition: all 0.3s ease;
}
.no-match-card {
    border: 2px solid #EF4444;
    box-shadow: 0 4px 25px rgba(239, 68, 68, 0.12);
    background: #FEF2F2;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin-top: 30px;
    transition: all 0.3s ease;
}

.result-status {
    font-family: 'Outfit', sans-serif;
    font-size: 1.6rem;
    font-weight: 800;
    margin-bottom: 5px;
}
.result-score-title {
    color: #64748B;
    font-size: 0.9rem;
    margin-bottom: 12px;
    letter-spacing: 0.5px;
}
.result-score {
    font-family: 'Outfit', sans-serif;
    font-size: 2.2rem;
    font-weight: 800;
}

/* Pengaturan desain progress bar kustom bertema terang */
.progress-container {
    background: #E2E8F0;
    border-radius: 9999px;
    height: 10px;
    width: 80%;
    margin: 15px auto;
    overflow: hidden;
}
.progress-bar-match {
    background: #10B981;
    height: 100%;
    border-radius: 9999px;
}
.progress-bar-nomatch {
    background: #EF4444;
    height: 100%;
    border-radius: 9999px;
}
</style>
""", unsafe_allow_html=True)

# Judul Utama Aplikasi (Bahasa Inggris)
st.markdown("""
<div class="header-container">
    <h1 class="header-title">🔍 Face Verification</h1>
    <p class="header-subtitle">Siamese ResNet18 Facial Authentication System</p>
</div>
""", unsafe_allow_html=True)

# Grid Layout untuk dua kolom pengunggahan gambar
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-title">📷 Upload Image A</div>', unsafe_allow_html=True)
    uploaded_a = st.file_uploader(
        "Choose first image...",
        type=["jpg", "jpeg", "png"],
        key="uploader_a",
        label_visibility="collapsed"
    )
    if uploaded_a:
        st.image(uploaded_a, use_container_width=True)

with col2:
    st.markdown('<div class="section-title">📷 Upload Image B</div>', unsafe_allow_html=True)
    uploaded_b = st.file_uploader(
        "Choose second image...",
        type=["jpg", "jpeg", "png"],
        key="uploader_b",
        label_visibility="collapsed"
    )
    if uploaded_b:
        st.image(uploaded_b, use_container_width=True)

# Proses jalannya verifikasi wajah
if uploaded_a and uploaded_b:
    path_a, path_b = None, None
    try:
        # Menyalin file unggahan ke file sementara
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_a:
            tmp_a.write(uploaded_a.read())
            path_a = tmp_a.name

        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_b:
            tmp_b.write(uploaded_b.read())
            path_b = tmp_b.name

        # Melakukan inferensi menggunakan model Siamese
        score = verify(path_a, path_b)
        
        # Ambang batas optimal dari hasil evaluasi 15 epoch
        threshold = 0.4545
        
        # Konversi skor ke bentuk persentase untuk bar
        score_percent = min(max(int(score * 100), 0), 100)
        
        # Menampilkan kartu hasil verifikasi
        if score > threshold:
            st.markdown(f"""
            <div class="match-card">
                <div class="result-status" style="color: #065F46;">✅ SAME PERSON</div>
                <div class="result-score-title">MODEL SIMILARITY SCORE</div>
                <div class="result-score" style="color: #065F46;">{score:.4f}</div>
                <div class="progress-container">
                    <div class="progress-bar-match" style="width: {score_percent}%"></div>
                </div>
                <div style="font-size: 0.95rem; color: #475569; margin-top: 10px;">
                    Verification successful. Similarity is above the threshold (threshold: {threshold:.4f})
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="no-match-card">
                <div class="result-status" style="color: #991B1B;">❌ DIFFERENT PERSON</div>
                <div class="result-score-title">MODEL SIMILARITY SCORE</div>
                <div class="result-score" style="color: #991B1B;">{score:.4f}</div>
                <div class="progress-container">
                    <div class="progress-bar-nomatch" style="width: {score_percent}%"></div>
                </div>
                <div style="font-size: 0.95rem; color: #475569; margin-top: 10px;">
                    Verification failed. Similarity is below the threshold (threshold: {threshold:.4f})
                </div>
            </div>
            """, unsafe_allow_html=True)
            
    finally:
        # Menghapus file sampah sementara dari server
        if path_a and os.path.exists(path_a):
            try:
                os.unlink(path_a)
            except Exception:
                pass
        if path_b and os.path.exists(path_b):
            try:
                os.unlink(path_b)
            except Exception:
                pass