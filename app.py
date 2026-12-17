import json
import os
import time
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Axiolance • GTSRB Traffic Sign Vision",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean SaaS CSS — Inspired by Axiolance Webflow Template
# Crisp grid layout, bold typography, sharp hairline borders, fixed pill segmented tabs
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg-base: #0A0A0C;
        --bg-surface: #121215;
        --bg-surface-hover: #1A1A1F;
        --border: #26262C;
        --border-strong: #3F3F46;
        --text-primary: #FAFAFA;
        --text-secondary: #A1A1AA;
        --text-muted: #71717A;
        --accent: #FFFFFF;
        --accent-dim: #27272A;
        --success: #22C55E;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    .stApp {
        background-color: var(--bg-base);
    }

    /* Hide default Streamlit chrome */
    header[data-testid="stHeader"] {
        background: transparent;
    }
    #MainMenu, footer {
        visibility: hidden;
    }

    /* Container spacing */
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    /* Top Navbar */
    .ax-nav {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 14px 0 24px 0;
        border-bottom: 1px solid var(--border);
        margin-bottom: 32px;
    }
    .ax-brand {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.15rem;
        letter-spacing: -0.03em;
        color: var(--text-primary);
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .ax-brand-dot {
        width: 10px;
        height: 10px;
        background: var(--text-primary);
        border-radius: 2px;
        display: inline-block;
    }
    .ax-meta {
        font-size: 0.82rem;
        color: var(--text-muted);
        border: 1px solid var(--border);
        padding: 5px 12px;
        border-radius: 6px;
        background: var(--bg-surface);
    }

    /* Hero Section */
    .ax-hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.75rem;
        font-weight: 700;
        letter-spacing: -0.04em;
        line-height: 1.08;
        color: var(--text-primary);
        margin: 0 0 12px 0;
    }
    .ax-hero-sub {
        font-size: 1rem;
        color: var(--text-secondary);
        line-height: 1.55;
        max-width: 640px;
        margin: 0 0 28px 0;
    }

    /* Sharp SaaS Metric Cards */
    .ax-card {
        background: var(--bg-surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 20px;
        transition: border-color 0.2s ease, transform 0.2s ease;
        height: 100%;
    }
    .ax-card:hover {
        border-color: var(--border-strong);
        transform: translateY(-2px);
    }
    .ax-card-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin-bottom: 8px;
    }
    .ax-card-val {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: var(--text-primary);
        line-height: 1.1;
    }
    .ax-card-note {
        font-size: 0.8rem;
        color: var(--text-secondary);
        margin-top: 6px;
    }

    /* Prediction Result Box */
    .ax-result-box {
        background: var(--bg-surface);
        border: 1px solid var(--border-strong);
        border-radius: 10px;
        padding: 24px;
        margin-bottom: 18px;
    }
    .ax-result-tag {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0A0A0C;
        background: #FAFAFA;
        padding: 3px 9px;
        border-radius: 4px;
        margin-bottom: 12px;
    }
    .ax-result-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: var(--text-primary);
        margin-bottom: 8px;
    }
    .ax-result-stats {
        display: flex;
        gap: 20px;
        font-size: 0.85rem;
        color: var(--text-secondary);
    }

    /* Interactive Probability Bars */
    .ax-bar-row {
        margin-bottom: 12px;
    }
    .ax-bar-header {
        display: flex;
        justify-content: space-between;
        font-size: 0.85rem;
        margin-bottom: 5px;
    }
    .ax-bar-track {
        width: 100%;
        height: 6px;
        background: #202026;
        border-radius: 3px;
        overflow: hidden;
    }
    .ax-bar-fill {
        height: 100%;
        background: #FAFAFA;
        border-radius: 3px;
        transition: width 0.4s ease;
    }
    .ax-bar-fill-dim {
        height: 100%;
        background: #52525B;
        border-radius: 3px;
    }

    /* Tabs Styling — Clean Pill Segmented Control (Fixed) */
    .stTabs [data-baseweb="tab-list"] {
        display: inline-flex !important;
        gap: 6px !important;
        background: #121215 !important;
        padding: 6px !important;
        border-radius: 12px !important;
        border: 1px solid #26262C !important;
        width: fit-content !important;
        margin-bottom: 24px !important;
    }

    /* Hapus garis highlight & border merah bawaan Streamlit */
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Tab default (tidak aktif) */
    .stTabs button[data-baseweb="tab"] {
        background: transparent !important;
        color: #A1A1AA !important;
        border-radius: 8px !important;
        padding: 10px 22px !important;
        margin: 0 !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
        border: 1px solid transparent !important;
        white-space: nowrap !important;
        height: auto !important;
        transition: background 0.18s ease, color 0.18s ease !important;
    }

    /* Paksa warna teks di dalam tab tidak aktif (biar tidak merah) */
    .stTabs button[data-baseweb="tab"] p {
        color: inherit !important;
        margin: 0 !important;
        padding: 0 !important;
        line-height: 1.2 !important;
    }

    /* Hover tab tidak aktif (netral, bukan merah) */
    .stTabs button[data-baseweb="tab"]:hover {
        background: #1F1F26 !important;
        color: #FAFAFA !important;
        border-color: #2E2E36 !important;
    }

    /* Tab aktif (putih solid, padding lega) */
    .stTabs button[data-baseweb="tab"][aria-selected="true"] {
        background: #FAFAFA !important;
        color: #0A0A0C !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35) !important;
    }

    .stTabs button[data-baseweb="tab"][aria-selected="true"] p {
        color: #0A0A0C !important;
        font-weight: 600 !important;
    }

    /* File Uploader */
    [data-testid="stFileUploader"] {
        background: var(--bg-surface);
        border: 1px dashed var(--border-strong);
        border-radius: 10px;
        padding: 14px;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: var(--text-primary);
    }

    /* Divider */
    hr {
        border-color: var(--border) !important;
        margin: 28px 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
IMG_SIZE = (64, 64)

MODEL_FILES = {
    "ResNet50 (Fine-Tuned)": os.path.join(MODELS_DIR, "resnet50.keras"),
    "MobileNetV2 (Fine-Tuned)": os.path.join(MODELS_DIR, "mobilenetv2.keras"),
}


@st.cache_resource
def load_class_names():
    path = os.path.join(MODELS_DIR, "class_names.json")
    if not os.path.exists(path):
        st.error(f"File `{path}` tidak ditemukan.")
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_model(model_path: str):
    if not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path, compile=False)


def preprocess_image(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def run_inference(model, image: Image.Image):
    t0 = time.perf_counter()
    inp = preprocess_image(image)
    preds = model.predict(inp, verbose=0)[0]
    latency_ms = (time.perf_counter() - t0) * 1000
    return preds, latency_ms


# Clean Top Navbar
st.markdown(
    """
    <div class="ax-nav">
        <div class="ax-brand">
            <span class="ax-brand-dot"></span>
            <span>GTSRB Vision</span>
        </div>
        <div class="ax-meta">UAP Pembelajaran Mesin • UMM</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Hero Header
st.markdown('<h1 class="ax-hero-title">Traffic Sign Recognition,<br>Built for Accuracy.</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="ax-hero-sub">Bandingkan hasil inferensi secara langsung antara arsitektur <b>ResNet50</b> dan <b>MobileNetV2</b> pada 43 kategori rambu lalu lintas Jerman (GTSRB) dengan latensi terukur.</p>',
    unsafe_allow_html=True,
)

# Summary Metrics Row
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown(
        '<div class="ax-card"><div class="ax-card-label">ResNet50 Acc</div><div class="ax-card-val">97.70%</div><div class="ax-card-note">23.8M params • Val set</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        '<div class="ax-card"><div class="ax-card-label">MobileNetV2 Acc</div><div class="ax-card-val">94.53%</div><div class="ax-card-note">2.4M params • Ringan</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        '<div class="ax-card"><div class="ax-card-label">Total Kelas</div><div class="ax-card-val">43</div><div class="ax-card-note">GTSRB Standard ID 0–42</div></div>',
        unsafe_allow_html=True,
    )
with m4:
    st.markdown(
        '<div class="ax-card"><div class="ax-card-label">Input Tensor</div><div class="ax-card-val">64×64</div><div class="ax-card-note">RGB • Keras 3 (.keras)</div></div>',
        unsafe_allow_html=True,
    )

st.write("")
class_names = load_class_names()

# Interactive Top Navigation Tabs (Clean Pill Segmented Control)
tab_infer, tab_compare, tab_eval, tab_classes = st.tabs(
    ["◎  Prediksi Interaktif", "⇄  Bandingkan 2 Model", "▤  Evaluasi & Grafik", "≡  Daftar 43 Kelas"]
)

# ================= TAB 1: PREDIKSI INTERAKTIF =================
with tab_infer:
    ctrl_col, res_col = st.columns([1, 1.35], gap="large")

    with ctrl_col:
        st.markdown("#### 1. Konfigurasi Model")
        selected_model = st.radio(
            "Pilih arsitektur:",
            list(MODEL_FILES.keys()),
            horizontal=True,
            label_visibility="collapsed",
        )
        top_k = st.slider("Jumlah Top-K prediksi yang ditampilkan:", min_value=3, max_value=10, value=5)

        st.markdown("#### 2. Input Gambar")
        input_mode = st.radio("Sumber gambar:", ["Upload File", "Ambil dari Kamera"], horizontal=True)
        if input_mode == "Upload File":
            img_file = st.file_uploader("Upload JPG/PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
        else:
            img_file = st.camera_input("Foto rambu lalu lintas")

        if img_file is not None:
            image = Image.open(img_file)
            st.image(image, caption="Preview Input", use_container_width=True)

    with res_col:
        st.markdown("#### Hasil Analisis")
        if img_file is None:
            st.markdown(
                """
                <div class="ax-card" style="padding: 40px 24px; text-align: center;">
                    <div class="ax-card-label">Menunggu Input</div>
                    <div style="color: #A1A1AA; font-size: 0.95rem; margin-top: 6px;">
                        Upload gambar rambu dari <code>gtsrb_data/Test/</code> atau gunakan kamera di sebelah kiri untuk mulai inferensi.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if class_names is None:
                st.stop()
            model_path = MODEL_FILES[selected_model]
            model = load_model(model_path)
            if model is None:
                st.error(f"File model `{model_path}` tidak ditemukan.")
                st.stop()

            with st.spinner("Memproses gambar..."):
                preds, latency_ms = run_inference(model, image)

            top_indices = np.argsort(preds)[::-1][:top_k]
            best_idx = top_indices[0]
            best_label = class_names[best_idx]
            best_conf = float(preds[best_idx]) * 100

            st.markdown(
                f"""
                <div class="ax-result-box">
                    <div class="ax-result-tag">Top Prediction</div>
                    <div class="ax-result-title">{best_label}</div>
                    <div class="ax-result-stats">
                        <span>Confidence: <b style="color:#FAFAFA;">{best_conf:.2f}%</b></span>
                        <span>Latensi: <b style="color:#FAFAFA;">{latency_ms:.1f} ms</b></span>
                        <span>Model: <b style="color:#FAFAFA;">{selected_model.split(' ')[0]}</b></span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(f"**Distribusi Top-{top_k} Probabilitas**")
            for rank, idx in enumerate(top_indices):
                lbl = class_names[idx]
                pct = float(preds[idx]) * 100
                fill_cls = "ax-bar-fill" if rank == 0 else "ax-bar-fill-dim"
                st.markdown(
                    f"""
                    <div class="ax-bar-row">
                        <div class="ax-bar-header">
                            <span style="color: {'#FAFAFA' if rank == 0 else '#A1A1AA'}; font-weight: {'600' if rank == 0 else '400'};">{rank+1}. {lbl}</span>
                            <span style="color: #FAFAFA; font-variant-numeric: tabular-nums;">{pct:.2f}%</span>
                        </div>
                        <div class="ax-bar-track">
                            <div class="{fill_cls}" style="width: {max(pct, 0.8)}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# ================= TAB 2: BANDINGKAN 2 MODEL LANGSUNG =================
with tab_compare:
    st.markdown("#### Uji Head-to-Head: ResNet50 vs MobileNetV2")
    st.caption("Upload satu gambar untuk melihat apakah kedua model sepakat, beserta selisih confidence dan kecepatannya.")
    cmp_file = st.file_uploader("Upload gambar untuk perbandingan", type=["jpg", "jpeg", "png"], key="cmp_upload")

    if cmp_file is not None and class_names is not None:
        c_img = Image.open(cmp_file)
        col_a, col_b, col_c = st.columns([0.8, 1.1, 1.1], gap="medium")
        with col_a:
            st.image(c_img, caption="Input", use_container_width=True)

        results = {}
        for col, (m_name, m_path) in zip([col_b, col_c], MODEL_FILES.items()):
            model = load_model(m_path)
            with col:
                if model is None:
                    st.error(f"`{m_path}` tidak ditemukan.")
                    continue
                preds, lat = run_inference(model, c_img)
                idx = int(np.argmax(preds))
                lbl = class_names[idx]
                conf = float(preds[idx]) * 100
                results[m_name] = (lbl, conf, lat)

                st.markdown(
                    f"""
                    <div class="ax-card">
                        <div class="ax-card-label">{m_name}</div>
                        <div style="font-family:'Space Grotesk',sans-serif; font-size:1.3rem; font-weight:700; color:#FAFAFA; margin:6px 0;">{lbl}</div>
                        <div style="font-size:0.88rem; color:#A1A1AA;">
                            Confidence: <b style="color:#FAFAFA;">{conf:.2f}%</b><br>
                            Waktu inferensi: <b style="color:#FAFAFA;">{lat:.1f} ms</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if len(results) == 2:
            vals = list(results.values())
            if vals[0][0] == vals[1][0]:
                st.success(f"Kedua model **sepakat** memprediksi: **{vals[0][0]}**.")
            else:
                st.warning(f"Hasil berbeda: **ResNet50** → `{vals[0][0]}` vs **MobileNetV2** → `{vals[1][0]}`.")

# ================= TAB 3: EVALUASI & GRAFIK =================
with tab_eval:
    comp_csv = os.path.join(OUTPUTS_DIR, "model_comparison.csv")
    if os.path.exists(comp_csv):
        st.markdown("#### Ringkasan Metrik Evaluasi")
        df_comp = pd.read_csv(comp_csv)
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

    comp_png = os.path.join(OUTPUTS_DIR, "model_comparison.png")
    if os.path.exists(comp_png):
        st.image(comp_png, caption="Perbandingan Akurasi, Precision, Recall, dan F1-Score", use_container_width=True)

    st.divider()
    st.markdown("#### Grafik Training (Accuracy & Loss)")
    c1, c2 = st.columns(2)
    with c1:
        p = os.path.join(OUTPUTS_DIR, "history_mobilenetv2.png")
        if os.path.exists(p):
            st.image(p, caption="MobileNetV2", use_container_width=True)
    with c2:
        p = os.path.join(OUTPUTS_DIR, "history_resnet50.png")
        if os.path.exists(p):
            st.image(p, caption="ResNet50", use_container_width=True)

    st.divider()
    st.markdown("#### Confusion Matrix (43 Kelas)")
    cm_choice = st.radio("Pilih Confusion Matrix:", ["ResNet50", "MobileNetV2"], horizontal=True)
    cm_file = "cm_resnet50.png" if cm_choice == "ResNet50" else "cm_mobilenetv2.png"
    p_cm = os.path.join(OUTPUTS_DIR, cm_file)
    if os.path.exists(p_cm):
        st.image(p_cm, caption=f"Confusion Matrix — {cm_choice}", use_container_width=True)

    st.divider()
    st.markdown("#### Classification Report")
    rep_choice = st.selectbox("Pilih laporan model:", ["ResNet50", "MobileNetV2"])
    rep_file = "classification_report_resnet50.txt" if rep_choice == "ResNet50" else "classification_report_mobilenetv2.txt"
    p_rep = os.path.join(OUTPUTS_DIR, rep_file)
    if os.path.exists(p_rep):
        with open(p_rep, "r", encoding="utf-8") as f:
            st.code(f.read(), language="text")

# ================= TAB 4: DAFTAR 43 KELAS =================
with tab_classes:
    st.markdown("#### Cari & Jelajahi 43 Kelas GTSRB")
    if class_names is not None:
        search = st.text_input("Filter nama rambu (contoh: speed, curve, stop, pedestrians):", "")
        rows = [
            {"Index Output": i, "Nama Kelas Rambu": name}
            for i, name in enumerate(class_names)
            if search.lower() in name.lower()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
