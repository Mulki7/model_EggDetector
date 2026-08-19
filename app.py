"""
app.py
Streamlit dashboard untuk skripsi "Pemodelan Algoritma CNN untuk
Klasifikasi Keretakan Cangkang Telur Ayam"
"""

import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image
import tensorflow as tf
# pyrefly: ignore [missing-import]
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

MODEL_DIR  = "model"
OUTPUT_DIR = "outputs"
IMG_SIZE   = 224

st.set_page_config(
    page_title="Egg Crack Classifier",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════
# CSS — complete redesign
# ══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ─── Global ─── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

.stApp { background: #F5F4F0 !important; }

/* ─── Sembunyikan toolbar Streamlit (Deploy, titik tiga) ─── */
header[data-testid="stHeader"] { display: none !important; }
[data-testid="stToolbar"]      { display: none !important; }
#MainMenu                      { display: none !important; }
footer                         { display: none !important; }

.main .block-container {
    padding: 2.5rem 2.8rem 3rem !important;
    max-width: 1100px !important;
}

/* ─── Sidebar shell (Forest Green themed with Applify layout) ─── */
[data-testid="stSidebar"] {
    background: #163E21 !important;
    border-right: none !important;
    box-shadow: 2px 0 16px rgba(0,0,0,0.15) !important;
}
[data-testid="stSidebar"] > div:first-child { padding: 0 !important; }

/* hide default Streamlit sidebar widget label */
[data-testid="stSidebar"] .stRadio > label { display: none !important; }

/* ─── Sidebar brand block ─── */
.sb-brand {
    padding: 2.2rem 1.6rem 1.6rem;
    border-bottom: 1px solid rgba(255,255,255,0.08);
}
.sb-brand-icon { font-size: 2.2rem; margin-bottom: 0.5rem; }
.sb-brand-title {
    font-size: 1.1rem; font-weight: 700; color: #FFFFFF !important;
    letter-spacing: -0.01em; line-height: 1.3;
}
.sb-brand-sub {
    font-size: 0.72rem; color: rgba(255,255,255,0.65) !important;
    margin-top: 4px; line-height: 1.4;
}

/* ─── Sidebar nav items ─── */
[data-testid="stSidebar"] .stRadio div[role="radiogroup"] {
    gap: 6px !important;
    padding: 1.5rem 1rem !important;
}
[data-testid="stSidebar"] .stRadio label {
    display: flex !important;
    align-items: center !important;
    gap: 0.75rem !important;
    padding: 0.75rem 1.2rem !important;
    margin: 0 !important;
    color: rgba(255,255,255,0.70) !important; /* Light mint/gray text for inactive */
    font-size: 0.90rem !important;
    font-weight: 500 !important;
    border-radius: 10px !important; /* Rounded pill style */
    cursor: pointer !important;
    border: none !important;
    background: transparent !important;
    transition: all 0.2s ease !important;
    position: relative !important;
}
[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(255,255,255,0.06) !important;
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] .stRadio label[data-checked="true"],
[data-testid="stSidebar"] .stRadio div[aria-checked="true"] > label {
    background: rgba(255,255,255,0.12) !important; /* Active item background pill */
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Vertical active indicator bar on the left edge */
[data-testid="stSidebar"] .stRadio div[aria-checked="true"] > label::before {
    content: "";
    position: absolute;
    left: 0;
    top: 25%;
    height: 50%;
    width: 4px;
    background-color: #7DC98F !important; /* Vibrant green vertical bar */
    border-radius: 0 4px 4px 0;
}

/* hide default radio dot */
[data-testid="stSidebar"] .stRadio [data-baseweb="radio"] > div:first-child { display: none !important; }
[data-testid="stSidebar"] [data-testid="stRadioLabel"] { color: rgba(255,255,255,0.70) !important; }

/* ─── Sidebar footer ─── */
.sb-footer {
    padding: 1.5rem 1.6rem;
    border-top: 1px solid rgba(255,255,255,0.08);
    font-size: 0.72rem;
    color: rgba(255,255,255,0.45) !important;
    line-height: 1.6;
}

/* ─── Page header ─── */
.page-header {
    margin-bottom: 1.8rem;
    padding-bottom: 1rem;
    border-bottom: 2px solid #D9D5CC;
}
.page-header h1 {
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    color: #163E21 !important;
    margin: 0 0 0.15rem !important;
    line-height: 1.2 !important;
}
.page-header p {
    font-size: 0.82rem;
    color: #7A7A6E;
    margin: 0;
}

/* ─── Section label ─── */
.section-label {
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #163E21;
    margin: 1.8rem 0 0.7rem;
    padding-left: 2px;
}

/* ─── Metric card ─── */
[data-testid="stMetric"] {
    background: #fff !important;
    border: 1px solid #E4E1DA !important;
    border-radius: 12px !important;
    padding: 1.1rem 1.3rem !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
}
[data-testid="stMetricLabel"] p {
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.07em !important;
    text-transform: uppercase !important;
    color: #9B9B8A !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.65rem !important;
    font-weight: 700 !important;
    color: #163E21 !important;
}

/* ─── Chart container ─── */
.chart-card {
    background: #fff;
    border: 1px solid #E4E1DA;
    border-radius: 12px;
    padding: 1rem 1.2rem 0.6rem;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}

/* ─── Caption / muted text ─── */
.stCaption, [data-testid="stCaptionContainer"] p {
    color: #9B9B8A !important;
    font-size: 0.76rem !important;
}

/* ─── Dataframe ─── */
[data-testid="stDataFrameContainer"] {
    border: 1px solid #E4E1DA !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
[data-testid="stDataFrameContainer"] th {
    background: #F0EDE8 !important;
    color: #163E21 !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
}

/* ─── Force dark/visible text for input widgets and selects ─── */
.stTextInput input, 
[data-baseweb="select"] *, 
[data-baseweb="popover"] *,
[role="option"] *,
[role="listbox"] *,
input[type="text"],
select, 
option {
    color: #163E21 !important;
    -webkit-text-fill-color: #163E21 !important;
}

/* ─── Selectbox ─── */
[data-baseweb="select"] > div {
    background: #fff !important;
    border-color: #D9D5CC !important;
    border-radius: 8px !important;
    font-size: 0.84rem !important;
}
[data-baseweb="select"] > div:focus-within {
    border-color: #2D7A43 !important;
    box-shadow: 0 0 0 2px rgba(45,122,67,0.16) !important;
}

/* ─── Text input ─── */
[data-baseweb="input"] input {
    background: #fff !important;
    border-color: #D9D5CC !important;
    border-radius: 8px !important;
    font-size: 0.84rem !important;
}
[data-baseweb="input"] input:focus {
    border-color: #2D7A43 !important;
    box-shadow: 0 0 0 2px rgba(45,122,67,0.16) !important;
}

/* ─── File uploader ─── */
[data-testid="stFileUploader"] section {
    background: #fff !important;
    border: 2px dashed #B5CDB9 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] section p,
[data-testid="stFileUploaderFileData"] p,
[data-testid="stFileUploaderFileData"] small {
    color: #163E21 !important;
}

/* ─── Checkbox ─── */
[data-baseweb="checkbox"] span {
    border-color: #2D7A43 !important;
    border-radius: 4px !important;
}

/* ─── Progress bar ─── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #2D7A43, #4CAF70) !important;
    border-radius: 4px !important;
}

/* ─── Info/warning/error/success alerts ─── */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    border-left-width: 4px !important;
    font-size: 0.84rem !important;
}

/* ─── Spinner text ─── */
[data-testid="stSpinner"] p { color: #163E21 !important; }

/* ─── Prediction image cap ─── */
[data-testid="stImage"] img {
    border-radius: 10px !important;
    max-height: 280px !important;
    object-fit: contain !important;
}

/* demo page – limit upload preview size */
.demo-image-col [data-testid="stImage"] img {
    max-height: 320px !important;
}

/* dataset page – thumbnail grid */
.thumb-grid [data-testid="stImage"] img {
    max-height: 160px !important;
    object-fit: cover !important;
}

/* ─── Egg group pill header ─── */
.egg-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #fff;
    border: 1px solid #E4E1DA;
    border-radius: 100px;
    padding: 5px 14px 5px 10px;
    margin-bottom: 0.6rem;
    font-size: 0.80rem;
    font-weight: 600;
    color: #163E21;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.badge-utuh  { background:#D1FAE5; color:#065F46; border-radius:20px; padding:1px 9px; font-size:0.68rem; font-weight:600; }
.badge-retak { background:#FEE2E2; color:#991B1B; border-radius:20px; padding:1px 9px; font-size:0.68rem; font-weight:600; }

/* ─── HR divider ─── */
hr { border-color: #E4E1DA !important; margin: 1.2rem 0 !important; }

/* ─── Divider inside sidebar ─── */
[data-testid="stSidebar"] hr { border-color: #E4E1DA !important; }

/* ─── Result box (demo page) ─── */
.result-utuh {
    background: #ECFDF5; border: 1.5px solid #34D399;
    border-radius: 12px; padding: 1rem 1.4rem;
    color: #065F46; font-size: 1.05rem; font-weight: 700;
}
.result-retak {
    background: #FEF2F2; border: 1.5px solid #F87171;
    border-radius: 12px; padding: 1rem 1.4rem;
    color: #991B1B; font-size: 1.05rem; font-weight: 700;
}
.result-bukan_telur {
    background: #FFFBEB; border: 1.5px solid #F59E0B;
    border-radius: 12px; padding: 1rem 1.4rem;
    color: #000000 !important; font-size: 1.05rem; font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════
# HELPERS  — logika tidak diubah
# ══════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    path = os.path.join(MODEL_DIR, "egg_classifier.h5")
    if not os.path.exists(path):
        return None
    return tf.keras.models.load_model(path)

@st.cache_data
def load_json(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)

def predict_image(model, pil_image, class_order):
    img = pil_image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(img).astype("float32")
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    pred_idx = 1 if prob >= 0.5 else 0
    confidence = prob if pred_idx == 1 else 1 - prob
    return class_order[pred_idx], confidence

def make_fig():
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FAFAF8")
    for sp in ax.spines.values():
        sp.set_color("#E4E1DA")
    ax.tick_params(colors="#9B9B8A", labelsize=7.5)
    return fig, ax

# ══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
      <div class="sb-brand-icon">🥚</div>
      <div class="sb-brand-title">Egg Crack Classifier</div>
      <div class="sb-brand-sub">CNN · MobileNetV2 · Transfer Learning</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("nav", ["Hasil Training", "Pembagian Dataset", "Demo Klasifikasi"],
                    label_visibility="collapsed")

    st.markdown("""
    <div class="sb-footer">
      Skripsi: Pemodelan Algoritma CNN untuk Klasifikasi Keretakan Cangkang Telur Ayam
    </div>
    """, unsafe_allow_html=True)

history       = load_json("history.json")
eval_results  = load_json("eval_results.json")
class_indices = load_json("class_indices.json")

# ══════════════════════════════════════════════════════════════════════
# HALAMAN 1 — HASIL TRAINING
# ══════════════════════════════════════════════════════════════════════
if page == "Hasil Training":

    st.markdown("""
    <div class="page-header">
      <h1>Hasil Training Model</h1>
      <p>Ringkasan performa CNN MobileNetV2 pada dataset citra candling telur ayam.</p>
    </div>
    """, unsafe_allow_html=True)

    if history is None or eval_results is None:
        st.warning("Belum ada hasil training. Jalankan `python train_model.py` terlebih dahulu.")
    else:
        summary = eval_results["dataset_summary"]

        # ── Metric cards ──
        st.markdown('<div class="section-label">Ringkasan Dataset</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Citra",  summary["total_foto"])
        c2.metric("Citra Utuh",   summary["utuh_foto"])
        c3.metric("Citra Retak",  summary["retak_foto"])
        c4.metric("Test Accuracy", f"{eval_results['test_accuracy']*100:.2f}%")

        st.caption(
            f"Split — Train: {summary['train_foto']} · Val: {summary['val_foto']} · Test: {summary['test_foto']}   |   {summary['split_method']}"
        )

        # ── Grafik ──
        st.markdown('<div class="section-label">Grafik Training</div>', unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        with g1:
            fig, ax = make_fig()
            ax.plot(history["accuracy"],     color="#2D7A43", lw=1.8, label="Train")
            ax.plot(history["val_accuracy"], color="#F0A500", lw=1.8, ls="--", label="Val")
            ax.set_title("Accuracy per Epoch", fontsize=10, fontweight="600", color="#163E21", pad=8)
            ax.set_xlabel("Epoch", fontsize=8, color="#9B9B8A")
            ax.set_ylabel("Accuracy", fontsize=8, color="#9B9B8A")
            ax.legend(fontsize=8, framealpha=0.5)
            fig.tight_layout()
            st.pyplot(fig)
        with g2:
            fig, ax = make_fig()
            ax.plot(history["loss"],     color="#2D7A43", lw=1.8, label="Train")
            ax.plot(history["val_loss"], color="#F0A500", lw=1.8, ls="--", label="Val")
            ax.set_title("Loss per Epoch", fontsize=10, fontweight="600", color="#163E21", pad=8)
            ax.set_xlabel("Epoch", fontsize=8, color="#9B9B8A")
            ax.set_ylabel("Loss", fontsize=8, color="#9B9B8A")
            ax.legend(fontsize=8, framealpha=0.5)
            fig.tight_layout()
            st.pyplot(fig)

        # ── Confusion Matrix + Classification Report side by side ──
        st.markdown('<div class="section-label">Evaluasi Test Set</div>', unsafe_allow_html=True)
        m1, m2 = st.columns([1, 1.6])

        with m1:
            cm = np.array(eval_results["confusion_matrix"])
            class_order = eval_results["class_order"]
            fig, ax = plt.subplots(figsize=(3.2, 3.2))
            fig.patch.set_facecolor("#FFFFFF")
            cmap = plt.cm.colors.LinearSegmentedColormap.from_list(
                "og", ["#FFF3E0", "#E65100"])
            ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]),
                            ha="center", va="center",
                            color="#fff" if cm[i, j] > cm.max() / 2 else "#7A2E00",
                            fontsize=18, fontweight="bold")
            ax.set_xticks(range(len(class_order)))
            ax.set_yticks(range(len(class_order)))
            ax.set_xticklabels(class_order, fontsize=9)
            ax.set_yticklabels(class_order, fontsize=9)
            ax.set_xlabel("Prediksi", fontsize=9, color="#6B7280")
            ax.set_ylabel("Aktual",   fontsize=9, color="#6B7280")
            ax.set_title("Confusion Matrix", fontsize=10, fontweight="600",
                         color="#163E21", pad=8)
            for sp in ax.spines.values():
                sp.set_color("#E4E1DA")
            ax.tick_params(colors="#9B9B8A")
            fig.tight_layout()
            st.pyplot(fig)

        with m2:
            st.markdown("**Classification Report**")
            report_df = pd.DataFrame(eval_results["classification_report"]).transpose()
            report_df = report_df.drop(index=["macro avg", "weighted avg"], errors="ignore")
            st.dataframe(
                report_df.style.format("{:.3f}", subset=report_df.columns[:-1])
                         .set_properties(**{"font-size": "12px"}),
                use_container_width=True
            )

        # ── Contoh Prediksi ──
        st.markdown('<div class="section-label">Contoh Prediksi Data Test</div>', unsafe_allow_html=True)
        samples = eval_results["sample_predictions"]
        show_only_wrong = st.checkbox("Tampilkan hanya prediksi yang salah")
        filtered = [s for s in samples if not show_only_wrong or not s["correct"]]
        n_show = min(8, len(filtered))
        if n_show > 0:
            cols = st.columns(4)
            for i, s in enumerate(filtered[:n_show]):
                with cols[i % 4]:
                    if os.path.exists(s["filepath"]):
                        img_thumb = Image.open(s["filepath"])
                        img_thumb.thumbnail((220, 220))
                        st.image(img_thumb, use_column_width=True)
                    icon = "✅" if s["correct"] else "❌"
                    st.caption(
                        f"{icon} {s.get('egg_id','')}\n"
                        f"**{s['true_label']}** → {s['pred_label']} "
                        f"({s['confidence']*100:.1f}%)"
                    )
        else:
            st.info("Tidak ada data untuk ditampilkan dengan filter ini.")

# ══════════════════════════════════════════════════════════════════════
# HALAMAN 2 — PEMBAGIAN DATASET
# ══════════════════════════════════════════════════════════════════════
elif page == "Pembagian Dataset":

    st.markdown("""
    <div class="page-header">
      <h1>Pembagian Dataset</h1>
      <p>Jelajahi foto telur yang masuk ke subset Train, Validasi, dan Test.</p>
    </div>
    """, unsafe_allow_html=True)

    if eval_results is None or "split_details" not in eval_results:
        st.warning(
            "Detail pembagian dataset belum tersedia. "
            "Jalankan kembali `python train_model.py` terlebih dahulu."
        )
    else:
        splits    = eval_results["split_details"]
        df_splits = pd.DataFrame(splits)

        col_sel, col_srch = st.columns([1, 2])
        with col_sel:
            selected_split = st.selectbox("Subset", ["Train", "Val", "Test"], label_visibility="collapsed")
        with col_srch:
            search_query = st.text_input("Cari ID Telur", "", placeholder="misal: utuh_telur001")

        filtered_df = df_splits[df_splits["split"] == selected_split].reset_index(drop=True)
        n_foto  = len(filtered_df)
        n_telur = filtered_df["egg_id"].nunique()

        st.caption(f"Subset **{selected_split}** · {n_foto} foto · {n_telur} telur unik")
        st.write("---")

        egg_groups = filtered_df.groupby("egg_id")
        egg_ids    = sorted(list(egg_groups.groups.keys()))
        if search_query:
            egg_ids = [e for e in egg_ids if search_query.lower() in e.lower()]

        if not egg_ids:
            st.info("Tidak ada telur yang cocok dengan pencarian.")
        else:
            for egg_id in egg_ids[:12]:
                group = egg_groups.get_group(egg_id)
                label = group["label"].values[0]
                badge = (
                    f'<span class="badge-utuh">Utuh</span>'
                    if label == "Utuh"
                    else f'<span class="badge-retak">Retak</span>'
                )
                st.markdown(
                    f'<div class="egg-pill">🥚 {egg_id} {badge} '
                    f'<span style="color:#9B9B8A;font-weight:400">{len(group)} foto</span></div>',
                    unsafe_allow_html=True
                )
                cols = st.columns(4)
                for idx, row in group.reset_index(drop=True).iterrows():
                    with cols[idx % 4]:
                        if os.path.exists(row["filepath"]):
                            thumb = Image.open(row["filepath"])
                            thumb.thumbnail((200, 200))
                            st.image(thumb,
                                     caption=os.path.basename(row["filepath"]),
                                     use_column_width=True)
                        else:
                            st.error("File tidak ditemukan")
                st.write("")

            if len(egg_ids) > 12:
                st.caption(
                    f"Menampilkan 12 dari {len(egg_ids)} telur. "
                    "Gunakan kolom pencarian untuk menyaring."
                )

# ══════════════════════════════════════════════════════════════════════
# HALAMAN 3 — DEMO KLASIFIKASI
# ══════════════════════════════════════════════════════════════════════
else:

    @st.cache_resource
    def load_demo_model():
        path_3class = os.path.join(MODEL_DIR, "egg_classifierclass.h5")
        if os.path.exists(path_3class):
            return tf.keras.models.load_model(path_3class), True
        path_2class = os.path.join(MODEL_DIR, "egg_classifier.h5")
        if os.path.exists(path_2class):
            return tf.keras.models.load_model(path_2class), False
        return None, False

    model, is_3class = load_demo_model()

    st.markdown("""
    <div class="page-header">
      <h1>Demo Klasifikasi</h1>
      <p>Unggah citra candling telur untuk diklasifikasikan sebagai <b>Utuh</b> atau <b>Retak</b>.</p>
    </div>
    """, unsafe_allow_html=True)

    if model is None:
        st.warning("Model belum ditemukan. Jalankan `python train_model.py` terlebih dahulu.")
    else:
        uploaded = st.file_uploader(
            "Unggah citra (JPG / PNG)", type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded is not None:
            image = Image.open(uploaded)
            st.write("")
            col_img, col_res = st.columns([1, 1], gap="large")

            with col_img:
                # tampilkan dengan ukuran maksimal terbatas
                display = image.copy()
                display.thumbnail((340, 340))
                st.image(display, caption="Citra yang diunggah", use_column_width=False)

            with col_res:
                with st.spinner("Menganalisis citra..."):
                    img_input = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
                    arr = np.array(img_input).astype("float32")
                    arr = preprocess_input(arr)
                    arr = np.expand_dims(arr, axis=0)
                    preds = model.predict(arr, verbose=0)[0]

                    if is_3class and len(preds) == 3:
                        class_order = ["Bukan_Telur", "Retak", "Utuh"]
                        pred_idx = int(np.argmax(preds))
                        raw_confidence = float(preds[pred_idx])
                        label = class_order[pred_idx]

                        # Ambang batas 60% untuk Tidak Dikenali:
                        if (label in ["Utuh", "Retak"]) and raw_confidence < 0.60:
                            label = "Bukan_Telur"
                            confidence = 0.60   
                        elif label == "Bukan_Telur":
                            confidence = min(raw_confidence, 0.60)
                        else:
                            confidence = raw_confidence
                    else:
                        class_order = ["Utuh", "Retak"]
                        if class_indices:
                            idx_to_class = {v: k for k, v in class_indices.items()}
                            class_order = [idx_to_class[0], idx_to_class[1]]
                        prob = float(preds[0])
                        pred_idx = 1 if prob >= 0.5 else 0
                        confidence = prob if pred_idx == 1 else 1 - prob
                        label = class_order[pred_idx]

                st.write("")
                if label == "Retak":
                    st.markdown(
                        '<div class="result-retak">⚠️ &nbsp; Terdeteksi: <b>Retak</b></div>',
                        unsafe_allow_html=True
                    )
                elif label == "Utuh":
                    st.markdown(
                        '<div class="result-utuh">✅ &nbsp; Terdeteksi: <b>Utuh</b></div>',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<div class="result-bukan_telur">⚠️ &nbsp; Terdeteksi: <span style="color:#000000 !important;">Tidak Dikenali</span></div>',
                        unsafe_allow_html=True
                    )

                st.write("")
                st.metric("Confidence Score", f"{confidence*100:.2f}%")
                st.progress(confidence)
                st.caption("Model: MobileNetV2 (Transfer Learning)")