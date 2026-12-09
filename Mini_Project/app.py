import io
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from fraud_utils import FITUR, KOLOM_INPUT, alasan_risiko, build_features

MODEL_PATH, METRICS_PATH, DATA_PATH = "model/model_fraud.pkl", "model/metrics.json", "data/transaksi_simulasi.csv"

st.set_page_config(page_title="Deteksi Fraud Transaksi", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Memuat model...")
def muat_model():
    """Muat model; jika file tidak ada / versi scikit-learn tidak cocok, latih ulang otomatis."""
    try:
        bundle = joblib.load(MODEL_PATH)
        with open(METRICS_PATH) as f:
            return bundle, json.load(f)
    except Exception:
        import train
        os.makedirs("model", exist_ok=True)
        os.makedirs("data", exist_ok=True)
        metrics = train.main()
        return joblib.load(MODEL_PATH), metrics


@st.cache_data
def muat_data():
    return pd.read_csv(DATA_PATH) if os.path.exists(DATA_PATH) else None


bundle, M = muat_model()
model, THR_DEFAULT = bundle["model"], bundle["threshold"]


def skor(raw: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(build_features(raw))[:, 1]


def level(p, thr):
    if p >= max(thr, 0.8):
        return "Tinggi", "🔴"
    if p >= thr:
        return "Sedang", "🟠"
    return "Rendah", "🟢"


# ---------------- Sidebar ----------------
st.sidebar.title("🛡️ Deteksi Fraud")
st.sidebar.caption(f"Model: **{bundle['nama_model']}**")
THR = st.sidebar.slider("Threshold keputusan", 0.05, 0.95, float(THR_DEFAULT), 0.01,
                        help="Transaksi dengan skor ≥ threshold ditandai mencurigakan. "
                             "Turunkan untuk menangkap lebih banyak fraud (lebih banyak false alarm).")
st.sidebar.caption(f"Default hasil tuning biaya: {THR_DEFAULT:.2f}")
st.sidebar.info("Data bersifat **simulasi** untuk keperluan pembelajaran. "
                "Bukan untuk keputusan keuangan nyata.")

st.title("Deteksi Fraud Transaksi Kartu")
tab1, tab2, tab3, tab4 = st.tabs(["🔍 Cek Transaksi", "📂 Cek Batch (CSV)", "📊 Eksplorasi Data", "📈 Performa Model"])

# ---------------- Tab 1: single ----------------
PRESET = {
    "normal": dict(nominal=120.0, rata2=150.0, jam=13, jarak=3.0, txn=2, online=False, luar=False, usia=1200),
    "curiga": dict(nominal=2500.0, rata2=150.0, jam=3, jarak=80.0, txn=7, online=True, luar=True, usia=20),
}
if "f" not in st.session_state:
    st.session_state.f = PRESET["normal"].copy()

with tab1:
    st.subheader("Cek satu transaksi")
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Contoh normal"):
        st.session_state.f = PRESET["normal"].copy()
    if c2.button("Contoh mencurigakan"):
        st.session_state.f = PRESET["curiga"].copy()
    f = st.session_state.f

    with st.form("form_transaksi"):
        a, b = st.columns(2)
        nominal = a.number_input("Nominal transaksi (ribu Rp)", min_value=1.0, value=float(f["nominal"]), step=10.0)
        rata2 = b.number_input("Rata-rata nominal transaksi nasabah (ribu Rp)", min_value=1.0, value=float(f["rata2"]), step=10.0)
        jam = a.slider("Jam transaksi", 0, 23, int(f["jam"]))
        jarak = b.number_input("Jarak dari lokasi rumah (km)", min_value=0.0, value=float(f["jarak"]))
        txn = a.number_input("Jumlah transaksi 24 jam terakhir", min_value=1, value=int(f["txn"]))
        usia = b.number_input("Usia akun (hari)", min_value=1, value=int(f["usia"]))
        online = a.checkbox("Transaksi online", value=bool(f["online"]))
        luar = b.checkbox("Transaksi luar negeri", value=bool(f["luar"]))
        kirim = st.form_submit_button("Cek transaksi", type="primary")

    if kirim:
        raw = pd.DataFrame([dict(nominal=nominal, rata2_nominal_nasabah=rata2, jam=jam, jarak_dari_rumah_km=jarak,
                                 jumlah_txn_24jam=txn, is_online=int(online), is_luar_negeri=int(luar),
                                 usia_akun_hari=usia)])
        p = float(skor(raw)[0])
        lv, ikon = level(p, THR)
        m1, m2, m3 = st.columns(3)
        m1.metric("Skor risiko fraud", f"{p:.1%}")
        m2.metric("Tingkat risiko", f"{ikon} {lv}")
        m3.metric("Keputusan", "TANDAI" if p >= THR else "LOLOSKAN")
        st.progress(min(p, 1.0))
        if p >= THR:
            st.error("⚠️ Transaksi ditandai **mencurigakan** — perlu diverifikasi analis.")
        else:
            st.success("✅ Transaksi tampak **normal**.")
        alasan = alasan_risiko(raw.iloc[0])
        if alasan:
            st.markdown("**Faktor yang perlu diperhatikan:**\n" + "\n".join(f"- {x}" for x in alasan))

# ---------------- Tab 2: batch ----------------
with tab2:
    st.subheader("Cek banyak transaksi sekaligus")
    st.write("Unggah CSV dengan kolom: `" + "`, `".join(KOLOM_INPUT) + "`.")
    if os.path.exists("data/contoh_batch.csv"):
        with open("data/contoh_batch.csv", "rb") as fh:
            st.download_button("⬇️ Unduh contoh CSV", fh.read(), "contoh_batch.csv", "text/csv")
    up = st.file_uploader("Unggah file CSV", type="csv")
    if up is not None:
        try:
            raw = pd.read_csv(up)
            kurang = [c for c in KOLOM_INPUT if c not in raw.columns]
            if kurang:
                st.error(f"Kolom belum ada: {kurang}")
            elif raw[KOLOM_INPUT].isna().any().any():
                st.error("Ada nilai kosong pada kolom input. Lengkapi dulu datanya.")
            else:
                hasil = raw.copy()
                hasil["skor_risiko"] = skor(raw).round(4)
                hasil["ditandai"] = (hasil["skor_risiko"] >= THR).astype(int)
                k1, k2, k3 = st.columns(3)
                k1.metric("Jumlah transaksi", f"{len(hasil):,}")
                k2.metric("Ditandai mencurigakan", f"{int(hasil['ditandai'].sum()):,}")
                k3.metric("Nominal ditandai (ribu Rp)", f"{hasil.loc[hasil['ditandai'] == 1, 'nominal'].sum():,.0f}")
                st.dataframe(hasil.sort_values("skor_risiko", ascending=False), width="stretch", height=380)
                buf = io.StringIO(); hasil.to_csv(buf, index=False)
                st.download_button("⬇️ Unduh hasil (CSV)", buf.getvalue(), "hasil_deteksi_fraud.csv", "text/csv")
        except Exception as e:
            st.error(f"Gagal membaca file: {e}")

# ---------------- Tab 3: EDA ----------------
with tab3:
    st.subheader("Eksplorasi data latih (simulasi)")
    data = muat_data()
    if data is None:
        st.warning("File data/transaksi_simulasi.csv tidak ditemukan.")
    else:
        a, b, c = st.columns(3)
        a.metric("Jumlah transaksi", f"{len(data):,}")
        b.metric("Jumlah fraud", f"{int(data['target'].sum()):,}")
        c.metric("Fraud rate", f"{data['target'].mean():.2%}")
        st.caption("Accuracy menyesatkan di sini: menebak 'normal' semua sudah ±98% akurat. "
                   "Karena itu model dinilai dengan PR-AUC, recall, dan precision.")
        l, r = st.columns(2)
        l.markdown("**Fraud rate per jam**")
        l.bar_chart(data.groupby("jam")["target"].mean())
        data = data.assign(rasio=(data["nominal"] / data["rata2_nominal_nasabah"]))
        data["kelompok_rasio"] = pd.cut(data["rasio"], [0, 0.5, 1, 2, 3, 5, np.inf],
                                        labels=["<0.5×", "0.5–1×", "1–2×", "2–3×", "3–5×", ">5×"])
        r.markdown("**Fraud rate menurut nominal relatif terhadap kebiasaan nasabah**")
        r.bar_chart(data.groupby("kelompok_rasio", observed=True)["target"].mean())
        l2, r2 = st.columns(2)
        l2.markdown("**Fraud rate: transaksi luar negeri vs dalam negeri**")
        l2.bar_chart(data.groupby(data["is_luar_negeri"].map({0: "Dalam negeri", 1: "Luar negeri"}))["target"].mean())
        r2.markdown("**Rata-rata fitur: fraud vs normal**")
        r2.dataframe(data.groupby("target")[KOLOM_INPUT].mean().T.rename(columns={0: "Normal", 1: "Fraud"}).round(2))
        with st.expander("Lihat 100 baris data"):
            st.dataframe(data.drop(columns=["rasio", "kelompok_rasio"]).head(100))

# ---------------- Tab 4: performa ----------------
with tab4:
    st.subheader("Performa model pada data uji")
    t = M["test"]
    cm = np.array(M["confusion_matrix"])
    a, b, c, d = st.columns(4)
    a.metric("Recall", f"{t['recall']:.2f}")
    b.metric("Precision", f"{t['precision']:.2f}")
    c.metric("PR-AUC", f"{t['pr_auc']:.2f}")
    d.metric("ROC-AUC", f"{t['roc_auc']:.2f}")
    st.caption(f"Metrik pada threshold {M['threshold']:.2f} ({M['n_test']:,} transaksi uji). "
               f"Slider di sidebar hanya memengaruhi tab prediksi.")

    st.markdown("**Perbandingan 3 model (threshold 0,5)**")
    st.dataframe(pd.DataFrame(M["perbandingan_model"]).round(3), hide_index=True, width="stretch")

    l, r = st.columns(2)
    with l:
        st.markdown("**Confusion matrix**")
        fig, ax = plt.subplots(figsize=(4, 3.2))
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max()/2 else "black")
        ax.set_xticks([0, 1], ["Pred Normal", "Pred Fraud"]); ax.set_yticks([0, 1], ["Aktual Normal", "Aktual Fraud"])
        st.pyplot(fig)
    with r:
        st.markdown("**Kurva Precision–Recall**")
        fig, ax = plt.subplots(figsize=(4.5, 3.2))
        for nama, k in M["kurva_pr"].items():
            ax.plot(k["recall"], k["precision"], label=nama)
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.legend(fontsize=7)
        st.pyplot(fig)

    l, r = st.columns(2)
    l.markdown("**Fitur paling berpengaruh** (permutation importance)")
    l.bar_chart(pd.Series(M["importance"]))
    r.markdown("**Total biaya pada data uji (ribu Rp)**")
    r.bar_chart(pd.Series(M["biaya"]))
    kb = M["kurva_biaya"]
    st.markdown("**Biaya vs threshold (prediksi out-of-fold data latih)**")
    st.line_chart(pd.DataFrame({"biaya": kb["biaya_oof"]}, index=kb["threshold"]))
    st.caption(f"Asumsi: fraud yang lolos merugikan sebesar nominal transaksi; setiap transaksi yang ditandai "
               f"dikenai biaya review Rp {M['biaya_review']} ribu. Threshold default dipilih pada titik biaya minimum.")
