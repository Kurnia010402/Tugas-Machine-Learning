"""Fungsi bersama untuk training dan aplikasi (data simulasi + feature engineering)."""
import numpy as np
import pandas as pd

FITUR = ["log_nominal", "rasio_nominal", "malam", "jarak_dari_rumah_km",
         "jumlah_txn_24jam", "is_online", "is_luar_negeri", "usia_akun_hari"]

KOLOM_INPUT = ["nominal", "rata2_nominal_nasabah", "jam", "jarak_dari_rumah_km",
               "jumlah_txn_24jam", "is_online", "is_luar_negeri", "usia_akun_hari"]


def generate_data(n=20000, seed=42):
    """Bangkitkan data transaksi simulasi (fraud ±2%). Nominal dalam ribu Rp."""
    rng = np.random.default_rng(seed)
    rata2 = rng.lognormal(np.log(150), 0.5, n)
    nominal = rata2 * rng.lognormal(0, 0.7, n)
    df = pd.DataFrame({
        "nominal": nominal.round(2),
        "rata2_nominal_nasabah": rata2.round(2),
        "jam": rng.integers(0, 24, n),
        "jarak_dari_rumah_km": rng.exponential(15, n).round(2),
        "jumlah_txn_24jam": rng.poisson(2, n) + 1,
        "is_online": rng.binomial(1, 0.4, n),
        "is_luar_negeri": rng.binomial(1, 0.05, n),
        "usia_akun_hari": np.clip(rng.exponential(900, n), 1, None).round(0),
    })
    rasio = df["nominal"] / df["rata2_nominal_nasabah"]
    z = (-9.2 + 2.2*np.log(rasio) + 2.0*(df["jam"] <= 5)
         + 1.0*np.log1p(df["jarak_dari_rumah_km"]) + 0.8*(df["jumlah_txn_24jam"] - 2)
         + 1.8*df["is_online"] + 3.5*df["is_luar_negeri"]
         - 0.8*np.log1p(df["usia_akun_hari"]/30) + rng.normal(0, 0.5, n))
    df["target"] = rng.binomial(1, 1/(1 + np.exp(-z)))
    return df


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Ubah kolom input mentah menjadi fitur model (urutan sama dengan FITUR)."""
    out = pd.DataFrame(index=raw.index)
    out["log_nominal"] = np.log1p(raw["nominal"])
    out["rasio_nominal"] = raw["nominal"] / raw["rata2_nominal_nasabah"]
    out["malam"] = (raw["jam"] <= 5).astype(int)
    out["jarak_dari_rumah_km"] = raw["jarak_dari_rumah_km"]
    out["jumlah_txn_24jam"] = raw["jumlah_txn_24jam"]
    out["is_online"] = raw["is_online"].astype(int)
    out["is_luar_negeri"] = raw["is_luar_negeri"].astype(int)
    out["usia_akun_hari"] = raw["usia_akun_hari"]
    return out[FITUR]


def alasan_risiko(row: pd.Series) -> list:
    """Penjelasan sederhana (rule-based) faktor yang mendorong risiko."""
    a = []
    if row["nominal"] / row["rata2_nominal_nasabah"] >= 3:
        a.append(f"Nominal {row['nominal']/row['rata2_nominal_nasabah']:.1f}× lebih besar dari kebiasaan nasabah")
    if row["jam"] <= 5:
        a.append("Transaksi dini hari (00–05)")
    if row["is_luar_negeri"]:
        a.append("Transaksi luar negeri")
    if row["jumlah_txn_24jam"] >= 6:
        a.append(f"{int(row['jumlah_txn_24jam'])} transaksi dalam 24 jam (frekuensi tinggi)")
    if row["jarak_dari_rumah_km"] >= 60:
        a.append(f"Jarak {row['jarak_dari_rumah_km']:.0f} km dari lokasi rumah")
    if row["usia_akun_hari"] <= 60:
        a.append(f"Akun baru ({int(row['usia_akun_hari'])} hari)")
    if row["is_online"]:
        a.append("Transaksi online")
    return a
