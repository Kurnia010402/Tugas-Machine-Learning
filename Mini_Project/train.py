"""Training model deteksi fraud. Jalankan:  python train.py
Menghasilkan model/model_fraud.pkl, model/metrics.json, data/*.csv"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_utils import FITUR, KOLOM_INPUT, build_features, generate_data

BIAYA_REVIEW = 15  # ribu Rp per transaksi yang ditandai


def biaya_total(pred, y, nominal):
    lolos = ((pred == 0) & (y == 1)) * nominal
    return float(lolos.sum() + (pred == 1).sum() * BIAYA_REVIEW)


def main(model_path="model/model_fraud.pkl", metrics_path="model/metrics.json", simpan_data=True):
    df = generate_data()
    X, y = build_features(df), df["target"]
    idx_tr, idx_te = train_test_split(df.index, test_size=0.2, stratify=y, random_state=42)
    X_train, X_test, y_train, y_test = X.loc[idx_tr], X.loc[idx_te], y.loc[idx_tr], y.loc[idx_te]

    configs = {
        "Random Forest": (RandomForestClassifier(class_weight="balanced_subsample", random_state=42, n_jobs=-1),
            {"n_estimators": [100, 300], "max_depth": [5, 10, None], "min_samples_leaf": [1, 5]}),
        "Gradient Boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
            {"max_iter": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [3, None]}),
        "Logistic Regression": (Pipeline([("scaler", StandardScaler()),
                                          ("lr", LogisticRegression(class_weight="balanced", max_iter=1000))]),
            {"lr__C": [0.01, 0.1, 1, 10]}),
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    terbaik, rekap, kurva = {}, [], {}
    for nama, (model, params) in configs.items():
        s = RandomizedSearchCV(model, params, n_iter=4, cv=skf, scoring="average_precision", random_state=42)
        s.fit(X_train, y_train)
        terbaik[nama] = s.best_estimator_
        proba = s.best_estimator_.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        rekap.append({"Model": nama, "PR-AUC CV": s.best_score_,
                      "PR-AUC Test": average_precision_score(y_test, proba),
                      "ROC-AUC Test": roc_auc_score(y_test, proba),
                      "Precision": precision_score(y_test, pred, zero_division=0),
                      "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred)})
        p, r, _ = precision_recall_curve(y_test, proba)
        langkah = max(1, len(p)//150)
        kurva[nama] = {"precision": p[::langkah].round(4).tolist(), "recall": r[::langkah].round(4).tolist()}
        print(f"{nama}: PR-AUC CV={s.best_score_:.3f}")

    rekap = sorted(rekap, key=lambda d: d["PR-AUC CV"], reverse=True)
    nama_terpilih = rekap[0]["Model"]
    model = terbaik[nama_terpilih]

    # Threshold: minimalkan total biaya pada prediksi out-of-fold (data latih saja)
    oof = cross_val_predict(model, X_train, y_train, cv=skf, method="predict_proba")[:, 1]
    nominal_tr = df.loc[X_train.index, "nominal"]
    kandidat = np.round(np.linspace(0.05, 0.95, 91), 2)
    biaya_oof = [biaya_total((oof >= t).astype(int), y_train, nominal_tr) for t in kandidat]
    threshold = float(kandidat[int(np.argmin(biaya_oof))])

    proba_te = model.predict_proba(X_test)[:, 1]
    pred_te = (proba_te >= threshold).astype(int)
    nominal_te = df.loc[X_test.index, "nominal"]
    cm = confusion_matrix(y_test, pred_te)
    pi = permutation_importance(model, X_test, y_test, scoring="average_precision", n_repeats=10, random_state=42)

    metrics = {
        "nama_model": nama_terpilih, "threshold": threshold, "biaya_review": BIAYA_REVIEW,
        "n_data": int(len(df)), "n_fraud": int(y.sum()), "n_test": int(len(y_test)),
        "perbandingan_model": rekap, "kurva_pr": kurva,
        "test": {"precision": float(precision_score(y_test, pred_te, zero_division=0)),
                 "recall": float(recall_score(y_test, pred_te)), "f1": float(f1_score(y_test, pred_te)),
                 "pr_auc": float(average_precision_score(y_test, proba_te)),
                 "roc_auc": float(roc_auc_score(y_test, proba_te))},
        "confusion_matrix": cm.tolist(),
        "biaya": {"Tanpa model": biaya_total(np.zeros(len(y_test), dtype=int), y_test, nominal_te),
                  "Threshold 0.5": biaya_total((proba_te >= 0.5).astype(int), y_test, nominal_te),
                  f"Threshold {threshold:.2f} (optimal biaya)": biaya_total(pred_te, y_test, nominal_te)},
        "importance": dict(sorted(zip(FITUR, pi.importances_mean.round(4).tolist()), key=lambda t: -t[1])),
        "kurva_biaya": {"threshold": kandidat.tolist(), "biaya_oof": [round(b, 1) for b in biaya_oof]},
    }
    joblib.dump({"model": model, "threshold": threshold, "fitur": FITUR, "nama_model": nama_terpilih}, model_path)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=1)
    if simpan_data:
        df.to_csv("data/transaksi_simulasi.csv", index=False)
        df[KOLOM_INPUT].sample(200, random_state=1).to_csv("data/contoh_batch.csv", index=False)
    print(f"Model: {nama_terpilih} | threshold={threshold:.2f} | test={metrics['test']}")
    return metrics


if __name__ == "__main__":
    main()
