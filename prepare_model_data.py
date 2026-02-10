"""
prepare_model_data.py
=====================
Script persiapan yang mengunduh dataset CQI dari Kaggle, mengekstrak
metadata preprocessing (kategori unik, parameter scaler, urutan kolom
fitur) dan menyimpannya ke model_metadata.json.

Jalankan script ini SATU KALI sebelum menjalankan app.py.
"""

import json
import os

import kagglehub
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def main():
    # ----------------------------------------------------------------
    # 1. Download dataset CQI dari Kaggle
    # ----------------------------------------------------------------
    print("[1/5] Mengunduh dataset Coffee Quality dari Kaggle...")
    path = kagglehub.dataset_download("volpatto/coffee-quality-database-from-cqi")
    print(f"      Dataset path: {path}")

    # ----------------------------------------------------------------
    # 2. Baca file CSV pertama yang ditemukan
    # ----------------------------------------------------------------
    csv_file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
    df = pd.read_csv(os.path.join(path, csv_file))
    print(f"[2/5] Membaca file: {csv_file}  ({len(df)} baris)")

    # ----------------------------------------------------------------
    # 3. Bersihkan nama kolom (sama persis dengan notebook)
    # ----------------------------------------------------------------
    df.columns = df.columns.str.lower()
    df.columns = df.columns.str.replace(".", "_", regex=False)
    df.columns = df.columns.str.replace(" ", "_")

    # Kolom fitur & target
    features = [c for c in ["variety", "processing_method", "altitude_mean_meters"]
                if c in df.columns]
    targets = [c for c in ["aroma", "flavor", "aftertaste", "acidity",
                            "body", "balance", "overall"]
               if c in df.columns]

    df = df[features + targets].dropna()
    print(f"[3/5] Data setelah drop NA: {len(df)} baris")

    # ----------------------------------------------------------------
    # 4. Ekstrak metadata preprocessing
    # ----------------------------------------------------------------
    # Kategori unik (diurutkan agar konsisten)
    variety_values = sorted(df["variety"].unique().tolist())
    processing_values = sorted(df["processing_method"].unique().tolist())

    # Fit scaler pada altitude_mean_meters
    scaler = StandardScaler()
    scaler.fit(df[["altitude_mean_meters"]])
    altitude_mean = float(scaler.mean_[0])
    altitude_scale = float(scaler.scale_[0])

    # Buat dummy columns (sama persis dengan pd.get_dummies di notebook)
    cat_cols = [c for c in ["variety", "processing_method"] if c in df.columns]
    df_encoded = pd.get_dummies(df[features], columns=cat_cols)

    # Urutan kolom fitur = urutan input model
    feature_columns = df_encoded.columns.tolist()
    print(f"[4/5] Jumlah fitur model: {len(feature_columns)}")

    # ----------------------------------------------------------------
    # 5. Simpan metadata ke JSON
    # ----------------------------------------------------------------
    metadata = {
        "variety_values": variety_values,
        "processing_method_values": processing_values,
        "altitude_scaler": {
            "mean": altitude_mean,
            "scale": altitude_scale,
        },
        "feature_columns": feature_columns,
        "target_columns": targets,
    }

    output_path = os.path.join(os.path.dirname(__file__), "model_metadata.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"[5/5] Metadata disimpan ke: {output_path}")
    print()
    print("===== SELESAI =====")
    print(f"Variety        : {len(variety_values)} kategori")
    print(f"Processing     : {len(processing_values)} kategori")
    print(f"Altitude mean  : {altitude_mean:.4f}")
    print(f"Altitude scale : {altitude_scale:.4f}")
    print(f"Total fitur    : {len(feature_columns)}")


if __name__ == "__main__":
    main()
