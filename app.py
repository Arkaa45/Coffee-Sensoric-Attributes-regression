"""
app.py
======
Aplikasi Flask untuk memprediksi atribut sensorik kopi menggunakan
model JST (MLP) yang sudah di-training sebelumnya.

Alur kerja:
1. Saat startup, load model (.h5) dan metadata preprocessing (.json).
2. User mengisi form (variety, altitude, processing method).
3. Input di-preprocess (one-hot encoding + normalisasi altitude).
4. Model memprediksi 6 atribut sensorik.
5. Hasil ditampilkan di halaman web.
"""

import json
import os

import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

# ---------------------------------------------------------------
# Konfigurasi path
# ---------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "coffee_model_fixed.h5")
METADATA_PATH = os.path.join(BASE_DIR, "model_metadata.json")

# ---------------------------------------------------------------
# Inisialisasi Flask
# ---------------------------------------------------------------
app = Flask(__name__)

# ---------------------------------------------------------------
# Load model dan metadata saat startup
# ---------------------------------------------------------------
print("[INFO] Memuat model dan metadata...")

# Load metadata preprocessing
with open(METADATA_PATH, "r", encoding="utf-8") as f:
    metadata = json.load(f)

VARIETY_VALUES = metadata["variety_values"]
PROCESSING_VALUES = metadata["processing_method_values"]
ALTITUDE_MEAN = metadata["altitude_scaler"]["mean"]
ALTITUDE_SCALE = metadata["altitude_scaler"]["scale"]
FEATURE_COLUMNS = metadata["feature_columns"]
TARGET_COLUMNS = metadata["target_columns"]

num_features = len(FEATURE_COLUMNS)
num_targets = len(TARGET_COLUMNS)

# Load model .h5 — gunakan compile=False agar tidak perlu
# meng-compile ulang optimizer (kita hanya butuh inferensi).
model = load_model(MODEL_PATH, compile=False)

print(f"[INFO] Model berhasil dimuat. Input shape: {model.input_shape}")
print(f"[INFO] Jumlah fitur: {num_features}")
print(f"[INFO] Target: {TARGET_COLUMNS}")


def preprocess_input(variety: str, altitude: float, processing_method: str) -> np.ndarray:
    """
    Mengubah input user menjadi feature vector yang sesuai
    dengan format training model.

    Langkah:
    1. Buat array nol sepanjang jumlah fitur.
    2. Set nilai altitude yang sudah dinormalisasi.
    3. Set kolom one-hot encoding yang sesuai menjadi 1.
    """
    # Inisialisasi vektor fitur dengan nol
    feature_vector = np.zeros(len(FEATURE_COLUMNS), dtype=np.float32)

    # --- Normalisasi altitude ---
    # Rumus StandardScaler: z = (x - mean) / scale
    if "altitude_mean_meters" in FEATURE_COLUMNS:
        idx = FEATURE_COLUMNS.index("altitude_mean_meters")
        feature_vector[idx] = (altitude - ALTITUDE_MEAN) / ALTITUDE_SCALE

    # --- One-hot encoding variety ---
    variety_col = f"variety_{variety}"
    if variety_col in FEATURE_COLUMNS:
        idx = FEATURE_COLUMNS.index(variety_col)
        feature_vector[idx] = 1.0

    # --- One-hot encoding processing method ---
    processing_col = f"processing_method_{processing_method}"
    if processing_col in FEATURE_COLUMNS:
        idx = FEATURE_COLUMNS.index(processing_col)
        feature_vector[idx] = 1.0

    return feature_vector.reshape(1, -1)


# ---------------------------------------------------------------
# Routes
# ---------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    """Halaman utama dengan form input."""
    return render_template(
        "index.html",
        varieties=VARIETY_VALUES,
        processing_methods=PROCESSING_VALUES,
        predictions=None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Menerima input form, melakukan prediksi, dan menampilkan hasil."""
    # Ambil data dari form
    variety = request.form.get("variety", "")
    altitude = float(request.form.get("altitude", 0))
    processing_method = request.form.get("processing_method", "")

    # Preprocess input
    X = preprocess_input(variety, altitude, processing_method)

    # Prediksi menggunakan model
    y_pred = model.predict(X, verbose=0)[0]

    # Buat dictionary hasil prediksi
    predictions = {}
    for i, target in enumerate(TARGET_COLUMNS):
        # Bulatkan ke 2 desimal
        predictions[target] = round(float(y_pred[i]), 2)

    return render_template(
        "index.html",
        varieties=VARIETY_VALUES,
        processing_methods=PROCESSING_VALUES,
        predictions=predictions,
        selected_variety=variety,
        selected_altitude=altitude,
        selected_processing=processing_method,
    )


# ---------------------------------------------------------------
# Jalankan server
# ---------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
