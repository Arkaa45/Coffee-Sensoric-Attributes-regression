# ☕ Coffee Quality Predictor

Aplikasi web Flask untuk memprediksi atribut sensorik kopi menggunakan model **Jaringan Saraf Tiruan (MLP Neural Network)** yang sudah di-training dengan dataset [CQI Coffee Quality](https://www.kaggle.com/datasets/volpatto/coffee-quality-database-from-cqi).

## Fitur

- Prediksi 7 atribut sensorik kopi: **Aroma, Flavor, Aftertaste, Acidity, Body, Balance, Overall**
- Input: Varietas kopi, Ketinggian (altitude), Metode pengolahan
- Preprocessing otomatis (one-hot encoding + normalisasi) sesuai training
- Tampilan web modern dengan visualisasi skor

## Struktur Proyek

```
Cofee Regression/
├── app.py                      # Aplikasi Flask (backend)
├── prepare_model_data.py       # Script persiapan metadata preprocessing
├── coffee_model_fixed.h5       # Model MLP hasil training
├── model_metadata.json         # Metadata preprocessing (di-generate)
├── templates/
│   └── index.html              # Template halaman web (Jinja2)
├── static/
│   └── style.css               # Styling CSS
├── requirements.txt            # Dependensi Python
└── README.md                   # Dokumentasi ini
```

## Cara Menjalankan

### 1. Instal dependensi

```bash
pip install -r requirements.txt
```

### 2. Generate metadata preprocessing

Script ini mengunduh dataset CQI dari Kaggle, mengekstrak informasi preprocessing (kategori unik, parameter scaler, urutan kolom fitur), dan menyimpannya ke `model_metadata.json`.

```bash
python prepare_model_data.py
```

> **Catatan:** Anda memerlukan akun Kaggle dan konfigurasi `kagglehub` agar bisa mengunduh dataset. Pastikan `model_metadata.json` sudah ter-generate sebelum melanjutkan.

### 3. Jalankan aplikasi Flask

```bash
python app.py
```

### 4. Buka di browser

Buka [http://127.0.0.1:5000](http://127.0.0.1:5000) di browser Anda.

## Penjelasan Kode

| File | Deskripsi |
|------|-----------|
| `prepare_model_data.py` | Mengunduh dataset CQI, membersihkan nama kolom, mengekstrak kategori unik varietas & metode pengolahan, menghitung parameter StandardScaler untuk altitude, dan menyimpan semua metadata ke JSON. |
| `app.py` | Memuat model `.h5` dan metadata saat startup. Route `/` menampilkan form input. Route `/predict` memproses input (one-hot encoding + normalisasi), menjalankan prediksi model, dan menampilkan hasil. |
| `templates/index.html` | Template Jinja2 dengan form dropdown (varietas, metode pengolahan), input angka (altitude), dan tampilan hasil prediksi berupa kartu skor dengan bar visualisasi. |
| `static/style.css` | Desain bertema kopi dengan palet warna hangat, efek glassmorphism, dan tata letak responsif. |

## Alur Prediksi

```
Input User (Variety, Altitude, Processing Method)
      │
      ▼
┌─────────────────────────────────┐
│ Preprocessing                   │
│ • One-hot encode variety        │
│ • One-hot encode processing     │
│ • Normalize altitude (z-score)  │
└─────────────────────────────────┘
      │
      ▼
┌─────────────────────────────────┐
│ Model MLP (coffee_model_fixed)  │
│ Dense(32, relu)                 │
│ Dense(16, relu)                 │
│ Dense(7, linear)                │
└─────────────────────────────────┘
      │
      ▼
Output: Aroma, Flavor, Aftertaste,
        Acidity, Body, Balance, Overall
```
