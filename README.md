# GTSRB Traffic Sign Vision

Proyek **Ujian Akhir Praktikum (UAP) Pembelajaran Mesin — Universitas Muhammadiyah Malang (UMM)** berupa aplikasi web interaktif berbasis **Streamlit** untuk mengklasifikasikan 43 kelas rambu lalu lintas Jerman (*German Traffic Sign Recognition Benchmark* / GTSRB) menggunakan pendekatan *Transfer Learning* dan *Fine-Tuning*.

---

## a. Deskripsi Proyek

### Latar Belakang
Pengenalan rambu lalu lintas secara otomatis merupakan salah satu komponen penting dalam sistem *Advanced Driver Assistance Systems* (ADAS) dan kendaraan otonom. Kesalahan dalam membaca rambu di jalan raya dapat meningkatkan risiko kecelakaan. Namun, tantangan utama dalam klasifikasi rambu di dunia nyata meliputi variasi pencahayaan, sudut pandang, ukuran objek, hingga gangguan visual (*blur* atau *noise*).

### Tujuan Pengembangan
* Mengimplementasikan dan membandingkan dua arsitektur *Convolutional Neural Network* (CNN) berbasis *Transfer Learning* (**MobileNetV2** dan **ResNet50**) pada dataset **GTSRB (43 kelas)**.
* Mengevaluasi kinerja kedua model menggunakan metrik *Accuracy*, *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*, serta waktu inferensi (*latency*).
* Membangun antarmuka web interaktif (**Streamlit**) yang memungkinkan pengguna mengunggah gambar atau mengambil foto melalui kamera untuk melakukan prediksi dan perbandingan model secara *head-to-head*.

---

## b. Langkah-langkah Instalasi

### 1. Clone Repositori
```bash
git clone https://github.com/najmulakhyar/uap_traffic_sign.git
cd uap_traffic_sign
```

### 2. Buat & Aktifkan Virtual Environment (Opsional namun Disarankan)
```bash
python -m venv venv
# Windows (PowerShell):
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate
```

### 3. Instal Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Web
```bash
python -m streamlit run app.py
```
Setelah berjalan, buka tautan lokal yang muncul di terminal (biasanya `http://localhost:8501`).

### Struktur Direktori Proyek
```text
uap/
├── app.py                     # Aplikasi web Streamlit utama
├── requirements.txt           # Daftar dependensi Python
├── .gitignore                 # Mengecualikan file dataset besar & cache
├── README.md                  # Dokumentasi proyek
├── models/
│   ├── mobilenetv2.keras      # Model MobileNetV2 (Fine-Tuned, format Keras 3)
│   ├── resnet50.keras         # Model ResNet50 (Fine-Tuned, format Keras 3)
│   └── class_names.json       # Mapping 43 indeks output ke nama kelas GTSRB
└── outputs/
    ├── model_comparison.csv   # Tabel ringkasan metrik evaluasi
    ├── model_comparison.png   # Grafik perbandingan kinerja model
    ├── history_mobilenetv2.png
    ├── history_resnet50.png
    ├── cm_mobilenetv2.png     # Confusion Matrix MobileNetV2
    ├── cm_resnet50.png        # Confusion Matrix ResNet50
    ├── classification_report_mobilenetv2.txt
    └── classification_report_resnet50.txt
```

---

## c. Deskripsi Model

Kedua model dilatih selama **15 epoch** menggunakan dataset **GTSRB** (`39.209` gambar latih, dibagi menjadi `31.368` data *training* dan `7.841` data *validation*) dengan ukuran input **`64 × 64 × 3` (RGB)**, lapisan *data augmentation* internal, serta *preprocessing* bawaan masing-masing arsitektur (`preprocess_input` tertanam langsung di dalam model dan disimpan dalam format native **`.keras`**).

1. **MobileNetV2 (Fine-Tuned)**
   * **Arsitektur:** Menggunakan *depthwise separable convolutions* dan *inverted residual blocks* sehingga sangat ringan dan efisien untuk perangkat dengan keterbatasan komputasi (*edge devices*).
   * **Jumlah Parameter:** `2.427.499` parameter (`1.695.915` *trainable*, `731.584` *non-trainable*).
   * **Analisis Kinerja:** Mencapai akurasi validasi **94.53%** dengan waktu pelatihan yang jauh lebih cepat per epoch (`~27–35 detik/epoch` di CPU). Cocok untuk skenario yang memprioritaskan efisiensi dan ukuran file kecil (`~9.26 MB`).

2. **ResNet50 (Fine-Tuned)**
   * **Arsitektur:** Jaringan residual 50 lapis dengan *skip connections* yang mengatasi masalah *vanishing gradient* dan mampu mengekstraksi fitur visual yang lebih dalam serta kompleks.
   * **Jumlah Parameter:** `23.855.531` parameter (`14.717.995` *trainable*, `9.137.536` *non-trainable*).
   * **Analisis Kinerja:** Mencapai akurasi validasi **97.70%** (unggul **+3.17%** dibanding MobileNetV2), namun membutuhkan beban komputasi dan ukuran file yang lebih besar (`~91.00 MB`).

---

## d. Hasil dan Analisis

### Tabel Perbandingan Metrik Evaluasi (Validation Set — 7.841 Sampel)

| Model | Accuracy | Precision | Recall | F1-Score | Total Parameter |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MobileNetV2 (Fine-Tuned)** | `94.53%` | `94.78%` | `94.53%` | `94.53%` | `2,427,499` |
| **ResNet50 (Fine-Tuned)** | **`97.70%`** | **`97.79%`** | **`97.70%`** | **`97.71%`** | `23,855,531` |

### Visualisasi Evaluasi
* **Perbandingan Metrik:**
  ![Model Comparison](outputs/model_comparison.png)
* **Kurva Training (Accuracy & Loss):**
  | MobileNetV2 | ResNet50 |
  | :---: | :---: |
  | ![History MobileNetV2](outputs/history_mobilenetv2.png) | ![History ResNet50](outputs/history_resnet50.png) |
* **Confusion Matrix (43 Kelas):**
  | MobileNetV2 | ResNet50 |
  | :---: | :---: |
  | ![CM MobileNetV2](outputs/cm_mobilenetv2.png) | ![CM ResNet50](outputs/cm_resnet50.png) |

### Catatan Analisis (Domain Gap)
Model dilatih menggunakan foto asli rambu lalu lintas Jerman di dunia nyata (GTSRB). Oleh karena itu, pengujian menggunakan gambar foto asli (`gtsrb_data/Test/`) menghasilkan prediksi yang sangat akurat sesuai metrik evaluasi di atas. Sebaliknya, pada gambar ikon/vektor digital berlatar putih polos dengan kontras sangat tajam, dapat terjadi *domain gap* yang membuat model terlalu percaya diri (*overconfident*) pada kelas yang salah.

---

## e. Tautan Demo Langsung

* **Live Web App (Streamlit Community Cloud):** `[Masukkan URL Streamlit Cloud kamu di sini setelah deploy]`
* **Repositori GitHub:** `[Masukkan URL repositori GitHub kamu di sini]`