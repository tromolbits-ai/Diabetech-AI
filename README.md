# DIABETECH AI — Smarter Diabetes Analysis with Artificial Intelligence

> **Judul Penelitian:** Visualisasi dan Klasifikasi Risiko Diabetes Menggunakan Algoritma Support Vector Machine, Naive Bayes, Decision Tree, dan Random Forest.

## 1. Deskripsi Aplikasi
**DIABETECH AI** adalah platform dashboard Healthcare Analytics interaktif berbasis Artificial Intelligence dan Machine Learning untuk eksplorasi dataset diabetes asli (`data_kel_visdat.csv` sebanyak **3.000 baris** dan **9 kolom**), visualisasi interaktif, evaluasi empat algoritma Machine Learning, prediksi risiko real-time, pembuatan insight penelitian otomatis, dan asisten chatbot berbasis data aktual.

> *Catatan: Aplikasi ini ditujukan untuk kepentingan edukasi dan penelitian akademik mata kuliah Visualisasi Data, bukan sebagai alat diagnosis medis.*

---

## 2. Tujuan Aplikasi
- Memahami karakteristik dan kualitas dataset `data_kel_visdat.csv` (3.000 observasi, 0 missing values, 0 duplikat).
- Menampilkan visualisasi distribusi dan korelasi data kesehatan secara interaktif.
- Membandingkan performa **Support Vector Machine (RBF)**, **Gaussian Naive Bayes**, **Decision Tree**, dan **Random Forest** menggunakan metode validasi seragam bebas kebocoran data (*zero data leakage*).
- Melakukan klasifikasi risiko diabetes secara real-time berdasarkan input 8 parameter kesehatan.
- Menghasilkan laporan analisis otomatis (*AI Insight Generator*) dan menyediakan chatbot (*DIABETECH AI Assistant*) berbasis angka aktual.

---

## 3. Daftar Fitur (11 Menu Lengkap)
1. **Overview Dashboard**: KPI Cards aktual, distribusi Outcome/Glucose/BMI/Age, Box Plot perbandingan per Outcome, ringkasan statistik, dan insight singkat.
2. **Data Exploration**: Pencarian data, filter Outcome/Age/Glucose/BMI, statistik deskriptif, distribusi fitur, reset filter, dan download CSV.
3. **Dataset**: Tabel lengkap 3.000 baris dengan pagination, pencarian kolom, tipe data, nilai unik, missing values per kolom, dan kamus atribut.
4. **Data Visualization**: Outcome Donut/Bar, distribusi 8 fitur (termasuk Insulin, Pregnancies, BloodPressure), Box Plot & Scatter Plot interaktif antarvariabel, dan Correlation Heatmap 9×9.
5. **ML Performance**: Perbandingan metrik Hold-out 80/20 & Stratified 10-Fold CV, Radar Chart, Confusion Matrix, Classification Report, Feature Importance, dan tombol latih ulang.
6. **AI Risk Prediction**: Form input 8 atribut klinis, profil contoh, perbandingan 4 model + probabilitas, visualisasi hasil, penjelasan, disclaimer medis, dan simpan ke database.
7. **AI Insight Generator**: 9 bagian analisis otomatis (Dataset Summary, Outcome, Glucose, BMI, Age, Correlation, ML Insight, Best Model, Research Conclusion) dengan ekspor PDF & CSV.
8. **AI Assistant**: Chatbot interaktif dengan Suggested Questions, riwayat percakapan, dan jawaban terikat data aktual.
9. **Prediction History**: Filter tanggal & hasil, detail prediksi, hapus riwayat, serta ekspor CSV (mendukung SQLite lokal & Supabase PostgreSQL permanen di Cloud).
10. **Reports & Export**: 6 paket laporan (Dataset, Statistical Analysis, Visualization, Machine Learning, Prediction, AI Insight) dalam format **CSV** dan **PDF**.
11. **Settings**: Light/Dark Mode, preferensi jumlah baris tabel & tinggi grafik, status dataset & ML, Refresh Dataset, dan Reset Pengaturan.

---

## 4. Teknologi yang Digunakan
- **Cloud & Dashboard App:** Streamlit, `streamlit-option-menu`, Plotly, Matplotlib, Seaborn
- **Full-Stack SPA & API (Opsional Lokal):** React.js, Vite, Tailwind CSS, Recharts, FastAPI, Uvicorn
- **Data Processing & Machine Learning:** Pandas, NumPy, Scikit-learn (`Pipeline`, `StandardScaler`, `SVC`, `GaussianNB`, `DecisionTreeClassifier`, `RandomForestClassifier`), Joblib
- **Database & Reporting:** SQLite / Supabase REST PostgreSQL, ReportLab (PDF), CSV Export

---

## 5. Struktur Folder

```text
projek_visdat/
├── app.py                        # Entry point utama Streamlit Community Cloud
├── requirements.txt              # Dependensi Python untuk Streamlit Cloud
├── README.md
├── .gitignore
├── .streamlit/
│   ├── config.toml               # Tema Navy Blue & Cyan + konfigurasi UI
│   └── secrets.toml.example      # Contoh konfigurasi Secrets (tanpa kredensial asli)
├── dataset/
│   └── data_kel_visdat.csv       # Dataset asli 3.000 baris × 9 kolom
├── pages/
│   ├── 1_Overview_Dashboard.py
│   ├── 2_Data_Exploration.py
│   ├── 3_Dataset.py
│   ├── 4_Data_Visualization.py
│   ├── 5_ML_Performance.py
│   ├── 6_AI_Risk_Prediction.py
│   ├── 7_AI_Insight_Generator.py
│   ├── 8_AI_Assistant.py
│   ├── 9_Prediction_History.py
│   ├── 10_Reports_Export.py
│   └── 11_Settings.py
├── utils/
│   ├── data_loader.py
│   ├── model_training.py
│   ├── prediction.py
│   ├── visualization.py
│   ├── insight_generator.py
│   ├── chatbot.py
│   ├── database.py
│   ├── reports.py
│   └── ui.py
├── trained_models/               # Pipeline Joblib & evaluation_metadata.json
├── backend/                      # FastAPI REST API
└── frontend/                     # React + Vite SPA Dashboard
```

---

## 6. Cara Memasang Dependensi & Menjalankan Secara Lokal

### Opsi A — Menjalankan Aplikasi Streamlit (Siap Cloud)
```powershell
pip install -r requirements.txt
streamlit run app.py
```

### Opsi B — Menjalankan Versi React + FastAPI
```powershell
# Terminal 1 (Backend FastAPI)
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 (Frontend Vite)
cd frontend
npm.cmd install
npm.cmd run dev
```

---

## 7. Konfigurasi API Key & Database Permanen (Opsional)
Aplikasi berjalan penuh **tanpa** API key berbayar. Jika ingin menambahkan OpenAI/Gemini atau penyimpanan riwayat permanen di Supabase pada Streamlit Community Cloud:
1. Salin `.streamlit/secrets.toml.example` menjadi `.streamlit/secrets.toml` (untuk lokal) atau tempel pada menu **App Settings → Secrets** di Streamlit Cloud.
2. Isi variabel berikut bila diperlukan:
   ```toml
   OPENAI_API_KEY = ""
   SUPABASE_URL = ""
   SUPABASE_KEY = ""
   ```
   *Catatan: Jika `SUPABASE_URL` dan `SUPABASE_KEY` kosong, Prediction History menggunakan SQLite lokal (`backend/database/diabetech.db`), yang bersifat sementara (ephemeral) di container Streamlit Community Cloud.*

---

## 8. Cara Deployment ke Streamlit Community Cloud
1. Pastikan seluruh source code, `app.py`, `requirements.txt`, `.streamlit/config.toml`, `dataset/data_kel_visdat.csv`, `pages/`, `utils/`, dan `trained_models/` sudah di-push ke repository GitHub.
2. Buka **https://share.streamlit.io/** dan login dengan akun GitHub Anda.
3. Klik **Create app** → **Yup, I have an app**.
4. Pilih repository GitHub DIABETECH AI dan branch utama (`main` atau `master`).
5. Isi **Main file path:** `app.py`.
6. Klik **Deploy!** dan tunggu proses instalasi `requirements.txt` selesai.

---

## 9. Link Aplikasi Publik (Streamlit Community Cloud)
- **Status:** Siap untuk dideploy ke GitHub & Streamlit Community Cloud (isi URL publik setelah proses deploy pada https://share.streamlit.io/ selesai).
