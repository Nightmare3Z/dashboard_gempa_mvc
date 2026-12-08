# Seismic Data Portal (Full Python — MVC Architecture)

Aplikasi web berbasis **Python (Flask)** dengan pola arsitektur **MVC (Model-View-Controller)** untuk menampilkan, mengelola, dan membersihkan dataset gempa bumi sesuai alur `cleaning.py`.

## Struktur Proyek (MVC)

```text
dashboard_gempa_mvc/
├── app.py                        # Entry point (Application Factory)
├── config.py                     # Konfigurasi path, pagination, & daftar menu navigasi
├── requirements.txt              # Dependensi Python
├── models/                       # MODEL: logika data, cleaning, & storage
│   ├── cleaning_model.py         # Implementasi pipeline cleaning.py
│   ├── dataset_model.py          # Baca/tulis CSV, pagination, search, & append baris
│   └── template_model.py         # Manajemen upload/download template Excel
├── controllers/                  # CONTROLLER: routing & koordinasi request (Flask Blueprints)
│   ├── main_controller.py        # Dashboard utama
│   ├── dataset_controller.py     # Tabel pagination (raw & clean), unduh CSV, tambah baris manual
│   ├── upload_controller.py      # Upload dataset mentah (Replace/Append) & download template
│   └── admin_controller.py       # Admin upload/hapus template Excel & re-clean dataset
├── views/                        # VIEW: template HTML (Jinja2)
│   ├── layouts/base.html         # Layout utama + sidebar navigasi modular
│   ├── dashboard.html
│   ├── datasets/table.html
│   ├── datasets/add_row.html
│   ├── upload/index.html
│   └── admin/template.html
├── static/css/style.css          # Styling responsif (tanpa ketergantungan CDN)
├── data/                         # Letakkan global_earthquakes_seismic.csv & _clean.csv di sini
└── storage/templates_excel/      # Penyimpanan template Excel yang diupload Admin
```

## Cara Menjalankan

1. Masuk ke folder proyek dan buat virtual environment (opsional tapi disarankan):
   ```bash
   python -m venv venv
   venv\Scripts\activate      # Windows
   # source venv/bin/activate # Linux/macOS
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. (Opsional) Salin file `global_earthquakes_seismic.csv` (dan `global_earthquakes_seismic_clean.csv` jika sudah ada) ke folder `data/`.
4. Jalankan server:
   ```bash
   python app.py
   ```
5. Buka browser ke `http://127.0.0.1:5000`.

## Fitur Utama

- **Tabel Pagination 2 Dataset**: Menampilkan `global_earthquakes_seismic.csv` dan `global_earthquakes_seismic_clean.csv` lengkap dengan pencarian lintas kolom, pilihan jumlah baris per halaman (`10, 25, 50, 100`), dan tombol unduh CSV.
- **Upload Dataset Mentah + Auto Cleaning**: Mendukung `.csv`, `.xlsx`, dan `.xls` lalu otomatis menjalankan pipeline `cleaning.py` (konversi `time` ms ke datetime, ordinal encoding, one-hot encoding, analisis outlier IQR, reduksi kolom, dan Quality Report).
- **Logika Append (Tambah Baris)**:
  - **Bulk Append**: Upload file baru dengan mode *Append* (dengan opsi lewati duplikat berdasarkan `id`/baris), lalu otomatis re-clean keseluruhan dataset agar encoding one-hot tetap konsisten.
  - **Manual Append**: Tambah 1 baris data baru melalui menu **Tambah Baris**.
- **Template Excel (Admin Upload & User Download)**:
  - Admin mengupload file `.xlsx`/`.xls` di menu **Admin Template** (`/admin/template`).
  - User mengunduh template tersebut di menu **Upload & Cleaning** (`/upload/download-template`).

## Cara Menambah Halaman / Fitur Baru (Fleksibilitas)

Karena website ini belum final, arsitektur sudah disiapkan agar mudah dikembangkan:
1. Buat file controller baru di `controllers/` (misalnya `visualization_controller.py`) dengan `Blueprint`.
2. Daftarkan Blueprint tersebut di `controllers/__init__.py`.
3. Tambahkan 1 entri menu di `Config.NAV_ITEMS` pada `config.py` — sidebar akan otomatis menampilkan navigasi baru.
4. Buat tampilan HTML di `views/` dengan mewarisi `{% extends "layouts/base.html" %}`.
