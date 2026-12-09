import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Konfigurasi terpusat aplikasi Dashboard Gempa (MVC)."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-ubah-di-produksi")

    # Direktori penyimpanan dataset & template Excel
    DATA_DIR = BASE_DIR / "data"
    RAW_DATASET_FILENAME = "global_earthquakes_seismic.csv"
    CLEAN_DATASET_FILENAME = "global_earthquakes_seismic_clean.csv"
    READY_DATASET_FILENAME = "global_earthquakes_seismic_ready.csv"
    RAW_DATASET_PATH = DATA_DIR / RAW_DATASET_FILENAME
    CLEAN_DATASET_PATH = DATA_DIR / CLEAN_DATASET_FILENAME
    READY_DATASET_PATH = DATA_DIR / READY_DATASET_FILENAME

    TEMPLATE_DIR = BASE_DIR / "storage" / "templates_excel"
    TEMPLATE_META_PATH = TEMPLATE_DIR / "template_meta.json"
    FEATURE_SELECTION_META_PATH = BASE_DIR / "storage" / "feature_selection_meta.json"

    # Batas ukuran upload (50 MB)
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024

    # Ekstensi file yang diizinkan
    ALLOWED_DATASET_EXTENSIONS = {".csv", ".xlsx", ".xls"}
    ALLOWED_TEMPLATE_EXTENSIONS = {".xlsx", ".xls"}

    # Pengaturan pagination default
    DEFAULT_PER_PAGE = 25
    PER_PAGE_OPTIONS = [10, 25, 50, 100]

    # Metadata Overview Data untuk ditampilkan di Dashboard
    DATASET_OVERVIEW = {
        "nama_dataset": "Global Earthquakes Telemetry - 10,000 Events",
        "sumber_label": "Kaggle",
        "sumber_url": "https://www.kaggle.com/datasets/luthfimuthathohirin/global-earthquakes-seismic-telemetry",
        "periode_data": "30 July 2025 sampai 13 October 2026",
        "tanggal_akses": "15 Oktober 2026",
        "ketentuan_penggunaan": "CC0 Public Domain",
    }

    # Navigasi terpusat agar mudah ditambah halaman baru di masa depan
    NAV_ITEMS = [
        {
            "label": "Dashboard",
            "endpoint": "main.dashboard",
            "icon": "home",
            "section": "Utama",
        },
        {
            "label": "Dataset Mentah",
            "endpoint": "dataset.view_raw",
            "icon": "table",
            "section": "Dataset",
        },
        {
            "label": "Dataset Bersih",
            "endpoint": "dataset.view_clean",
            "icon": "check-table",
            "section": "Dataset",
        },
        {
            "label": "Visualisasi Grafik",
            "endpoint": "visualization.index",
            "icon": "chart",
            "section": "Analisis",
        },
        {
            "label": "Feature Selection",
            "endpoint": "feature_selection.index",
            "icon": "sliders",
            "section": "Analisis",
        },
        {
            "label": "Tambah Baris",
            "endpoint": "dataset.add_row_form",
            "icon": "plus",
            "section": "Kelola Data",
        },
        {
            "label": "Upload & Cleaning",
            "endpoint": "upload.index",
            "icon": "upload",
            "section": "Kelola Data",
        },
        {
            "label": "Admin Template",
            "endpoint": "admin.template_page",
            "icon": "settings",
            "section": "Admin",
        },
    ]

    @classmethod
    def ensure_directories(cls):
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
