import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _is_writable_dir(path: Path) -> bool:
    """Mengecek apakah direktori bisa ditulis (untuk mendeteksi lingkungan serverless read-only seperti Vercel/Lambda)."""
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        return False
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


_IS_LOCAL_WRITABLE = _is_writable_dir(BASE_DIR / "data")
_RUNTIME_BASE = BASE_DIR if _IS_LOCAL_WRITABLE else Path("/tmp/dashboard_gempa_mvc")


class Config:
    """Konfigurasi terpusat aplikasi Dashboard Gempa (MVC)."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-key-ubah-di-produksi")

    # Direktori bawaan proyek (read-only di Vercel/Lambda)
    BUNDLED_DATA_DIR = BASE_DIR / "data"
    BUNDLED_TEMPLATE_DIR = BASE_DIR / "storage" / "templates_excel"

    # Direktori aktif yang selalu writable (folder proyek di lokal, /tmp di serverless)
    IS_READONLY_FS = not _IS_LOCAL_WRITABLE
    DATA_DIR = _RUNTIME_BASE / "data"
    STORAGE_DIR = _RUNTIME_BASE / "storage"

    RAW_DATASET_FILENAME = "global_earthquakes_seismic.csv"
    CLEAN_DATASET_FILENAME = "global_earthquakes_seismic_clean.csv"
    READY_DATASET_FILENAME = "global_earthquakes_seismic_ready.csv"
    RAW_DATASET_PATH = DATA_DIR / RAW_DATASET_FILENAME
    CLEAN_DATASET_PATH = DATA_DIR / CLEAN_DATASET_FILENAME
    READY_DATASET_PATH = DATA_DIR / READY_DATASET_FILENAME

    TEMPLATE_DIR = STORAGE_DIR / "templates_excel"
    TEMPLATE_META_PATH = TEMPLATE_DIR / "template_meta.json"
    FEATURE_SELECTION_META_PATH = STORAGE_DIR / "feature_selection_meta.json"

    # Direktori penyimpanan hasil split & evaluasi model clustering
    MODELING_DIR = STORAGE_DIR / "modeling"
    MODELING_SOURCE_PATH = MODELING_DIR / "source_dataset.csv"
    TRAIN_DATA_PATH = MODELING_DIR / "train_data.csv"
    TEST_DATA_PATH = MODELING_DIR / "test_data.csv"
    SPLIT_META_PATH = MODELING_DIR / "split_meta.json"
    MODEL_RESULTS_PATH = MODELING_DIR / "model_results.json"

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
            "label": "Penyusunan Model",
            "endpoint": "modeling.index",
            "icon": "cpu",
            "section": "Modeling",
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
        """Memastikan folder writable siap dan menyalin dataset bawaan ke /tmp jika di serverless."""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        cls.TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODELING_DIR.mkdir(parents=True, exist_ok=True)

        # Jika berjalan di read-only filesystem (mis. Vercel /var/task), salin file awal ke /tmp
        if cls.IS_READONLY_FS:
            if cls.BUNDLED_DATA_DIR.exists():
                for src in cls.BUNDLED_DATA_DIR.glob("*.csv"):
                    dst = cls.DATA_DIR / src.name
                    if not dst.exists():
                        shutil.copy2(src, dst)
            if cls.BUNDLED_TEMPLATE_DIR.exists():
                for src in cls.BUNDLED_TEMPLATE_DIR.iterdir():
                    if src.is_file() and src.name != ".gitkeep":
                        dst = cls.TEMPLATE_DIR / src.name
                        if not dst.exists():
                            shutil.copy2(src, dst)
