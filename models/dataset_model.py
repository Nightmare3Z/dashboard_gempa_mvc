import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from config import Config
from models.cleaning_model import CleaningModel


class DatasetModel:
    """Model untuk manajemen file dataset mentah & bersih, pagination, serta append baris."""

    @staticmethod
    def get_dataset_path(dataset_type: str) -> Path:
        if dataset_type == "raw":
            return Config.RAW_DATASET_PATH
        if dataset_type == "clean":
            return Config.CLEAN_DATASET_PATH
        raise ValueError(f"Tipe dataset tidak dikenal: {dataset_type}")

    @classmethod
    def get_summary(cls, dataset_type: str) -> Dict[str, Any]:
        """Mengambil ringkasan metadata dataset (jumlah baris, kolom, ukuran file)."""
        path = cls.get_dataset_path(dataset_type)
        if not path.exists():
            return {
                "exists": False,
                "filename": path.name,
                "rows": 0,
                "cols": 0,
                "columns": [],
                "size_kb": 0.0,
            }

        df = pd.read_csv(path)
        size_kb = round(path.stat().st_size / 1024, 2)
        return {
            "exists": True,
            "filename": path.name,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "columns": list(df.columns),
            "size_kb": size_kb,
        }

    @classmethod
    def get_paginated_data(
        cls,
        dataset_type: str,
        page: int = 1,
        per_page: int = Config.DEFAULT_PER_PAGE,
        search: str = "",
    ) -> Dict[str, Any]:
        """Membaca dataset dan mengembalikan potongan data sesuai halaman & pencarian."""
        path = cls.get_dataset_path(dataset_type)
        if not path.exists():
            return {
                "exists": False,
                "filename": path.name,
                "columns": [],
                "rows": [],
                "total_rows": 0,
                "filtered_rows": 0,
                "page": 1,
                "per_page": per_page,
                "total_pages": 1,
                "start_index": 0,
                "end_index": 0,
                "search": search,
            }

        df = pd.read_csv(path)
        total_rows = int(len(df))

        # Filter pencarian global lintas kolom jika diisi
        query = (search or "").strip()
        if query:
            mask = (
                df.astype(str)
                .apply(lambda col: col.str.contains(query, case=False, na=False))
                .any(axis=1)
            )
            df = df[mask]

        filtered_rows = int(len(df))
        per_page = per_page if per_page in Config.PER_PAGE_OPTIONS else Config.DEFAULT_PER_PAGE
        total_pages = max(1, math.ceil(filtered_rows / per_page))
        page = max(1, min(page, total_pages))

        start = (page - 1) * per_page
        end = start + per_page
        page_df = df.iloc[start:end].fillna("")

        return {
            "exists": True,
            "filename": path.name,
            "columns": list(df.columns),
            "rows": page_df.to_dict(orient="records"),
            "total_rows": total_rows,
            "filtered_rows": filtered_rows,
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "start_index": start + 1 if filtered_rows > 0 else 0,
            "end_index": min(end, filtered_rows),
            "search": query,
        }

    @staticmethod
    def read_uploaded_file(file_storage) -> pd.DataFrame:
        """Membaca file upload (.csv, .xlsx, .xls) menjadi DataFrame."""
        filename = (file_storage.filename or "").lower()
        ext = Path(filename).suffix
        if ext == ".csv":
            return pd.read_csv(file_storage)
        if ext in {".xlsx", ".xls"}:
            return pd.read_excel(file_storage)
        raise ValueError("Format file tidak didukung. Gunakan file .csv, .xlsx, atau .xls.")

    @classmethod
    def process_and_save_dataset(
        cls,
        incoming_df: pd.DataFrame,
        mode: str = "replace",
        deduplicate: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Menyimpan dataset mentah (mode 'replace' atau 'append') lalu otomatis
        menjalankan CleaningModel untuk menghasilkan global_earthquakes_seismic_clean.csv.
        """
        Config.ensure_directories()

        # Validasi kolom wajib terlebih dahulu sebelum menyentuh file yang ada
        missing_cols = CleaningModel.validate_raw_dataframe(incoming_df)
        if missing_cols:
            raise ValueError(
                f"File tidak sesuai format. Kolom wajib tidak ditemukan: {', '.join(missing_cols)}"
            )

        added_rows = int(len(incoming_df))
        duplicates_skipped = 0

        if mode == "append" and Config.RAW_DATASET_PATH.exists():
            existing_df = pd.read_csv(Config.RAW_DATASET_PATH)

            # Gabungkan dengan urutan kolom dataset lama tetap terjaga
            combined_df = pd.concat([existing_df, incoming_df], ignore_index=True)

            if deduplicate:
                before_len = len(combined_df)
                if "id" in combined_df.columns and combined_df["id"].notna().all():
                    combined_df = combined_df.drop_duplicates(subset=["id"], keep="first")
                else:
                    combined_df = combined_df.drop_duplicates(keep="first")
                duplicates_skipped = before_len - len(combined_df)
                added_rows = len(combined_df) - len(existing_df)

            final_raw_df = combined_df
        else:
            final_raw_df = incoming_df.copy()

        # Jalankan pipeline cleaning pada keseluruhan dataset mentah agar encoding konsisten
        clean_df, report = CleaningModel.clean_dataframe(final_raw_df)

        # Simpan kedua dataset
        final_raw_df.to_csv(Config.RAW_DATASET_PATH, index=False)
        clean_df.to_csv(Config.CLEAN_DATASET_PATH, index=False)

        meta = {
            "mode": mode,
            "added_rows": int(added_rows),
            "duplicates_skipped": int(duplicates_skipped),
            "total_raw_rows": int(len(final_raw_df)),
            "total_clean_rows": int(len(clean_df)),
        }
        return meta, report

    @classmethod
    def append_single_row(cls, row_data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Menambahkan 1 baris data baru ke dataset mentah lalu memperbarui dataset bersih."""
        if not Config.RAW_DATASET_PATH.exists():
            # Jika dataset belum ada sama sekali, buat dari 1 baris ini
            new_row_df = pd.DataFrame([row_data])
            return cls.process_and_save_dataset(new_row_df, mode="replace", deduplicate=False)

        existing_df = pd.read_csv(Config.RAW_DATASET_PATH)

        # Pastikan semua kolom yang ada di dataset lama terisi (kosong jika tidak ada di form)
        aligned_row: Dict[str, Any] = {}
        for col in existing_df.columns:
            aligned_row[col] = row_data.get(col, None)

        # Sertakan juga field tambahan jika ada di row_data
        for key, val in row_data.items():
            if key not in aligned_row:
                aligned_row[key] = val

        new_row_df = pd.DataFrame([aligned_row])
        return cls.process_and_save_dataset(new_row_df, mode="append", deduplicate=True)

    @classmethod
    def reclean_existing_raw(cls) -> Dict[str, Any]:
        """Menjalankan ulang proses cleaning dari global_earthquakes_seismic.csv yang sudah ada."""
        if not Config.RAW_DATASET_PATH.exists():
            raise FileNotFoundError(
                f"File {Config.RAW_DATASET_FILENAME} belum tersedia di folder data/."
            )
        raw_df = pd.read_csv(Config.RAW_DATASET_PATH)
        clean_df, report = CleaningModel.clean_dataframe(raw_df)
        clean_df.to_csv(Config.CLEAN_DATASET_PATH, index=False)
        return report

    @classmethod
    def get_raw_columns_for_form(cls) -> List[str]:
        """Mengembalikan daftar kolom untuk form tambah baris manual."""
        if Config.RAW_DATASET_PATH.exists():
            df_head = pd.read_csv(Config.RAW_DATASET_PATH, nrows=0)
            return list(df_head.columns)

        # Fallback daftar kolom standar dari cleaning.py jika CSV belum ada
        return [
            "id",
            "time",
            "latitude",
            "longitude",
            "depth",
            "mag",
            "magType",
            "sig",
            "type",
            "place",
            "status",
            "net",
            "title",
            "magnitude_severity_class",
            "focal_depth_regime",
            "tsunami_hazard_potential",
            "tectonic_boundary_zone",
            "evidence_span",
            "cot_rationale",
            "confidence_score",
        ]
