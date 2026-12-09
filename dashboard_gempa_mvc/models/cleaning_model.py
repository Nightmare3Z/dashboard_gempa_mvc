from typing import Any, Dict, List, Tuple
import pandas as pd


class CleaningModel:
    """Model untuk memproses data gempa mentah sesuai logika cleaning.py."""

    SEVERITY_MAPPING = {
        "moderate": 0,
        "strong": 1,
        "major": 2,
        "great_catastrophic": 3,
    }

    DEPTH_REGIME_MAPPING = {
        "shallow_crustal": 0,
        "intermediate_subduction": 1,
        "deep_mantle_slab": 2,
    }

    TSUNAMI_POTENTIAL_MAPPING = {
        "inland_negligible": 0,
        "moderate_coastal_alert": 1,
        "critical_tsunamigenic": 2,
    }

    NOMINAL_COLS = ["magType", "type", "tectonic_boundary_zone"]

    DROP_COLS = [
        "id",
        "time",
        "place",
        "status",
        "net",
        "title",
        "evidence_span",
        "cot_rationale",
        "confidence_score",
    ]

    REQUIRED_COLS = [
        "depth",
        "mag",
        "sig",
        "magnitude_severity_class",
        "focal_depth_regime",
        "tsunami_hazard_potential",
        "magType",
        "type",
        "tectonic_boundary_zone",
    ]

    @classmethod
    def validate_raw_dataframe(cls, df: pd.DataFrame) -> List[str]:
        """Memeriksa apakah kolom wajib tersedia di dataset mentah."""
        missing = [col for col in cls.REQUIRED_COLS if col not in df.columns]
        return missing

    @staticmethod
    def _convert_time_column(series: pd.Series) -> Tuple[pd.Series, str]:
        """Mengonversi kolom 'time' dari milidetik (ms) ke datetime secara aman."""
        numeric_series = pd.to_numeric(series, errors="coerce")
        if numeric_series.notna().all():
            converted = pd.to_datetime(numeric_series, unit="ms")
            return converted, "Kolom 'time' dikonversi dari milidetik (ms) ke datetime"

        converted = pd.to_datetime(series, errors="coerce")
        return converted, "Kolom 'time' dikonversi ke format datetime"

    @staticmethod
    def calculate_outlier_info(df: pd.DataFrame, column: str) -> Dict[str, Any]:
        """Menghitung metrik outlier menggunakan metode IQR sesuai cleaning.py."""
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            return {
                "kolom": column,
                "q1": 0.0,
                "q3": 0.0,
                "iqr": 0.0,
                "batas_bawah": 0.0,
                "batas_atas": 0.0,
                "jumlah_outlier": 0,
                "persentase": "0.00%",
            }

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        batas_bawah = q1 - 1.5 * iqr
        batas_atas = q3 + 1.5 * iqr

        outliers = series[(series < batas_bawah) | (series > batas_atas)]
        jumlah_outlier = int(len(outliers))
        total_data = int(len(series))
        persentase = (jumlah_outlier / total_data) * 100 if total_data > 0 else 0.0

        return {
            "kolom": column,
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "batas_bawah": round(batas_bawah, 4),
            "batas_atas": round(batas_atas, 4),
            "jumlah_outlier": jumlah_outlier,
            "persentase": f"{persentase:.2f}%",
        }

    @classmethod
    def clean_dataframe(cls, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Menjalankan seluruh pipeline cleaning seperti cleaning.py.
        Mengembalikan (df_clean, report_dict).
        """
        missing_cols = cls.validate_raw_dataframe(raw_df)
        if missing_cols:
            raise ValueError(
                f"Kolom wajib berikut tidak ditemukan di dataset: {', '.join(missing_cols)}"
            )

        df = raw_df.copy()
        quality_report: List[Dict[str, str]] = []

        # 1. Konversi kolom 'time' jika tersedia
        if "time" in df.columns:
            df["time"], time_msg = cls._convert_time_column(df["time"])
            quality_report.append(
                {
                    "aksi": "Konversi Tipe Data",
                    "hasil": time_msg,
                    "keputusan": "Sukses dilakukan",
                }
            )

        # 2. Pengecekan missing value & duplikat
        total_missing = int(df.isna().sum().sum())
        total_duplicates = int(df.duplicated().sum())
        if total_missing == 0 and total_duplicates == 0:
            hasil_cek = "Tidak ditemukan missing value atau baris duplikat"
            keputusan_cek = "Tidak ada tindakan lanjutan"
        else:
            hasil_cek = (
                f"Ditemukan {total_missing} missing value dan {total_duplicates} baris duplikat"
            )
            keputusan_cek = "Dicatat dalam laporan kualitas data"

        quality_report.append(
            {
                "aksi": "Pengecekan Missing Value & Duplikat",
                "hasil": hasil_cek,
                "keputusan": keputusan_cek,
            }
        )

        # 3. Analisis statistik depth == 0
        df["depth"] = pd.to_numeric(df["depth"], errors="coerce")
        df["mag"] = pd.to_numeric(df["mag"], errors="coerce")
        df["sig"] = pd.to_numeric(df["sig"], errors="coerce")
        jumlah_depth_nol = int((df["depth"] == 0).sum())
        quality_report.append(
            {
                "aksi": "Analisis Statistik",
                "hasil": f"Ditemukan {jumlah_depth_nol} baris dengan depth bernilai 0",
                "keputusan": "Dipertahankan karena berkemungkinan gempa sangat dangkal (< 1 Km)",
            }
        )

        # 4. Ordinal Encoding
        df["magnitude_severity_class"] = (
            df["magnitude_severity_class"].astype(str).str.strip().map(cls.SEVERITY_MAPPING)
        )
        df["focal_depth_regime"] = (
            df["focal_depth_regime"].astype(str).str.strip().map(cls.DEPTH_REGIME_MAPPING)
        )
        df["tsunami_hazard_potential"] = (
            df["tsunami_hazard_potential"]
            .astype(str)
            .str.strip()
            .map(cls.TSUNAMI_POTENTIAL_MAPPING)
        )

        # 5. Nominal Encoding (One-Hot Encoding)
        for col in cls.NOMINAL_COLS:
            df[col] = df[col].astype(str).str.strip()
        df = pd.get_dummies(df, columns=cls.NOMINAL_COLS, drop_first=True, dtype=int)

        quality_report.append(
            {
                "aksi": "Encoding Atribut Kategorikal",
                "hasil": (
                    "Ordinal: magnitude_severity_class, focal_depth_regime, "
                    "tsunami_hazard_potential; Nominal (One-Hot): magType, type, "
                    "tectonic_boundary_zone"
                ),
                "keputusan": "Encoding diterapkan sesuai hierarki dan tipe kategori",
            }
        )

        # 6. Analisis Outlier (IQR) untuk depth, mag, dan sig
        outlier_depth = cls.calculate_outlier_info(df, "depth")
        outlier_mag = cls.calculate_outlier_info(df, "mag")
        outlier_sig = cls.calculate_outlier_info(df, "sig")

        quality_report.append(
            {
                "aksi": "Analisis Outlier (IQR)",
                "hasil": (
                    f"Outlier depth: {outlier_depth['persentase']}, "
                    f"mag: {outlier_mag['persentase']}, "
                    f"sig: {outlier_sig['persentase']}"
                ),
                "keputusan": "Dipertahankan karena variasi alami data gempa bumi",
            }
        )

        # 7. Reduksi dimensi (hapus kolom identitas, konstan, dan free-text)
        cols_to_drop = [col for col in cls.DROP_COLS if col in df.columns]
        df_clean = df.drop(columns=cols_to_drop)

        quality_report.append(
            {
                "aksi": "Reduksi Dimensi Tahap 1",
                "hasil": f"Menghapus {len(cols_to_drop)} kolom identitas, konstan, dan free-text",
                "keputusan": "Disimpan ke global_earthquakes_seismic_clean.csv",
            }
        )

        report = {
            "raw_rows": int(len(raw_df)),
            "raw_cols": int(len(raw_df.columns)),
            "clean_rows": int(len(df_clean)),
            "clean_cols": int(len(df_clean.columns)),
            "dropped_cols": cols_to_drop,
            "outliers": [outlier_depth, outlier_mag, outlier_sig],
            "quality_report": quality_report,
        }

        return df_clean, report
