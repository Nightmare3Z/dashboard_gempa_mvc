import base64
import io
import json
import math
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import Config


class FeatureSelectionModel:
    """
    Model untuk tahap Feature Selection (Unsupervised / Clustering berbasis Pearson
    Correlation Heatmap untuk mendeteksi multikolinearitas/redundansi antar fitur),
    Normalisasi Z-Score (setelah Feature Selection), dan ekspor CSV siap pakai.
    """

    CORR_METHOD = "pearson"
    NORM_METHOD = "zscore"
    NORM_METHOD_LABEL = "Z-Score Standardization (Mean = 0, Std = 1)"

    @staticmethod
    def _fig_to_base64(fig: plt.Figure) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    @classmethod
    def load_clean_dataframe(cls) -> Optional[pd.DataFrame]:
        if not Config.CLEAN_DATASET_PATH.exists():
            return None
        df = pd.read_csv(Config.CLEAN_DATASET_PATH)
        return df if not df.empty else None

    @staticmethod
    def get_numeric_columns(df: pd.DataFrame) -> List[str]:
        return list(df.select_dtypes(include=[np.number]).columns)

    @staticmethod
    def suggest_normalizable_columns(df: pd.DataFrame) -> List[str]:
        """
        Menyarankan atribut numerik kontinu/non-biner untuk dinormalisasi Z-Score
        (mengecualikan kolom one-hot biner murni 0/1 sebagai default, namun tetap bisa diubah user).
        """
        suggested: List[str] = []
        for col in df.select_dtypes(include=[np.number]).columns:
            unique_vals = set(df[col].dropna().unique().tolist())
            if unique_vals.issubset({0, 1, 0.0, 1.0}):
                continue
            suggested.append(col)
        return suggested

    @classmethod
    def generate_correlation_heatmap(cls, df: pd.DataFrame) -> Tuple[str, pd.DataFrame]:
        """Membuat matriks korelasi Pearson dan gambar Correlation Heatmap (base64 PNG)."""
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr(method=cls.CORR_METHOD).fillna(0.0)

        n_cols = len(corr_matrix.columns)
        fig_size = max(8, min(20, n_cols * 0.85))
        font_size = 8.5 if n_cols <= 14 else (7.0 if n_cols <= 22 else 6.0)

        sns.set_theme(style="white")
        fig, ax = plt.subplots(figsize=(fig_size, max(6.5, fig_size * 0.78)))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            linewidths=0.5,
            square=False,
            annot_kws={"size": font_size},
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title(
            "Correlation Heatmap (Pearson) — Dataset Bersih",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )
        plt.setp(ax.get_xticklabels(), rotation=38, ha="right", fontsize=8.5)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8.5)
        plt.tight_layout()

        return cls._fig_to_base64(fig), corr_matrix

    @staticmethod
    def build_clustering_feature_table(
        corr_matrix: pd.DataFrame,
        threshold: float = 0.80,
        manual_selected: Optional[List[str]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Menyusun tabel hasil feature selection untuk Clustering (tanpa kolom target)
        berdasarkan deteksi multikolinearitas/redundansi dari matriks korelasi Pearson.
        Jika dua fitur memiliki |r| >= threshold, fitur kedua ditandai redundan secara otomatis.
        """
        cols = list(corr_matrix.columns)
        redundant_set = set()
        high_corr_pairs: List[Dict[str, Any]] = []

        # Cari pasangan fitur dengan |r| >= threshold (segitiga atas matriks)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c1, c2 = cols[i], cols[j]
                r_val = float(corr_matrix.loc[c1, c2])
                if abs(r_val) >= threshold:
                    redundant_set.add(c2)
                    high_corr_pairs.append(
                        {
                            "feature_1": c1,
                            "feature_2": c2,
                            "correlation": round(r_val, 4),
                            "abs_correlation": round(abs(r_val), 4),
                            "rekomendasi_hapus": c2,
                        }
                    )

        high_corr_pairs.sort(key=lambda item: item["abs_correlation"], reverse=True)

        rows: List[Dict[str, Any]] = []
        for col in cols:
            others = corr_matrix[col].drop(labels=[col], errors="ignore")
            if others.empty:
                max_pair = "-"
                max_r = 0.0
                max_abs_r = 0.0
            else:
                abs_others = others.abs()
                max_pair = str(abs_others.idxmax())
                max_r = float(others[max_pair])
                max_abs_r = abs(max_r)

            is_redundant = col in redundant_set
            if manual_selected is not None:
                is_selected = col in manual_selected
            else:
                is_selected = not is_redundant

            rows.append(
                {
                    "feature": col,
                    "max_pair": max_pair,
                    "max_correlation": round(max_r, 4),
                    "max_abs_correlation": round(max_abs_r, 4),
                    "is_redundant": is_redundant,
                    "selected": is_selected,
                }
            )

        rows.sort(key=lambda item: item["max_abs_correlation"], reverse=True)
        return rows, high_corr_pairs

    @staticmethod
    def _zscore_normalize(series: pd.Series) -> pd.Series:
        """Menormalisasi satu kolom numerik dengan metode Z-Score Standardization."""
        s = pd.to_numeric(series, errors="coerce")
        mean_v = s.mean()
        std_v = s.std(ddof=0)
        if std_v == 0 or pd.isna(std_v):
            return pd.Series(0.0, index=s.index)
        return (s - mean_v) / std_v

    @classmethod
    def run_selection_and_normalization(
        cls,
        selected_features: List[str],
        normalize_cols: List[str],
        threshold: float = 0.80,
    ) -> Dict[str, Any]:
        """
        Tahap berurutan:
        1. Feature Selection terlebih dahulu: ambil hanya selected_features dari dataset bersih.
        2. Normalisasi Z-Score: terapkan hanya pada normalize_cols yang ada di selected_features.
        3. Simpan hasil ke data/global_earthquakes_seismic_ready.csv (siap clustering / train-test split).
        """
        df = cls.load_clean_dataframe()
        if df is None:
            raise FileNotFoundError(
                f"File {Config.CLEAN_DATASET_FILENAME} belum tersedia. Jalankan cleaning terlebih dahulu."
            )

        valid_features = [c for c in selected_features if c in df.columns]
        if not valid_features:
            raise ValueError("Pilih minimal 1 fitur untuk dilanjutkan ke tahap normalisasi Z-Score dan ekspor CSV.")

        # LANGKAH 1: Feature Selection terlebih dahulu
        df_ready = df[valid_features].copy()

        # LANGKAH 2: Normalisasi Z-Score setelah Feature Selection
        actual_norm_cols = [c for c in normalize_cols if c in valid_features]
        norm_stats: List[Dict[str, Any]] = []

        for col in actual_norm_cols:
            before_s = pd.to_numeric(df_ready[col], errors="coerce")
            after_s = cls._zscore_normalize(before_s)
            df_ready[col] = after_s.round(6)

            norm_stats.append(
                {
                    "kolom": col,
                    "mean_sebelum": round(float(before_s.mean()), 4),
                    "std_sebelum": round(float(before_s.std(ddof=0)), 4),
                    "mean_sesudah": round(float(after_s.mean()), 4),
                    "std_sesudah": round(float(after_s.std(ddof=0)), 4),
                    "metode": cls.NORM_METHOD_LABEL,
                }
            )

        # LANGKAH 3: Simpan ke CSV baru yang siap dipakai untuk Clustering / Train-Test Split
        Config.ensure_directories()
        df_ready.to_csv(Config.READY_DATASET_PATH, index=False)

        meta = {
            "output_filename": Config.READY_DATASET_FILENAME,
            "corr_method": cls.CORR_METHOD,
            "threshold": threshold,
            "selected_features": valid_features,
            "normalized_cols": actual_norm_cols,
            "norm_method": cls.NORM_METHOD,
            "norm_method_label": cls.NORM_METHOD_LABEL,
            "total_rows": int(len(df_ready)),
            "total_cols": int(len(df_ready.columns)),
            "norm_stats": norm_stats,
            "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        Config.FEATURE_SELECTION_META_PATH.parent.mkdir(parents=True, exist_ok=True)
        Config.FEATURE_SELECTION_META_PATH.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return meta

    @classmethod
    def get_saved_meta(cls) -> Optional[Dict[str, Any]]:
        if not Config.FEATURE_SELECTION_META_PATH.exists() or not Config.READY_DATASET_PATH.exists():
            return None
        try:
            return json.loads(Config.FEATURE_SELECTION_META_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    @classmethod
    def get_ready_paginated(cls, page: int = 1, per_page: int = 10) -> Dict[str, Any]:
        """Pratinjau tabel pagination untuk global_earthquakes_seismic_ready.csv."""
        if not Config.READY_DATASET_PATH.exists():
            return {"exists": False, "filename": Config.READY_DATASET_FILENAME}

        df = pd.read_csv(Config.READY_DATASET_PATH)
        total_rows = int(len(df))
        total_pages = max(1, math.ceil(total_rows / per_page))
        page = max(1, min(page, total_pages))
        start = (page - 1) * per_page
        end = start + per_page

        return {
            "exists": True,
            "filename": Config.READY_DATASET_FILENAME,
            "columns": list(df.columns),
            "rows": df.iloc[start:end].fillna("").to_dict(orient="records"),
            "total_rows": total_rows,
            "page": page,
            "per_page": per_page,
            "total_pages": total_pages,
            "start_index": start + 1 if total_rows > 0 else 0,
            "end_index": min(end, total_rows),
        }
