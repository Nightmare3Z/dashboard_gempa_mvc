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
    Model untuk tahap Feature Selection (berbasis Correlation Heatmap),
    Normalisasi atribut terpilih (setelah Feature Selection), dan
    penyimpanan dataset siap Train-Test Split (global_earthquakes_seismic_ready.csv).
    """

    CORR_METHODS = {
        "pearson": "Pearson (Linear)",
        "spearman": "Spearman (Monotonik / Ordinal)",
    }

    NORM_METHODS = {
        "minmax": "Min-Max Scaling (0 - 1)",
        "standard": "Z-Score Standardization (Mean=0, Std=1)",
        "robust": "Robust Scaling (Median & IQR)",
        "none": "Tanpa Normalisasi",
    }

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
    def suggest_normalizable_columns(df: pd.DataFrame, exclude_cols: List[str]) -> List[str]:
        """
        Menyarankan atribut numerik kontinu/non-biner untuk dinormalisasi
        (mengecualikan target dan kolom one-hot biner 0/1).
        """
        suggested: List[str] = []
        for col in df.select_dtypes(include=[np.number]).columns:
            if col in exclude_cols:
                continue
            unique_vals = set(df[col].dropna().unique().tolist())
            # Lewati kolom biner murni {0, 1} hasil one-hot encoding sebagai default
            if unique_vals.issubset({0, 1, 0.0, 1.0}):
                continue
            suggested.append(col)
        return suggested

    @classmethod
    def generate_correlation_heatmap(
        cls,
        df: pd.DataFrame,
        method: str = "pearson",
    ) -> Tuple[str, pd.DataFrame]:
        """Membuat matriks korelasi dan gambar Correlation Heatmap (base64 PNG)."""
        corr_method = method if method in cls.CORR_METHODS else "pearson"
        numeric_df = df.select_dtypes(include=[np.number])
        corr_matrix = numeric_df.corr(method=corr_method).fillna(0.0)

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
            f"Correlation Heatmap ({corr_method.capitalize()}) — Dataset Bersih",
            fontsize=12,
            fontweight="bold",
            pad=14,
        )
        plt.setp(ax.get_xticklabels(), rotation=38, ha="right", fontsize=8.5)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8.5)
        plt.tight_layout()

        return cls._fig_to_base64(fig), corr_matrix

    @staticmethod
    def build_feature_ranking(
        corr_matrix: pd.DataFrame,
        target_col: str,
        threshold: float = 0.10,
        manual_selected: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Menyusun tabel hasil feature selection berdasarkan korelasi terhadap kolom target.
        """
        if target_col not in corr_matrix.columns:
            return []

        target_corr = corr_matrix[target_col].drop(labels=[target_col], errors="ignore")
        rows: List[Dict[str, Any]] = []

        for feat, val in target_corr.items():
            r_val = float(val) if pd.notna(val) else 0.0
            abs_r = abs(r_val)
            passes_threshold = abs_r >= threshold

            if manual_selected is not None:
                is_selected = feat in manual_selected
            else:
                is_selected = passes_threshold

            if abs_r >= 0.7:
                strength = "Sangat Kuat"
            elif abs_r >= 0.4:
                strength = "Kuat"
            elif abs_r >= 0.2:
                strength = "Sedang"
            elif abs_r >= 0.1:
                strength = "Lemah"
            else:
                strength = "Sangat Lemah"

            rows.append(
                {
                    "feature": feat,
                    "correlation": round(r_val, 4),
                    "abs_correlation": round(abs_r, 4),
                    "strength": strength,
                    "passes_threshold": passes_threshold,
                    "selected": is_selected,
                }
            )

        rows.sort(key=lambda item: item["abs_correlation"], reverse=True)
        return rows

    @staticmethod
    def _normalize_series(series: pd.Series, method: str) -> pd.Series:
        """Menormalisasi satu kolom numerik dengan metode Min-Max, Standard, atau Robust."""
        s = pd.to_numeric(series, errors="coerce")
        if method == "minmax":
            min_v, max_v = s.min(), s.max()
            denom = max_v - min_v
            return (s - min_v) / denom if denom != 0 else pd.Series(0.0, index=s.index)
        if method == "standard":
            mean_v, std_v = s.mean(), s.std(ddof=0)
            return (s - mean_v) / std_v if std_v != 0 else pd.Series(0.0, index=s.index)
        if method == "robust":
            median_v = s.median()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            return (s - median_v) / iqr if iqr != 0 else pd.Series(0.0, index=s.index)
        return s

    @classmethod
    def run_selection_and_normalization(
        cls,
        target_col: str,
        selected_features: List[str],
        normalize_cols: List[str],
        norm_method: str = "minmax",
        corr_method: str = "pearson",
        threshold: float = 0.10,
    ) -> Dict[str, Any]:
        """
        Tahap berurutan:
        1. Feature Selection: ambil hanya selected_features + target_col dari dataset bersih.
        2. Normalisasi: terapkan normalisasi hanya pada normalize_cols yang ada di selected_features.
        3. Simpan hasil ke data/global_earthquakes_seismic_ready.csv (siap train-test split).
        """
        df = cls.load_clean_dataframe()
        if df is None:
            raise FileNotFoundError(
                f"File {Config.CLEAN_DATASET_FILENAME} belum tersedia. Jalankan cleaning terlebih dahulu."
            )

        if target_col not in df.columns:
            raise ValueError(f"Kolom target '{target_col}' tidak ditemukan di dataset bersih.")

        # Pastikan fitur valid dan tidak memuat kolom target
        valid_features = [c for c in selected_features if c in df.columns and c != target_col]
        if not valid_features:
            raise ValueError("Pilih minimal 1 fitur untuk dilanjutkan ke tahap normalisasi dan ekspor CSV.")

        # LANGKAH 1: Feature Selection terlebih dahulu
        df_ready = df[valid_features + [target_col]].copy()

        # LANGKAH 2: Normalisasi atribut terpilih (setelah Feature Selection)
        method = norm_method if norm_method in cls.NORM_METHODS else "minmax"
        actual_norm_cols = [c for c in normalize_cols if c in valid_features]
        norm_stats: List[Dict[str, Any]] = []

        if method != "none":
            for col in actual_norm_cols:
                before_s = pd.to_numeric(df_ready[col], errors="coerce")
                after_s = cls._normalize_series(before_s, method)
                df_ready[col] = after_s.round(6)

                norm_stats.append(
                    {
                        "kolom": col,
                        "min_sebelum": round(float(before_s.min()), 4),
                        "max_sebelum": round(float(before_s.max()), 4),
                        "min_sesudah": round(float(after_s.min()), 4),
                        "max_sesudah": round(float(after_s.max()), 4),
                        "metode": cls.NORM_METHODS[method],
                    }
                )

        # LANGKAH 3: Simpan ke CSV baru yang siap untuk Train-Test Split
        Config.ensure_directories()
        df_ready.to_csv(Config.READY_DATASET_PATH, index=False)

        meta = {
            "output_filename": Config.READY_DATASET_FILENAME,
            "target_col": target_col,
            "corr_method": corr_method,
            "threshold": threshold,
            "selected_features": valid_features,
            "normalized_cols": actual_norm_cols if method != "none" else [],
            "norm_method": method,
            "norm_method_label": cls.NORM_METHODS[method],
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
