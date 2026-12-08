import base64
import io
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # Backend non-GUI agar aman dijalankan di web server Flask

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import Config
from models.cleaning_model import CleaningModel


class VisualizationModel:
    """
    Model untuk menghasilkan visualisasi sementara (Boxplot numerik & Histogram persebaran
    kolom kategorikal) berbasis matplotlib/seaborn seperti cleaning.py.
    """

    BOXPLOT_COLS = [
        ("depth", "Boxplot of Depth (km)", "skyblue"),
        ("mag", "Boxplot of Magnitude (mag)", "lightgreen"),
        ("sig", "Boxplot of Significance (sig)", "salmon"),
    ]

    HISTOGRAM_COLS = [
        {
            "col": "magnitude_severity_class",
            "title": "Persebaran Magnitude Severity Class",
            "order": list(CleaningModel.SEVERITY_MAPPING.keys()),
            "color": "#2563eb",
        },
        {
            "col": "focal_depth_regime",
            "title": "Persebaran Focal Depth Regime",
            "order": list(CleaningModel.DEPTH_REGIME_MAPPING.keys()),
            "color": "#0d9488",
        },
        {
            "col": "tsunami_hazard_potential",
            "title": "Persebaran Tsunami Hazard Potential",
            "order": list(CleaningModel.TSUNAMI_POTENTIAL_MAPPING.keys()),
            "color": "#d97706",
        },
        {
            "col": "magType",
            "title": "Persebaran Magnitude Type (magType)",
            "order": None,
            "color": "#7c3aed",
        },
        {
            "col": "type",
            "title": "Persebaran Event Type (type)",
            "order": None,
            "color": "#db2777",
        },
        {
            "col": "tectonic_boundary_zone",
            "title": "Persebaran Tectonic Boundary Zone",
            "order": None,
            "color": "#059669",
        },
    ]

    @staticmethod
    def _fig_to_base64(fig: plt.Figure) -> str:
        """Mengonversi Figure matplotlib ke string PNG base64 lalu menutup figure."""
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    @classmethod
    def generate_boxplot_chart(cls, df: pd.DataFrame) -> str:
        """Membuat 3 subplot boxplot (depth, mag, sig) sesuai cleaning.py."""
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        for ax, (col, title, color) in zip(axes, cls.BOXPLOT_COLS):
            if col in df.columns:
                numeric_series = pd.to_numeric(df[col], errors="coerce").dropna()
                if not numeric_series.empty:
                    sns.boxplot(y=numeric_series, ax=ax, color=color)
                    ax.set_ylabel(col)
                else:
                    ax.text(0.5, 0.5, "Data kosong", ha="center", va="center")
            else:
                ax.text(0.5, 0.5, f"Kolom '{col}' tidak ada", ha="center", va="center")
            ax.set_title(title, fontsize=11, fontweight="bold")

        plt.tight_layout()
        return cls._fig_to_base64(fig)

    @classmethod
    def generate_categorical_histograms(cls, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Membuat histogram persebaran untuk 6 kolom kategorikal yang diminta."""
        sns.set_theme(style="whitegrid")
        charts: List[Dict[str, Any]] = []
        total_rows = len(df)

        for spec in cls.HISTOGRAM_COLS:
            col = spec["col"]
            title = spec["title"]
            color = spec["color"]

            if col not in df.columns:
                charts.append(
                    {
                        "col": col,
                        "title": title,
                        "available": False,
                        "image_b64": None,
                        "unique_count": 0,
                        "top_category": "-",
                    }
                )
                continue

            series = df[col].dropna().astype(str).str.strip()
            if series.empty:
                charts.append(
                    {
                        "col": col,
                        "title": title,
                        "available": False,
                        "image_b64": None,
                        "unique_count": 0,
                        "top_category": "-",
                    }
                )
                continue

            counts = series.value_counts()

            # Gunakan urutan hierarki jika ordinal, atau urutan frekuensi terbanyak jika nominal
            if spec["order"]:
                ordered_labels = [k for k in spec["order"] if k in counts.index]
                extra_labels = [k for k in counts.index if k not in ordered_labels]
                categories = ordered_labels + extra_labels
            else:
                categories = list(counts.index)

            ordered_series = pd.Categorical(series, categories=categories, ordered=True)
            plot_df = pd.DataFrame({col: ordered_series})

            fig, ax = plt.subplots(figsize=(7.2, 4.4))
            sns.histplot(
                data=plot_df,
                x=col,
                discrete=True,
                shrink=0.72,
                color=color,
                edgecolor="#ffffff",
                ax=ax,
            )

            ax.set_title(title, fontsize=11, fontweight="bold", pad=12)
            ax.set_xlabel(col, fontsize=9.5)
            ax.set_ylabel("Jumlah Kejadian", fontsize=9.5)

            # Rotasi label jika kategori banyak atau namanya panjang
            max_label_len = max((len(str(c)) for c in categories), default=0)
            if len(categories) > 4 or max_label_len > 14:
                plt.setp(ax.get_xticklabels(), rotation=28, ha="right", fontsize=8.5)
            else:
                plt.setp(ax.get_xticklabels(), fontsize=9)

            # Tampilkan label angka + persentase di atas setiap batang
            max_height = 0
            for patch in ax.patches:
                height = patch.get_height()
                if height > max_height:
                    max_height = height
                if height > 0:
                    pct = (height / total_rows) * 100 if total_rows > 0 else 0
                    ax.annotate(
                        f"{int(height):,}\n({pct:.1f}%)",
                        (patch.get_x() + patch.get_width() / 2.0, height),
                        ha="center",
                        va="bottom",
                        fontsize=8,
                        xytext=(0, 3),
                        textcoords="offset points",
                    )

            if max_height > 0:
                ax.set_ylim(0, max_height * 1.18)

            plt.tight_layout()
            image_b64 = cls._fig_to_base64(fig)

            top_cat = counts.index[0]
            top_val = int(counts.iloc[0])

            charts.append(
                {
                    "col": col,
                    "title": title,
                    "available": True,
                    "image_b64": image_b64,
                    "unique_count": int(len(counts)),
                    "top_category": f"{top_cat} ({top_val:,})",
                }
            )

        return charts

    @classmethod
    def build_visualization_bundle(cls) -> Dict[str, Any]:
        """Menghasilkan seluruh paket visualisasi dari global_earthquakes_seismic.csv."""
        if not Config.RAW_DATASET_PATH.exists():
            return {
                "exists": False,
                "filename": Config.RAW_DATASET_FILENAME,
            }

        df = pd.read_csv(Config.RAW_DATASET_PATH)
        if df.empty:
            return {
                "exists": False,
                "filename": Config.RAW_DATASET_FILENAME,
            }

        boxplot_b64 = cls.generate_boxplot_chart(df)
        histograms = cls.generate_categorical_histograms(df)
        outliers = [
            CleaningModel.calculate_outlier_info(df, col)
            for col in ["depth", "mag", "sig"]
            if col in df.columns
        ]

        return {
            "exists": True,
            "filename": Config.RAW_DATASET_FILENAME,
            "total_rows": int(len(df)),
            "boxplot_b64": boxplot_b64,
            "histograms": histograms,
            "outliers": outliers,
        }
