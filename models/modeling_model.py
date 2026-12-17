import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import Config
from models.dataset_model import DatasetModel


class ModelingModel:
    """
    Model untuk tahap Penyusunan Model Clustering (K-Means, GMM, DBSCAN):
    - Upload dataset siap split (atau gunakan hasil Feature Selection)
    - Train-Test Split dengan persentase split, random_state, dan stratify
    - Menjalankan tiap model secara terpisah (Start per model)
    - Menyimpan hasil performa tiap model secara independen di model_results.json
      agar hasil model sebelumnya tetap tersimpan saat model lain dijalankan
    - Menghitung metrik Silhouette Score (SS), Davies-Bouldin Index (DBI),
      dan Calinski-Harabasz Index (CHI)
    """

    DEFAULT_PARAMS: Dict[str, Dict[str, Any]] = {
        "kmeans": {
            "n_clusters": 3,
            "init": "k-means++",
            "n_init": 10,
            "max_iter": 300,
            "random_state": 42,
        },
        "gmm": {
            "n_components": 3,
            "covariance_type": "full",
            "max_iter": 100,
            "n_init": 1,
            "random_state": 42,
        },
        "dbscan": {
            "eps": 0.5,
            "min_samples": 5,
            "metric": "euclidean",
        },
    }

    MODEL_LABELS = {
        "kmeans": "K-Means Clustering",
        "gmm": "Gaussian Mixture Model (GMM)",
        "dbscan": "DBSCAN",
    }

    @staticmethod
    def _read_json(path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def _write_json(path: Path, data: Dict[str, Any]) -> None:
        Config.ensure_directories()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # 1. Manajemen Sumber Dataset & Train-Test Split
    # ------------------------------------------------------------------
    @classmethod
    def save_uploaded_source(cls, file_storage) -> Dict[str, Any]:
        """Menyimpan dataset siap split yang diupload pengguna."""
        Config.ensure_directories()
        df = DatasetModel.read_uploaded_file(file_storage)
        if df.empty:
            raise ValueError("File dataset kosong.")

        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        if not numeric_cols:
            raise ValueError("Dataset harus memiliki minimal 1 kolom numerik untuk clustering.")

        df.to_csv(Config.MODELING_SOURCE_PATH, index=False)
        # Reset split & hasil model lama karena sumber dataset berubah
        cls.reset_split_and_results()

        return {
            "source_name": file_storage.filename or "uploaded_dataset.csv",
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
        }

    @classmethod
    def use_ready_dataset_as_source(cls) -> Dict[str, Any]:
        """Menggunakan global_earthquakes_seismic_ready.csv dari tahap Feature Selection."""
        Config.ensure_directories()
        if not Config.READY_DATASET_PATH.exists():
            raise FileNotFoundError(
                f"File {Config.READY_DATASET_FILENAME} belum tersedia. "
                "Jalankan tahap Feature Selection terlebih dahulu atau upload file CSV langsung."
            )
        df = pd.read_csv(Config.READY_DATASET_PATH)
        if df.empty:
            raise ValueError("Dataset hasil Feature Selection kosong.")

        df.to_csv(Config.MODELING_SOURCE_PATH, index=False)
        cls.reset_split_and_results()

        return {
            "source_name": Config.READY_DATASET_FILENAME,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
        }

    @classmethod
    def get_source_info(cls) -> Dict[str, Any]:
        """Mengambil info sumber dataset aktif (jika belum ada, cek apakah ready CSV tersedia)."""
        if not Config.MODELING_SOURCE_PATH.exists():
            return {
                "exists": False,
                "ready_available": Config.READY_DATASET_PATH.exists(),
                "ready_filename": Config.READY_DATASET_FILENAME,
                "columns": [],
                "stratify_candidates": [],
            }

        df = pd.read_csv(Config.MODELING_SOURCE_PATH)
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

        # Kolom yang layak untuk stratify: jumlah nilai unik <= 30 & tiap kelas memiliki >= 2 sampel
        stratify_candidates: List[Dict[str, Any]] = []
        for col in df.columns:
            vc = df[col].dropna().value_counts()
            if 2 <= len(vc) <= 30 and int(vc.min()) >= 2:
                stratify_candidates.append(
                    {"col": col, "n_classes": int(len(vc)), "min_count": int(vc.min())}
                )

        return {
            "exists": True,
            "ready_available": Config.READY_DATASET_PATH.exists(),
            "ready_filename": Config.READY_DATASET_FILENAME,
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "columns": list(df.columns),
            "numeric_cols": numeric_cols,
            "stratify_candidates": stratify_candidates,
        }

    @classmethod
    def perform_train_test_split(
        cls,
        test_size_pct: float = 20.0,
        random_state: int = 42,
        stratify_col: str = "",
    ) -> Dict[str, Any]:
        """Menjalankan Train-Test Split lalu menyimpan train_data.csv, test_data.csv, dan split_meta.json."""
        if not Config.MODELING_SOURCE_PATH.exists():
            raise FileNotFoundError("Upload dataset atau gunakan dataset hasil Feature Selection terlebih dahulu.")

        if not (5.0 <= test_size_pct <= 50.0):
            raise ValueError("Persentase data test harus berada antara 5% hingga 50%.")

        df = pd.read_csv(Config.MODELING_SOURCE_PATH).dropna()
        if len(df) < 10:
            raise ValueError("Jumlah baris valid minimal 10 baris untuk dilakukan Train-Test Split.")

        test_size = test_size_pct / 100.0
        stratify_series = None
        stratify_used = None

        if stratify_col and stratify_col in df.columns:
            vc = df[stratify_col].value_counts()
            if len(vc) < 2:
                raise ValueError(f"Kolom stratify '{stratify_col}' hanya memiliki 1 nilai unik.")
            if int(vc.min()) < 2:
                raise ValueError(
                    f"Kolom stratify '{stratify_col}' memiliki kelas dengan kurang dari 2 data "
                    "(tidak dapat di-stratify)."
                )
            stratify_series = df[stratify_col]
            stratify_used = stratify_col

        try:
            from sklearn.model_selection import train_test_split

            train_df, test_df = train_test_split(
                df,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_series,
            )
        except ImportError:
            # Fallback deterministik berbasis numpy jika sklearn belum terinstall saat unit test lokal
            rng = np.random.default_rng(random_state)
            idx = np.arange(len(df))
            rng.shuffle(idx)
            n_test = max(1, int(round(len(df) * test_size)))
            test_df = df.iloc[idx[:n_test]]
            train_df = df.iloc[idx[n_test:]]

        Config.ensure_directories()
        train_df.to_csv(Config.TRAIN_DATA_PATH, index=False)
        test_df.to_csv(Config.TEST_DATA_PATH, index=False)

        feature_cols = list(train_df.select_dtypes(include=[np.number]).columns)

        split_meta = {
            "total_rows": int(len(df)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "test_size_pct": round(float(test_size_pct), 2),
            "train_size_pct": round(100.0 - float(test_size_pct), 2),
            "random_state": int(random_state),
            "stratify_col": stratify_used or "None",
            "feature_cols": feature_cols,
            "split_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        cls._write_json(Config.SPLIT_META_PATH, split_meta)

        # Reset hasil model sebelumnya agar perbandingan model tetap menggunakan split yang sama
        cls.reset_model_results()
        return split_meta

    @classmethod
    def get_split_meta(cls) -> Optional[Dict[str, Any]]:
        if not Config.TRAIN_DATA_PATH.exists() or not Config.TEST_DATA_PATH.exists():
            return None
        return cls._read_json(Config.SPLIT_META_PATH)

    # ------------------------------------------------------------------
    # 2. Penyimpanan Independen Hasil Tiap Model (Start Per Model)
    # ------------------------------------------------------------------
    @classmethod
    def get_all_model_results(cls) -> Dict[str, Any]:
        return cls._read_json(Config.MODEL_RESULTS_PATH) or {}

    @classmethod
    def _save_single_model_result(cls, model_key: str, result: Dict[str, Any]) -> Dict[str, Any]:
        """Memperbarui hanya key model tertentu tanpa menghapus hasil model lain."""
        all_results = cls.get_all_model_results()
        all_results[model_key] = result
        cls._write_json(Config.MODEL_RESULTS_PATH, all_results)
        return all_results

    @classmethod
    def reset_model_results(cls) -> None:
        if Config.MODEL_RESULTS_PATH.exists():
            Config.MODEL_RESULTS_PATH.unlink()
        for key in cls.MODEL_LABELS:
            cluster_file = Config.MODELING_DIR / f"cluster_{key}.csv"
            if cluster_file.exists():
                cluster_file.unlink()

    @classmethod
    def reset_split_and_results(cls) -> None:
        for path in [Config.TRAIN_DATA_PATH, Config.TEST_DATA_PATH, Config.SPLIT_META_PATH]:
            if path.exists():
                path.unlink()
        cls.reset_model_results()

    @staticmethod
    def get_cluster_output_path(model_key: str) -> Path:
        return Config.MODELING_DIR / f"cluster_{model_key}.csv"

    # ------------------------------------------------------------------
    # 3. Evaluasi Metrik Clustering (SS, DBI, CHI)
    # ------------------------------------------------------------------
    @staticmethod
    def _compute_clustering_metrics(
        X: np.ndarray,
        labels: np.ndarray,
        ignore_noise: bool = False,
    ) -> Dict[str, Any]:
        from sklearn.metrics import (
            calinski_harabasz_score,
            davies_bouldin_score,
            silhouette_score,
        )

        labels = np.asarray(labels)
        total_samples = int(len(labels))
        noise_count = int(np.sum(labels == -1)) if ignore_noise else 0

        if ignore_noise:
            mask = labels != -1
            X_valid = X[mask]
            y_valid = labels[mask]
        else:
            X_valid = X
            y_valid = labels

        unique_clusters = np.unique(y_valid)
        n_clusters = int(len(unique_clusters))

        # Distribusi anggota cluster
        all_unique, all_counts = np.unique(labels, return_counts=True)
        distribution = {
            ("Noise (-1)" if int(k) == -1 else f"Cluster {int(k)}"): int(v)
            for k, v in zip(all_unique, all_counts)
        }

        if n_clusters < 2 or len(X_valid) <= n_clusters:
            return {
                "n_clusters": n_clusters,
                "noise_count": noise_count,
                "noise_pct": round((noise_count / total_samples) * 100, 2) if total_samples else 0.0,
                "silhouette": None,
                "dbi": None,
                "chi": None,
                "distribution": distribution,
                "note": (
                    f"Metrik tidak dapat dihitung karena hanya terbentuk {n_clusters} cluster valid "
                    "(minimal 2 cluster). Coba sesuaikan parameter model."
                ),
            }

        # Sampling Silhouette untuk dataset > 5.000 baris agar responsif di server/Vercel
        sample_size = 5000 if len(X_valid) > 5000 else None
        ss = float(
            silhouette_score(
                X_valid,
                y_valid,
                sample_size=sample_size,
                random_state=42 if sample_size else None,
            )
        )
        dbi = float(davies_bouldin_score(X_valid, y_valid))
        chi = float(calinski_harabasz_score(X_valid, y_valid))

        note = (
            "Silhouette dihitung dengan sample_size=5000 untuk efisiensi."
            if sample_size
            else ""
        )

        return {
            "n_clusters": n_clusters,
            "noise_count": noise_count,
            "noise_pct": round((noise_count / total_samples) * 100, 2) if total_samples else 0.0,
            "silhouette": round(ss, 4),
            "dbi": round(dbi, 4),
            "chi": round(chi, 4),
            "distribution": distribution,
            "note": note,
        }

    # ------------------------------------------------------------------
    # 4. Eksekusi Terpisah Per Model: K-Means, GMM, DBSCAN
    # ------------------------------------------------------------------
    @classmethod
    def _load_split_matrices(cls) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], np.ndarray, np.ndarray]:
        split_meta = cls.get_split_meta()
        if not split_meta:
            raise FileNotFoundError(
                "Data Train-Test Split belum tersedia. Lakukan Train-Test Split pada langkah 1 terlebih dahulu."
            )

        train_df = pd.read_csv(Config.TRAIN_DATA_PATH)
        test_df = pd.read_csv(Config.TEST_DATA_PATH)
        feature_cols = [c for c in split_meta.get("feature_cols", []) if c in train_df.columns]
        if not feature_cols:
            feature_cols = list(train_df.select_dtypes(include=[np.number]).columns)

        X_train = train_df[feature_cols].to_numpy(dtype=float)
        X_test = test_df[feature_cols].to_numpy(dtype=float)
        return train_df, test_df, feature_cols, X_train, X_test

    @classmethod
    def run_model(cls, model_key: str, raw_params: Dict[str, Any]) -> Dict[str, Any]:
        """Menjalankan satu model clustering tertentu dan menyimpan hasilnya secara terpisah."""
        if model_key not in cls.MODEL_LABELS:
            raise ValueError(f"Model tidak dikenal: {model_key}")

        train_df, test_df, feature_cols, X_train, X_test = cls._load_split_matrices()
        t0 = time.perf_counter()

        if model_key == "kmeans":
            from sklearn.cluster import KMeans

            params = {
                "n_clusters": max(2, int(raw_params.get("n_clusters", 3))),
                "init": raw_params.get("init", "k-means++")
                if raw_params.get("init") in {"k-means++", "random"}
                else "k-means++",
                "n_init": max(1, int(raw_params.get("n_init", 10))),
                "max_iter": max(10, int(raw_params.get("max_iter", 300))),
                "random_state": int(raw_params.get("random_state", 42)),
            }

            model = KMeans(**params)
            train_labels = model.fit_predict(X_train)
            test_labels = model.predict(X_test)

            train_metrics = cls._compute_clustering_metrics(X_train, train_labels, ignore_noise=False)
            test_metrics = cls._compute_clustering_metrics(X_test, test_labels, ignore_noise=False)

        elif model_key == "gmm":
            from sklearn.mixture import GaussianMixture

            cov_type = raw_params.get("covariance_type", "full")
            if cov_type not in {"full", "tied", "diag", "spherical"}:
                cov_type = "full"

            params = {
                "n_components": max(2, int(raw_params.get("n_components", 3))),
                "covariance_type": cov_type,
                "max_iter": max(10, int(raw_params.get("max_iter", 100))),
                "n_init": max(1, int(raw_params.get("n_init", 1))),
                "random_state": int(raw_params.get("random_state", 42)),
            }

            model = GaussianMixture(**params)
            train_labels = model.fit_predict(X_train)
            test_labels = model.predict(X_test)

            train_metrics = cls._compute_clustering_metrics(X_train, train_labels, ignore_noise=False)
            test_metrics = cls._compute_clustering_metrics(X_test, test_labels, ignore_noise=False)

        else:  # dbscan
            from sklearn.cluster import DBSCAN

            metric = raw_params.get("metric", "euclidean")
            if metric not in {"euclidean", "manhattan", "cosine"}:
                metric = "euclidean"

            eps_val = float(raw_params.get("eps", 0.5))
            if eps_val <= 0:
                raise ValueError("Parameter 'eps' pada DBSCAN harus lebih besar dari 0.")

            params = {
                "eps": eps_val,
                "min_samples": max(1, int(raw_params.get("min_samples", 5))),
                "metric": metric,
            }

            # DBSCAN tidak memiliki .predict() untuk data baru, sehingga fit_predict dijalankan pada Train & Test
            train_labels = DBSCAN(**params).fit_predict(X_train)
            test_labels = DBSCAN(**params).fit_predict(X_test)

            train_metrics = cls._compute_clustering_metrics(X_train, train_labels, ignore_noise=True)
            test_metrics = cls._compute_clustering_metrics(X_test, test_labels, ignore_noise=True)

        elapsed_sec = round(time.perf_counter() - t0, 3)

        # Simpan gabungan Train + Test dengan label cluster agar bisa diunduh
        train_out = train_df.copy()
        train_out["split_set"] = "train"
        train_out["cluster_label"] = train_labels

        test_out = test_df.copy()
        test_out["split_set"] = "test"
        test_out["cluster_label"] = test_labels

        combined_out = pd.concat([train_out, test_out], ignore_index=True)
        combined_out.to_csv(cls.get_cluster_output_path(model_key), index=False)

        result = {
            "model_key": model_key,
            "model_name": cls.MODEL_LABELS[model_key],
            "params": params,
            "feature_count": len(feature_cols),
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "elapsed_sec": elapsed_sec,
            "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        cls._save_single_model_result(model_key, result)
        return result
