from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from config import Config
from models.feature_selection_model import FeatureSelectionModel

feature_selection_bp = Blueprint(
    "feature_selection",
    __name__,
    url_prefix="/feature-selection",
)


@feature_selection_bp.route("/", methods=["GET", "POST"])
def index():
    """
    Halaman Feature Selection & Normalisasi:
    - Menampilkan Correlation Heatmap dari dataset bersih
    - Menampilkan tabel korelasi & pemilihan fitur
    - Menjalankan Feature Selection dulu, lalu Normalisasi atribut terpilih
    - Menyimpan hasil ke global_earthquakes_seismic_ready.csv (siap train-test split)
    """
    df = FeatureSelectionModel.load_clean_dataframe()
    if df is None:
        return render_template(
            "feature_selection/index.html",
            page_title="Feature Selection & Normalisasi",
            exists=False,
            clean_filename=Config.CLEAN_DATASET_FILENAME,
        )

    numeric_cols = FeatureSelectionModel.get_numeric_columns(df)
    saved_meta = FeatureSelectionModel.get_saved_meta()

    # Tentukan target default yang masuk akal
    default_target = (
        saved_meta["target_col"]
        if saved_meta and saved_meta.get("target_col") in numeric_cols
        else (
            "tsunami_hazard_potential"
            if "tsunami_hazard_potential" in numeric_cols
            else (
                "magnitude_severity_class"
                if "magnitude_severity_class" in numeric_cols
                else numeric_cols[-1]
            )
        )
    )

    if request.method == "POST":
        action = request.form.get("action", "process")
        target_col = request.form.get("target_col", default_target)
        corr_method = request.form.get("corr_method", "pearson")
        try:
            threshold = float(request.form.get("threshold", "0.10"))
            threshold = max(0.0, min(1.0, threshold))
        except ValueError:
            threshold = 0.10

        heatmap_b64, corr_matrix = FeatureSelectionModel.generate_correlation_heatmap(
            df, method=corr_method
        )

        if action == "apply_filter":
            # Hanya memperbarui tampilan heatmap & rekomendasi fitur berdasarkan target/threshold
            feature_rows = FeatureSelectionModel.build_feature_ranking(
                corr_matrix=corr_matrix,
                target_col=target_col,
                threshold=threshold,
            )
            selected_features = [r["feature"] for r in feature_rows if r["selected"]]
            norm_method = request.form.get("norm_method", "minmax")
            suggested_norm = FeatureSelectionModel.suggest_normalizable_columns(
                df[selected_features], exclude_cols=[target_col]
            ) if selected_features else []
        else:
            # Jalankan Feature Selection -> Normalisasi -> Simpan CSV siap Train-Test Split
            selected_features = request.form.getlist("selected_features")
            normalize_cols = request.form.getlist("normalize_cols")
            norm_method = request.form.get("norm_method", "minmax")

            try:
                saved_meta = FeatureSelectionModel.run_selection_and_normalization(
                    target_col=target_col,
                    selected_features=selected_features,
                    normalize_cols=normalize_cols,
                    norm_method=norm_method,
                    corr_method=corr_method,
                    threshold=threshold,
                )
                flash(
                    f"Feature Selection ({len(saved_meta['selected_features'])} fitur) & "
                    f"Normalisasi ({len(saved_meta['normalized_cols'])} atribut) berhasil disimpan ke "
                    f"{saved_meta['output_filename']} (siap Train-Test Split).",
                    "success",
                )
            except Exception as exc:
                flash(f"Gagal memproses Feature Selection: {exc}", "danger")

            feature_rows = FeatureSelectionModel.build_feature_ranking(
                corr_matrix=corr_matrix,
                target_col=target_col,
                threshold=threshold,
                manual_selected=selected_features if selected_features else None,
            )
            suggested_norm = normalize_cols
    else:
        target_col = request.args.get("target_col", default_target)
        if target_col not in numeric_cols:
            target_col = default_target
        corr_method = request.args.get(
            "corr_method",
            saved_meta["corr_method"] if saved_meta else "pearson",
        )
        try:
            threshold = float(
                request.args.get(
                    "threshold",
                    saved_meta["threshold"] if saved_meta else 0.10,
                )
            )
        except ValueError:
            threshold = 0.10

        norm_method = saved_meta["norm_method"] if saved_meta else "minmax"

        heatmap_b64, corr_matrix = FeatureSelectionModel.generate_correlation_heatmap(
            df, method=corr_method
        )
        manual_sel = (
            saved_meta["selected_features"]
            if saved_meta and saved_meta.get("target_col") == target_col
            else None
        )
        feature_rows = FeatureSelectionModel.build_feature_ranking(
            corr_matrix=corr_matrix,
            target_col=target_col,
            threshold=threshold,
            manual_selected=manual_sel,
        )
        selected_features = [r["feature"] for r in feature_rows if r["selected"]]
        if saved_meta and saved_meta.get("target_col") == target_col:
            suggested_norm = saved_meta.get("normalized_cols", [])
        else:
            suggested_norm = (
                FeatureSelectionModel.suggest_normalizable_columns(
                    df[selected_features], exclude_cols=[target_col]
                )
                if selected_features
                else []
            )

    ready_page = request.args.get("ready_page", default=1, type=int)
    ready_preview = FeatureSelectionModel.get_ready_paginated(page=ready_page, per_page=10)

    return render_template(
        "feature_selection/index.html",
        page_title="Feature Selection & Normalisasi",
        exists=True,
        clean_filename=Config.CLEAN_DATASET_FILENAME,
        ready_filename=Config.READY_DATASET_FILENAME,
        numeric_cols=numeric_cols,
        target_col=target_col,
        corr_method=corr_method,
        corr_methods=FeatureSelectionModel.CORR_METHODS,
        norm_method=norm_method,
        norm_methods=FeatureSelectionModel.NORM_METHODS,
        threshold=threshold,
        heatmap_b64=heatmap_b64,
        feature_rows=feature_rows,
        suggested_norm=suggested_norm,
        saved_meta=saved_meta,
        ready_preview=ready_preview,
    )


@feature_selection_bp.route("/download-ready")
def download_ready_csv():
    """Mengunduh CSV hasil Feature Selection & Normalisasi yang siap untuk Train-Test Split."""
    if not Config.READY_DATASET_PATH.exists():
        flash("File CSV siap Train-Test Split belum dibuat. Jalankan proses terlebih dahulu.", "warning")
        return redirect(url_for("feature_selection.index"))

    return send_file(
        Config.READY_DATASET_PATH,
        as_attachment=True,
        download_name=Config.READY_DATASET_FILENAME,
    )
