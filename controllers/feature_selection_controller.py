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
    Halaman Feature Selection & Normalisasi (Clustering / Unsupervised):
    - Correlation Heatmap khusus metode Pearson
    - Ambang batas redundansi (|r| >= threshold) dapat diubah
    - Feature Selection terlebih dahulu, lalu Normalisasi khusus Z-Score
    - Simpan ke global_earthquakes_seismic_ready.csv
    """
    df = FeatureSelectionModel.load_clean_dataframe()
    if df is None:
        return render_template(
            "feature_selection/index.html",
            page_title="Feature Selection & Normalisasi",
            exists=False,
            clean_filename=Config.CLEAN_DATASET_FILENAME,
        )

    saved_meta = FeatureSelectionModel.get_saved_meta()
    default_threshold = float(saved_meta["threshold"]) if saved_meta and "threshold" in saved_meta else 0.80

    heatmap_b64, corr_matrix = FeatureSelectionModel.generate_correlation_heatmap(df)

    if request.method == "POST":
        action = request.form.get("action", "process")
        try:
            threshold = float(request.form.get("threshold", str(default_threshold)))
            threshold = max(0.0, min(1.0, threshold))
        except ValueError:
            threshold = default_threshold

        if action == "apply_filter":
            feature_rows, high_corr_pairs = FeatureSelectionModel.build_clustering_feature_table(
                corr_matrix=corr_matrix,
                threshold=threshold,
            )
            selected_features = [r["feature"] for r in feature_rows if r["selected"]]
            suggested_norm = (
                FeatureSelectionModel.suggest_normalizable_columns(df[selected_features])
                if selected_features
                else []
            )
        else:
            selected_features = request.form.getlist("selected_features")
            normalize_cols = request.form.getlist("normalize_cols")

            try:
                saved_meta = FeatureSelectionModel.run_selection_and_normalization(
                    selected_features=selected_features,
                    normalize_cols=normalize_cols,
                    threshold=threshold,
                )
                flash(
                    f"Feature Selection ({len(saved_meta['selected_features'])} fitur) & "
                    f"Normalisasi Z-Score ({len(saved_meta['normalized_cols'])} atribut) berhasil disimpan ke "
                    f"{saved_meta['output_filename']}.",
                    "success",
                )
            except Exception as exc:
                flash(f"Gagal memproses Feature Selection: {exc}", "danger")

            feature_rows, high_corr_pairs = FeatureSelectionModel.build_clustering_feature_table(
                corr_matrix=corr_matrix,
                threshold=threshold,
                manual_selected=selected_features if selected_features else None,
            )
            suggested_norm = normalize_cols
    else:
        try:
            threshold = float(request.args.get("threshold", default_threshold))
            threshold = max(0.0, min(1.0, threshold))
        except ValueError:
            threshold = default_threshold

        manual_sel = saved_meta.get("selected_features") if saved_meta else None
        feature_rows, high_corr_pairs = FeatureSelectionModel.build_clustering_feature_table(
            corr_matrix=corr_matrix,
            threshold=threshold,
            manual_selected=manual_sel,
        )
        selected_features = [r["feature"] for r in feature_rows if r["selected"]]
        if saved_meta and "normalized_cols" in saved_meta:
            suggested_norm = saved_meta["normalized_cols"]
        else:
            suggested_norm = (
                FeatureSelectionModel.suggest_normalizable_columns(df[selected_features])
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
        threshold=threshold,
        heatmap_b64=heatmap_b64,
        feature_rows=feature_rows,
        high_corr_pairs=high_corr_pairs,
        suggested_norm=suggested_norm,
        saved_meta=saved_meta,
        ready_preview=ready_preview,
    )


@feature_selection_bp.route("/download-ready")
def download_ready_csv():
    """Mengunduh CSV hasil Feature Selection & Normalisasi Z-Score."""
    if not Config.READY_DATASET_PATH.exists():
        flash("File CSV hasil Feature Selection belum dibuat. Jalankan proses terlebih dahulu.", "warning")
        return redirect(url_for("feature_selection.index"))

    return send_file(
        Config.READY_DATASET_PATH,
        as_attachment=True,
        download_name=Config.READY_DATASET_FILENAME,
    )
