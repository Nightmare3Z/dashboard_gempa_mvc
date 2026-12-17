from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from models.modeling_model import ModelingModel

modeling_bp = Blueprint("modeling", __name__, url_prefix="/modeling")


@modeling_bp.route("/")
def index():
    """Halaman Penyusunan Model Clustering (K-Means, GMM, DBSCAN) dalam satu halaman."""
    source_info = ModelingModel.get_source_info()
    split_meta = ModelingModel.get_split_meta()
    results = ModelingModel.get_all_model_results()

    # Siapkan parameter default atau parameter terakhir yang dipakai masing-masing model
    model_params = {}
    for key, defaults in ModelingModel.DEFAULT_PARAMS.items():
        if key in results and "params" in results[key]:
            model_params[key] = results[key]["params"]
        else:
            model_params[key] = defaults

    return render_template(
        "modeling/index.html",
        page_title="Penyusunan Model Clustering",
        source_info=source_info,
        split_meta=split_meta,
        results=results,
        model_params=model_params,
    )


@modeling_bp.route("/upload-source", methods=["POST"])
def upload_source():
    """Mengupload dataset siap split atau memilih dataset hasil Feature Selection."""
    action = request.form.get("source_action", "upload")

    try:
        if action == "use_ready":
            info = ModelingModel.use_ready_dataset_as_source()
            flash(
                f"Dataset '{info['source_name']}' ({info['rows']:,} baris, {info['cols']} kolom) "
                "siap dilakukan Train-Test Split.",
                "success",
            )
        else:
            uploaded = request.files.get("ready_dataset_file")
            if not uploaded or not uploaded.filename:
                flash("Pilih file dataset (.csv / .xlsx / .xls) terlebih dahulu.", "warning")
                return redirect(url_for("modeling.index"))

            info = ModelingModel.save_uploaded_source(uploaded)
            flash(
                f"Dataset '{info['source_name']}' berhasil diupload ({info['rows']:,} baris, {info['cols']} kolom). "
                "Lanjutkan ke pengaturan Train-Test Split.",
                "success",
            )
    except Exception as exc:
        flash(f"Gagal memuat dataset: {exc}", "danger")

    return redirect(url_for("modeling.index"))


@modeling_bp.route("/split", methods=["POST"])
def run_split():
    """Menjalankan Train-Test Split sesuai persentase split, random state, dan stratify."""
    try:
        test_size_pct = float(request.form.get("test_size_pct", "20"))
        random_state = int(request.form.get("random_state", "42"))
        stratify_col = request.form.get("stratify_col", "").strip()

        meta = ModelingModel.perform_train_test_split(
            test_size_pct=test_size_pct,
            random_state=random_state,
            stratify_col=stratify_col,
        )
        flash(
            f"Train-Test Split berhasil: {meta['train_rows']:,} baris Train ({meta['train_size_pct']}%) "
            f"& {meta['test_rows']:,} baris Test ({meta['test_size_pct']}%), "
            f"Random State={meta['random_state']}, Stratify={meta['stratify_col']}.",
            "success",
        )
    except Exception as exc:
        flash(f"Gagal melakukan Train-Test Split: {exc}", "danger")

    return redirect(url_for("modeling.index"))


@modeling_bp.route("/run/<model_key>", methods=["POST"])
def run_model(model_key: str):
    """Menjalankan satu model tertentu (Start terpisah per model) dan menyimpan hasilnya secara independen."""
    try:
        result = ModelingModel.run_model(model_key, request.form)
        flash(
            f"{result['model_name']} selesai dijalankan dalam {result['elapsed_sec']} detik "
            "dan hasilnya tersimpan otomatis.",
            "success",
        )
    except Exception as exc:
        flash(f"Gagal menjalankan model {model_key.upper()}: {exc}", "danger")

    return redirect(url_for("modeling.index"))


@modeling_bp.route("/reset-results", methods=["POST"])
def reset_results():
    """Menghapus semua hasil evaluasi model yang tersimpan."""
    ModelingModel.reset_model_results()
    flash("Seluruh hasil evaluasi model berhasil direset.", "success")
    return redirect(url_for("modeling.index"))


@modeling_bp.route("/download/<model_key>")
def download_cluster_csv(model_key: str):
    """Mengunduh CSV hasil pelabelan cluster dari model tertentu."""
    if model_key not in ModelingModel.MODEL_LABELS:
        flash("Model tidak valid.", "danger")
        return redirect(url_for("modeling.index"))

    path = ModelingModel.get_cluster_output_path(model_key)
    if not path.exists():
        flash(f"Hasil cluster untuk model {model_key.upper()} belum tersedia.", "warning")
        return redirect(url_for("modeling.index"))

    return send_file(path, as_attachment=True, download_name=f"hasil_cluster_{model_key}.csv")
