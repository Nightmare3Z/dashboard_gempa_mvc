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
from models.cleaning_model import CleaningModel
from models.dataset_model import DatasetModel

dataset_bp = Blueprint("dataset", __name__, url_prefix="/dataset")


def _render_dataset_table(dataset_type: str, title: str, subtitle: str):
    page = request.args.get("page", default=1, type=int)
    per_page = request.args.get("per_page", default=Config.DEFAULT_PER_PAGE, type=int)
    search = request.args.get("search", default="", type=str)

    data = DatasetModel.get_paginated_data(
        dataset_type=dataset_type,
        page=page,
        per_page=per_page,
        search=search,
    )

    return render_template(
        "datasets/table.html",
        page_title=title,
        subtitle=subtitle,
        dataset_type=dataset_type,
        data=data,
        per_page_options=Config.PER_PAGE_OPTIONS,
    )


@dataset_bp.route("/raw")
def view_raw():
    """Menampilkan global_earthquakes_seismic.csv dalam bentuk tabel pagination."""
    return _render_dataset_table(
        dataset_type="raw",
        title="Dataset Mentah (Raw)",
        subtitle=Config.RAW_DATASET_FILENAME,
    )


@dataset_bp.route("/clean")
def view_clean():
    """Menampilkan global_earthquakes_seismic_clean.csv dalam bentuk tabel pagination."""
    return _render_dataset_table(
        dataset_type="clean",
        title="Dataset Bersih (Clean)",
        subtitle=Config.CLEAN_DATASET_FILENAME,
    )


@dataset_bp.route("/download/<dataset_type>")
def download_dataset(dataset_type: str):
    """Mengunduh file dataset mentah atau bersih dalam format CSV."""
    try:
        path = DatasetModel.get_dataset_path(dataset_type)
    except ValueError:
        flash("Tipe dataset tidak valid.", "danger")
        return redirect(url_for("main.dashboard"))

    if not path.exists():
        flash(f"File {path.name} belum tersedia.", "warning")
        return redirect(url_for("main.dashboard"))

    return send_file(path, as_attachment=True, download_name=path.name)


@dataset_bp.route("/add-row", methods=["GET", "POST"])
def add_row_form():
    """Form untuk menambahkan 1 baris baru secara manual ke dataset yang sudah ada."""
    columns = DatasetModel.get_raw_columns_for_form()
    ordinal_options = {
        "magnitude_severity_class": list(CleaningModel.SEVERITY_MAPPING.keys()),
        "focal_depth_regime": list(CleaningModel.DEPTH_REGIME_MAPPING.keys()),
        "tsunami_hazard_potential": list(CleaningModel.TSUNAMI_POTENTIAL_MAPPING.keys()),
    }

    if request.method == "POST":
        row_data = {}
        for col in columns:
            val = request.form.get(col, "").strip()
            if val == "":
                row_data[col] = None
            elif col in {"depth", "mag", "latitude", "longitude", "confidence_score"}:
                try:
                    row_data[col] = float(val)
                except ValueError:
                    flash(f"Kolom '{col}' harus berupa angka yang valid.", "danger")
                    return render_template(
                        "datasets/add_row.html",
                        page_title="Tambah Baris Dataset",
                        columns=columns,
                        ordinal_options=ordinal_options,
                        form_values=request.form,
                    )
            elif col in {"sig", "time"}:
                try:
                    row_data[col] = int(val)
                except ValueError:
                    row_data[col] = val
            else:
                row_data[col] = val

        try:
            meta, _ = DatasetModel.append_single_row(row_data)
            if meta["added_rows"] == 0 and meta["duplicates_skipped"] > 0:
                flash(
                    "Baris tidak ditambahkan karena terdeteksi sebagai duplikat dari data yang sudah ada.",
                    "warning",
                )
            else:
                flash(
                    f"Berhasil menambahkan {meta['added_rows']} baris baru dan memperbarui dataset bersih "
                    f"(Total: {meta['total_raw_rows']} baris).",
                    "success",
                )
            return redirect(url_for("dataset.view_raw"))
        except Exception as exc:
            flash(f"Gagal menambahkan baris: {exc}", "danger")

    return render_template(
        "datasets/add_row.html",
        page_title="Tambah Baris Dataset",
        columns=columns,
        ordinal_options=ordinal_options,
        form_values=request.form if request.method == "POST" else {},
    )
