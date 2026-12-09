from flask import (
    Blueprint,
    flash,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from models.dataset_model import DatasetModel
from models.template_model import TemplateModel

upload_bp = Blueprint("upload", __name__, url_prefix="/upload")


@upload_bp.route("/", methods=["GET", "POST"])
def index():
    """Halaman upload dataset mentah (Replace atau Append) & download template Excel."""
    template_info = TemplateModel.get_template_info()
    raw_summary = DatasetModel.get_summary("raw")
    cleaning_report = None
    process_meta = None

    if request.method == "POST":
        uploaded_file = request.files.get("dataset_file")
        mode = request.form.get("mode", "replace")
        deduplicate = request.form.get("deduplicate") == "on"

        if not uploaded_file or not uploaded_file.filename:
            flash("Pilih file dataset (.csv, .xlsx, atau .xls) terlebih dahulu.", "warning")
            return redirect(url_for("upload.index"))

        try:
            incoming_df = DatasetModel.read_uploaded_file(uploaded_file)
            if incoming_df.empty:
                flash("File yang diupload tidak memiliki baris data.", "warning")
                return redirect(url_for("upload.index"))

            process_meta, cleaning_report = DatasetModel.process_and_save_dataset(
                incoming_df=incoming_df,
                mode=mode,
                deduplicate=deduplicate,
            )

            if mode == "append":
                flash(
                    f"Berhasil menambahkan {process_meta['added_rows']} baris baru "
                    f"({process_meta['duplicates_skipped']} duplikat dilewati) dan memproses ulang dataset bersih.",
                    "success",
                )
            else:
                flash(
                    f"Dataset mentah berhasil diupload ({process_meta['total_raw_rows']} baris) "
                    f"dan diproses menjadi dataset bersih.",
                    "success",
                )
            raw_summary = DatasetModel.get_summary("raw")
        except Exception as exc:
            flash(f"Gagal memproses dataset: {exc}", "danger")

    return render_template(
        "upload/index.html",
        page_title="Upload & Cleaning Dataset",
        template_info=template_info,
        raw_summary=raw_summary,
        cleaning_report=cleaning_report,
        process_meta=process_meta,
    )


@upload_bp.route("/download-template")
def download_template():
    """Endpoint bagi user untuk mendownload template Excel yang sudah diupload admin."""
    info = TemplateModel.get_template_info()
    if not info.get("available"):
        flash(
            "Template Excel belum tersedia. Silakan hubungi Admin untuk mengupload template terlebih dahulu.",
            "warning",
        )
        return redirect(url_for("upload.index"))

    return send_file(
        info["file_path"],
        as_attachment=True,
        download_name=info["original_filename"],
    )
