from flask import Blueprint, flash, redirect, render_template, request, url_for

from models.dataset_model import DatasetModel
from models.template_model import TemplateModel

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/template", methods=["GET", "POST"])
def template_page():
    """Halaman Admin untuk mengupload, mengganti, atau menghapus Template Excel."""
    if request.method == "POST":
        template_file = request.files.get("template_file")
        notes = request.form.get("notes", "")

        if not template_file or not template_file.filename:
            flash("Pilih file template Excel (.xlsx / .xls) terlebih dahulu.", "warning")
            return redirect(url_for("admin.template_page"))

        try:
            saved = TemplateModel.save_uploaded_template(template_file, notes=notes)
            flash(
                f"Template '{saved['original_filename']}' berhasil diupload dan siap didownload oleh pengguna.",
                "success",
            )
        except Exception as exc:
            flash(f"Gagal mengupload template: {exc}", "danger")

        return redirect(url_for("admin.template_page"))

    template_info = TemplateModel.get_template_info()
    raw_summary = DatasetModel.get_summary("raw")
    clean_summary = DatasetModel.get_summary("clean")

    return render_template(
        "admin/template.html",
        page_title="Admin — Kelola Template Excel",
        template_info=template_info,
        raw_summary=raw_summary,
        clean_summary=clean_summary,
    )


@admin_bp.route("/template/delete", methods=["POST"])
def delete_template():
    """Menghapus template Excel aktif."""
    if TemplateModel.delete_template():
        flash("Template Excel berhasil dihapus.", "success")
    else:
        flash("Tidak ada template Excel untuk dihapus.", "warning")
    return redirect(url_for("admin.template_page"))


@admin_bp.route("/reclean", methods=["POST"])
def reclean_dataset():
    """Menjalankan ulang proses cleaning.py pada global_earthquakes_seismic.csv yang ada di server."""
    try:
        report = DatasetModel.reclean_existing_raw()
        flash(
            f"Proses cleaning ulang selesai: {report['clean_rows']} baris & {report['clean_cols']} kolom "
            f"tersimpan di dataset bersih.",
            "success",
        )
    except Exception as exc:
        flash(f"Gagal menjalankan cleaning ulang: {exc}", "danger")

    return redirect(url_for("admin.template_page"))
