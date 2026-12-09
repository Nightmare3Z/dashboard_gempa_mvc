from flask import Blueprint, current_app, render_template

from models.dataset_model import DatasetModel
from models.template_model import TemplateModel

main_bp = Blueprint("main", __name__)


@main_bp.route("/")
def dashboard():
    """Halaman utama menampilkan overview data, ringkasan 2 dataset, dan status template Excel."""
    raw_summary = DatasetModel.get_summary("raw")
    clean_summary = DatasetModel.get_summary("clean")
    template_info = TemplateModel.get_template_info()
    dataset_overview = current_app.config["DATASET_OVERVIEW"]

    return render_template(
        "dashboard.html",
        page_title="Dashboard",
        raw_summary=raw_summary,
        clean_summary=clean_summary,
        template_info=template_info,
        dataset_overview=dataset_overview,
    )
