from flask import Blueprint, render_template

from models.visualization_model import VisualizationModel

visualization_bp = Blueprint("visualization", __name__, url_prefix="/visualisasi")


@visualization_bp.route("/")
def index():
    """Halaman visualisasi sementara: Boxplot numerik & Histogram 6 kolom kategorikal."""
    bundle = VisualizationModel.build_visualization_bundle()
    return render_template(
        "visualization/index.html",
        page_title="Visualisasi Data (Sementara)",
        bundle=bundle,
    )
