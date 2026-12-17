from flask import Flask

from .main_controller import main_bp
from .dataset_controller import dataset_bp
from .upload_controller import upload_bp
from .admin_controller import admin_bp
from .visualization_controller import visualization_bp
from .feature_selection_controller import feature_selection_bp
from .modeling_controller import modeling_bp


def register_blueprints(app: Flask) -> None:
    """
    Mendaftarkan seluruh controller (Blueprint).
    Untuk menambah fitur/halaman baru di masa depan, buat file controller baru
    dan daftarkan Blueprint-nya di fungsi ini.
    """
    app.register_blueprint(main_bp)
    app.register_blueprint(dataset_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(visualization_bp)
    app.register_blueprint(feature_selection_bp)
    app.register_blueprint(modeling_bp)
