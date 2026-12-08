from flask import Flask, request

from config import Config
from controllers import register_blueprints


def create_app(config_class=Config) -> Flask:
    """Application Factory untuk memudahkan pengembangan fitur baru."""
    config_class.ensure_directories()

    # Folder 'views' dipakai sebagai template_folder agar struktur MVC eksplisit
    app = Flask(
        __name__,
        template_folder="views",
        static_folder="static",
    )
    app.config.from_object(config_class)

    # Daftarkan semua controller (Blueprint)
    register_blueprints(app)

    # Context processor untuk menyuntikkan menu navigasi ke semua View
    @app.context_processor
    def inject_navigation():
        return {
            "nav_items": app.config["NAV_ITEMS"],
            "current_endpoint": request.endpoint or "",
        }

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
