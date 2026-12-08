import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from config import Config


def _sanitize_filename(filename: str) -> str:
    """Membersihkan nama file agar aman disimpan tanpa ketergantungan framework web."""
    name = Path(filename or "").name.strip()
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name.lstrip(".")


class TemplateModel:
    """
    Model untuk mengelola file Template Excel yang diupload oleh Admin
    dan dapat didownload oleh User.
    """

    @staticmethod
    def _load_meta() -> Optional[Dict[str, Any]]:
        if not Config.TEMPLATE_META_PATH.exists():
            return None
        try:
            return json.loads(Config.TEMPLATE_META_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None

    @staticmethod
    def _save_meta(meta: Dict[str, Any]) -> None:
        Config.ensure_directories()
        Config.TEMPLATE_META_PATH.write_text(
            json.dumps(meta, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def get_template_info(cls) -> Dict[str, Any]:
        """Mengembalikan status dan metadata template Excel aktif."""
        meta = cls._load_meta()
        if not meta:
            return {"available": False}

        file_path = Config.TEMPLATE_DIR / meta.get("stored_filename", "")
        if not file_path.exists():
            return {"available": False}

        return {
            "available": True,
            "original_filename": meta.get("original_filename", file_path.name),
            "stored_filename": file_path.name,
            "file_path": file_path,
            "size_kb": round(file_path.stat().st_size / 1024, 2),
            "uploaded_at": meta.get("uploaded_at", "-"),
            "notes": meta.get("notes", ""),
        }

    @classmethod
    def save_uploaded_template(cls, file_storage, notes: str = "") -> Dict[str, Any]:
        """Menyimpan template Excel baru yang diupload admin (mengganti template lama)."""
        Config.ensure_directories()

        original_name = _sanitize_filename(getattr(file_storage, "filename", ""))
        ext = Path(original_name).suffix.lower()
        if ext not in Config.ALLOWED_TEMPLATE_EXTENSIONS:
            raise ValueError(
                "Format template tidak valid. Admin hanya dapat mengupload file Excel (.xlsx atau .xls)."
            )

        # Hapus file template lama jika ada agar storage tetap bersih
        old_info = cls.get_template_info()
        if old_info.get("available"):
            old_path = Path(old_info["file_path"])
            if old_path.exists():
                old_path.unlink()

        stored_filename = f"template_dataset_gempa{ext}"
        target_path = Config.TEMPLATE_DIR / stored_filename
        file_storage.save(target_path)

        meta = {
            "original_filename": original_name,
            "stored_filename": stored_filename,
            "uploaded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "notes": (notes or "").strip(),
        }
        cls._save_meta(meta)
        return cls.get_template_info()

    @classmethod
    def delete_template(cls) -> bool:
        """Menghapus template Excel aktif."""
        info = cls.get_template_info()
        if info.get("available"):
            file_path = Path(info["file_path"])
            if file_path.exists():
                file_path.unlink()
        if Config.TEMPLATE_META_PATH.exists():
            Config.TEMPLATE_META_PATH.unlink()
            return True
        return False
