"""Конфигурация приложения и пути к локальным ресурсам."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


APP_NAME = "Image Analytics Demo"
APP_VERSION = "0.1.0"

DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data" / "images"))).resolve()
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", str(BASE_DIR / "models"))).resolve()
STATIC_DIR = BASE_DIR / "app" / "static"
TEMPLATES_DIR = BASE_DIR / "app" / "templates"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# torchvision скачивает веса в TORCH_HOME. По умолчанию храним их в models/.
os.environ.setdefault("TORCH_HOME", str(MODEL_CACHE_DIR))

ALLOWED_IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
)

MAX_URL_BYTES = _env_int("MAX_URL_BYTES", 12 * 1024 * 1024)
MAX_IMAGE_SIDE = _env_int("MAX_IMAGE_SIDE", 4096)
MAX_IMAGE_PIXELS = _env_int("MAX_IMAGE_PIXELS", 60_000_000)
URL_TIMEOUT_SEC = float(os.getenv("URL_TIMEOUT_SEC", "15"))
URL_MAX_REDIRECTS = _env_int("URL_MAX_REDIRECTS", 4)

CAMERA_INDEX = _env_int("CAMERA_INDEX", 0)
CAMERA_WIDTH = _env_int("CAMERA_WIDTH", 1280)
CAMERA_HEIGHT = _env_int("CAMERA_HEIGHT", 720)
CAMERA_FPS = _env_int("CAMERA_FPS", 15)
CAMERA_JPEG_QUALITY = _env_int("CAMERA_JPEG_QUALITY", 82)

MODEL_DEVICE = os.getenv("MODEL_DEVICE", "auto")
PRELOAD_MODELS = _env_bool("PRELOAD_MODELS", False)

DETECTION_CONF_DEFAULT = float(os.getenv("DETECTION_CONF_DEFAULT", "0.35"))
DETECTION_MAX_DEFAULT = _env_int("DETECTION_MAX_DEFAULT", 20)
