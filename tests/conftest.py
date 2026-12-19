from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app import main as main_module
from app.main import app


@pytest.fixture
def client():
    """TestClient как контекстный менеджер: запускается lifespan приложения."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def image_dir(tmp_path, monkeypatch):
    """Изолированный каталог изображений вместо реального data/images."""
    directory = tmp_path.resolve()
    monkeypatch.setattr(config, "DATA_DIR", directory)
    return directory


@pytest.fixture
def make_image(image_dir):
    """Фикстура-фабрика: тест сам решает, сколько файлов и каких создать."""
    def _factory(name: str = "sample.png", size=(32, 24), color=(20, 120, 220)) -> str:
        Image.new("RGB", size, color).save(image_dir / name)
        return name
    return _factory


@pytest.fixture
def spy_classify(monkeypatch):
    """Шпион вместо инференса: веса не грузятся, вызовы записываются.

    Патчим атрибут ЭКЗЕМПЛЯРА main_module.model_service, а не класс:
    main.py создаёт синглтон на этапе импорта, и роутер держит ссылку на него.
    """
    calls: list[dict] = []

    def _fake(image, model_key, top_k):
        calls.append({"model": model_key, "top_k": top_k, "size": image.size})
        return {
            "task": "classification",
            "model": model_key,
            "model_title": "stub",
            "device": "cpu",
            "inference_ms": 0.1,
            "image_size": {"width": image.width, "height": image.height},
            "predictions": [
                {"label": f"class_{i}", "score": round(1.0 / (i + 1), 6)}
                for i in range(top_k)
            ],
        }

    monkeypatch.setattr(main_module.model_service, "classify", _fake)
    return calls